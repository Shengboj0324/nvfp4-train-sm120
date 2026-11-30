"""Hugging Face transformers models: train in NVFP4, then save in BF16 or export for 4-bit serving.

    from transformers import AutoModelForCausalLM
    import nvfp4.hf

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32).cuda()
    nvfp4.hf.prepare(model)                    # NVFP4 linear layers (two-term recipe), fused SwiGLU MLPs
    ...train with your loop, Trainer or accelerate (bf16 autocast)...
    nvfp4.hf.export_vllm(model, "out-nvfp4", calib_batches, tokenizer=tok)   # vLLM / TensorRT-LLM, 4-bit
    # or: nvfp4.hf.unprepare(model); model.save_pretrained("out-bf16")      # plain BF16 checkpoint

``prepare`` follows NVIDIA's recipe for which layers stay in BF16: the embeddings and the LM head (not converted), and
the last ``bf16_last_layers`` decoder layers (default 2). Linear layers whose sizes are not multiples of 128 stay as
they are. The parameter names do not change, so ``state_dict`` / ``save_pretrained`` / ``load_state_dict`` and
optimizers work as before, and the recipe is recorded in ``model.config.nvfp4_recipe``.

Tested with Llama and Qwen2 models (``model.model.layers`` with ``self_attn.{q,k,v,o}_proj`` and
``mlp.{gate,up,down}_proj``, the layout Mistral, Gemma and most decoder LMs share). Other architectures get their
eligible ``nn.Linear`` layers converted, without the fused MLP. GPT-2's ``Conv1D`` layers are not converted.
"""
from __future__ import annotations

import types

import torch

from nvfp4 import export
from nvfp4.fused import swiglu_mlp
from nvfp4.linear import ALIGN, NVFP4Linear, convert_linears
from nvfp4.recipe import Recipe, recipe_of

_LAYER_PATHS = ("model.layers", "model.decoder.layers", "transformer.h", "gpt_neox.layers", "transformer.layers",
                "layers")


def decoder_layers(model: torch.nn.Module) -> tuple[str, torch.nn.ModuleList] | tuple[None, None]:
    """(dotted path, ModuleList) of the model's decoder layers, or (None, None) if not found."""
    for path in _LAYER_PATHS:
        m = model
        for part in path.split("."):
            m = getattr(m, part, None)
            if m is None:
                break
        if isinstance(m, torch.nn.ModuleList) and len(m) > 0:
            return path, m
    return None, None


def _is_silu(act) -> bool:
    """Whether ``act`` computes SiLU (nn.SiLU, transformers' SiLUActivation / ACT2FN["silu"], F.silu): checked on
    a probe tensor rather than by type."""
    if act is None or not callable(act):
        return False
    t = torch.linspace(-6, 6, 25)
    try:
        with torch.no_grad():
            return bool(torch.allclose(act(t), torch.nn.functional.silu(t), atol=1e-6, rtol=1e-5))
    except Exception:  # noqa: BLE001  (an activation that cannot run on a CPU tensor is not fused)
        return False


def _fused_swiglu_forward(self, x):
    return swiglu_mlp(x, self.gate_proj, self.up_proj, self.down_proj)


def _fuse_mlps(model: torch.nn.Module) -> list[str]:
    fused = []
    for name, m in model.named_modules():
        g, u, d = (getattr(m, a, None) for a in ("gate_proj", "up_proj", "down_proj"))
        if not all(isinstance(t, NVFP4Linear) and t.backend == "cuda" for t in (g, u, d)):
            continue
        if not _is_silu(getattr(m, "act_fn", None)) or g.out_features != u.out_features:
            continue
        if g.recipe != u.recipe or u.recipe != d.recipe:
            continue
        if "forward" not in m.__dict__:
            m.forward = types.MethodType(_fused_swiglu_forward, m)
            fused.append(name)
    return fused


def prepare(model: torch.nn.Module, recipe: Recipe | None = Recipe.two_term(), *, bf16_last_layers: int = 2,
            bf16_first_layers: int = 0, skip: tuple[str, ...] = (), fuse_mlp: bool = True, **linear_kw) -> list[str]:
    """Convert a transformers model's linear layers to NVFP4Linear in place (see the module docstring).

    recipe              the layers' nvfp4.Recipe (default: two-term activations); None: the process-wide one
    bf16_last_layers    decoder layers at the end kept in BF16 (NVIDIA's recipe: 2)
    bf16_first_layers   decoder layers at the start kept in BF16
    skip                more module-name prefixes to keep in BF16 (the LM head is never converted)
    fuse_mlp            SwiGLU MLPs (gate / up / down) run as one fused NVFP4 sub-block (nvfp4.fused.swiglu_mlp)
    linear_kw           NVFP4Linear options, e.g. fuse_wgrad_accumulation=True, cache_weight_quantization=True

    Returns the names of the converted layers.
    """
    path, layers = decoder_layers(model)
    keep = list(skip) + ["lm_head", "embed_out", "output"]
    if layers is not None:
        n = len(layers)
        keep += [f"{path}.{i}." for i in range(min(bf16_first_layers, n))]
        keep += [f"{path}.{i}." for i in range(max(0, n - bf16_last_layers), n)]
    elif bf16_first_layers or bf16_last_layers:
        raise ValueError("could not find the decoder layers to keep in BF16: pass bf16_last_layers=0, "
                         "bf16_first_layers=0 and list them in skip=")
    names = convert_linears(model, skip=tuple(keep), recipe=recipe, **linear_kw)
    if not names:
        raise ValueError(f"no linear layer was converted (sizes must be multiples of {ALIGN})")
    if fuse_mlp:
        _fuse_mlps(model)
    cfg = getattr(model, "config", None)
    if cfg is not None:
        r = recipe_of(model)
        cfg.nvfp4_recipe = r.to_dict() if r is not None else None
    return names


def unprepare(model: torch.nn.Module) -> int:
    """Turn the NVFP4Linear layers back into nn.Linear (same parameters, same tensors) and undo the MLP fusion, e.g.
    to save or serve the trained model in BF16. Returns the number of layers."""
    n = 0
    for _, m in list(model.named_modules()):
        if m.__dict__.get("forward") is not None and getattr(m.forward, "__func__", None) is _fused_swiglu_forward:
            del m.forward
        for cname, sub in list(m.named_children()):
            if isinstance(sub, NVFP4Linear):
                lin = torch.nn.Linear(sub.in_features, sub.out_features, bias=sub.bias is not None, device="meta")
                lin.weight, lin.bias = sub.weight, sub.bias
                setattr(m, cname, lin)
                n += 1
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "nvfp4_recipe"):
        del cfg.nvfp4_recipe
    return n


def export_vllm(model: torch.nn.Module, out_dir: str, calib_batches, *, tokenizer=None, forward=None,
                dtype: torch.dtype = torch.bfloat16, groups=export.FUSED_GROUPS) -> dict:
    """Write a 4-bit checkpoint of a prepared, trained transformers model that vLLM serves with NVFP4 W4A4 kernels
    (``vllm serve out_dir``), as do TensorRT-LLM and SGLang (NVIDIA ModelOpt's NVFP4 format; see nvfp4.export).

    calib_batches   inputs for the activation ranges, e.g. a few dozen {"input_ids": ...} batches of real text
    tokenizer       saved alongside if given
    dtype           of the parameters that stay unquantized (embeddings, norms, LM head, BF16 layers)

    Returns {"files", "quantized", "excluded"}.
    """
    amax = export.calibrate(model, calib_batches, forward=forward)
    sd, quantized, excluded = export.modelopt_state_dict(model, amax, groups=groups, dtype=dtype)
    cfg = model.config.to_dict() if hasattr(model, "config") else {}
    cfg.pop("nvfp4_recipe", None)
    cfg.pop("quantization_config", None)
    cfg["torch_dtype"] = str(dtype).replace("torch.", "")
    files = export.save_checkpoint(out_dir, sd, excluded, config=cfg, recipe=recipe_of(model))
    gen = getattr(model, "generation_config", None)
    if gen is not None:
        gen.save_pretrained(out_dir)
        files.append("generation_config.json")
    if tokenizer is not None:
        files += [f for f in tokenizer.save_pretrained(out_dir) if isinstance(f, str)]
    return {"files": files, "quantized": quantized, "excluded": excluded}


__all__ = ["decoder_layers", "export_vllm", "prepare", "unprepare"]
