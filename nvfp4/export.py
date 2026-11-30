"""Export an NVFP4-trained model as a 4-bit checkpoint that inference servers load: NVIDIA ModelOpt's NVFP4 format,
which vLLM (``modelopt_fp4``; CUTLASS W4A4 kernels on RTX 50 since v0.10.1), TensorRT-LLM and SGLang read.

    from nvfp4 import export
    amax = export.calibrate(model, batches)                 # activation ranges (a few hundred sequences)
    sd, quantized, excluded = export.modelopt_state_dict(model, amax)
    export.save_checkpoint("out/", sd, excluded, config=model_config_dict)

(``nvfp4.hf.export_vllm`` does all three for a Hugging Face model, and copies the tokenizer.)

What is written, per NVFP4Linear (everything else -- embeddings, norms, BF16 layers such as the LM head -- is saved in
``dtype``, and the BF16 linear layers are listed as excluded from quantization):

    <name>.weight          uint8 [N, K/2]   E2M1 codes, element 2i in the low nibble, 2i+1 in the high nibble
    <name>.weight_scale    float8_e4m3fn [N, K/16]   block scales (row-major; 16x16 blocks repeat along rows)
    <name>.weight_scale_2  float32 []       tensor decode scale: weight = e2m1 * weight_scale * weight_scale_2
    <name>.input_scale     float32 []       activation amax / (6 * 448): the server quantizes activations with this
                                            static tensor scale and dynamic per-16-element block scales
    <name>.bias            dtype            if the layer has one

The weights are the training forward's own quantization (the layer's recipe: 16x16 or 1x16 blocks, Four Over Six),
so the served weights are bit-identical to the ones the model trained against -- except in groups of projections
that servers fuse into one GEMM (q/k/v, gate/up), which must share one tensor scale: there each weight is quantized
with the group's largest amax (what ModelOpt does), a second rounding of at most one E4M3 step per block.

The activations are served in one NVFP4 term with a calibrated static tensor scale. A model trained with two-term
activations (``Recipe.two_term``) is served with one: measure the served model's quality (on GPT-124M the two-term +
BF16-tail model evaluated with one-term 4-bit layers is +0.77% vs BF16; the default recipe's model +1.3%).
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable

import torch

from nvfp4 import reference as ref
from nvfp4.fused import unfused
from nvfp4.linear import NVFP4Linear
from nvfp4.recipe import Recipe

# projections that servers (vLLM, SGLang, TensorRT-LLM) fuse into one GEMM, by attribute name within one parent
FUSED_GROUPS = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"), ("w1", "w3"))
FP4_DENOM = ref.E2M1_MAX * ref.E4M3_MAX  # input_scale = amax / (6 * 448)


# --- calibration -------------------------------------------------------------------------------------------------

def calibrate(model: torch.nn.Module, batches: Iterable, *, forward: Callable | None = None) -> dict[str, torch.Tensor]:
    """Largest |input| of every NVFP4Linear of ``model`` over ``batches`` ({module name: fp32 scalar tensor}).

    Each batch is passed as ``model(**batch)`` if it is a dict, ``model(*batch)`` if a tuple / list, else
    ``model(batch)``; or as ``forward(model, batch)``. Runs under ``torch.no_grad()`` in eval mode (restored after),
    with the nvfp4.fused sub-blocks unfused (``fused.unfused``) so that every linear layer's input is observed.
    """
    amax: dict[str, torch.Tensor] = {}
    hooks = []

    def hook(name):
        def fn(mod, args):
            # of the bf16 activations the layer (and a server) quantizes: bf16(max |x|) = max |bf16(x)|
            a = args[0].detach().abs().amax().to(torch.bfloat16).float()
            amax[name] = a if name not in amax else torch.maximum(amax[name], a)
        return fn

    for name, mod in model.named_modules():
        if isinstance(mod, NVFP4Linear):
            hooks.append(mod.register_forward_pre_hook(hook(name)))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), unfused():  # fused sub-blocks call their linears as modules, so the hooks see them
            for batch in batches:
                if forward is not None:
                    forward(model, batch)
                elif isinstance(batch, dict):
                    model(**batch)
                elif isinstance(batch, (tuple, list)):
                    model(*batch)
                else:
                    model(batch)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    if not amax:
        raise ValueError("calibration saw no NVFP4Linear inputs: does the model have NVFP4 layers on the batches' path?")
    return {k: v.cpu() for k, v in amax.items()}


# --- weights -------------------------------------------------------------------------------------------------

def _layer_recipe(lin: NVFP4Linear) -> Recipe:
    return lin.recipe if lin.recipe is not None else Recipe.active()


def quantize_weight(weight: torch.Tensor, recipe: Recipe | None = None, amax: torch.Tensor | None = None):
    """(packed uint8 [N, K/2], block scales float8_e4m3fn [N, K/16], decode scale fp32 []) of a weight, exactly as the
    training forward quantizes it under ``recipe`` (default: the process-wide one) -- or with the tensor scale of
    ``amax`` instead of the weight's own (fused groups)."""
    r = recipe or Recipe.active()
    w = weight.detach()
    w = w.reshape(-1, w.shape[-1])
    data, scales, gdec = ref.quantize(w, block_2d=r.weight_blocks == "2d", four_six=r.four_six,
                                      amax=None if amax is None else amax.to(w.device))
    return data, scales.view(torch.float8_e4m3fn), gdec.reshape(()).float()


def dequantize(weight: torch.Tensor, weight_scale: torch.Tensor, weight_scale_2: torch.Tensor) -> torch.Tensor:
    """The fp32 values a server computes with: e2m1(weight) * weight_scale * weight_scale_2 (ModelOpt's formula)."""
    return ref.dequantize(weight, weight_scale.view(torch.uint8), weight_scale_2.float().reshape(()))


def _groups(model: torch.nn.Module, groups) -> dict[str, list[str]]:
    """{module name: names of the NVFP4Linear modules it shares a fused GEMM with (itself included)}."""
    out = {}
    for pname, parent in model.named_modules():
        children = dict(parent.named_children())
        for g in groups:
            members = [c for c in g if isinstance(children.get(c), NVFP4Linear)]
            if len(members) < 2:
                continue
            full = [f"{pname}.{c}" if pname else c for c in members]
            for f in full:
                out[f] = full
    return out


def modelopt_state_dict(model: torch.nn.Module, input_amax: dict[str, torch.Tensor], *,
                        groups=FUSED_GROUPS, dtype: torch.dtype = torch.bfloat16):
    """(state dict, names of the quantized linear layers, names of the linear layers left in ``dtype``) in ModelOpt's
    NVFP4 layout (see the module docstring). ``input_amax``: from ``calibrate``; ``groups``: attribute names of
    projections a server fuses (each group shares one weight tensor scale and one input scale)."""
    mods = dict(model.named_modules())
    lins = {n: m for n, m in mods.items() if isinstance(m, NVFP4Linear)}
    missing = sorted(set(lins) - set(input_amax))
    if missing:
        raise ValueError(f"no calibrated input range for {len(missing)} NVFP4 layers, e.g. {missing[:3]}: run "
                         "calibrate() on batches that reach every layer")
    fused = _groups(model, groups)
    for members in {tuple(v) for v in fused.values()}:
        rs = {_layer_recipe(lins[n]) for n in members}
        if len(rs) > 1:
            raise ValueError(f"fused projections {list(members)} have different recipes")
    w_amax = {n: m.weight.detach().float().abs().amax() for n, m in lins.items()}

    sd: dict[str, torch.Tensor] = {}
    quantized = sorted(lins)
    for name, lin in lins.items():
        members = fused.get(name, [name])
        amax = torch.stack([w_amax[n] for n in members]).max() if len(members) > 1 else None
        data, scale, scale2 = quantize_weight(lin.weight, _layer_recipe(lin), amax)
        x_amax = torch.stack([input_amax[n].float().reshape(()) for n in members]).max()
        sd[f"{name}.weight"] = data.cpu()
        sd[f"{name}.weight_scale"] = scale.cpu()
        sd[f"{name}.weight_scale_2"] = scale2.cpu()
        sd[f"{name}.input_scale"] = (x_amax / FP4_DENOM).reshape(()).float().cpu()
        if lin.bias is not None:
            sd[f"{name}.bias"] = lin.bias.detach().to(dtype).cpu()
    skip = {f"{n}.weight" for n in lins} | {f"{n}.bias" for n in lins}
    seen = set()  # tied parameters (an LM head sharing the embedding) are written once, under the first name
    for k, v in model.state_dict().items():
        if k in skip or k.endswith("._extra_state"):
            continue
        v = v.detach()
        key = (v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape), tuple(v.stride()), v.device)
        if v.numel() and key in seen:
            continue
        seen.add(key)
        sd[k] = (v.to(dtype) if v.is_floating_point() else v).cpu().clone()
    excluded = sorted(n for n, m in mods.items() if type(m) is torch.nn.Linear)
    return sd, quantized, excluded


# --- files ---------------------------------------------------------------------------------------------------

def quantization_config(excluded: list[str], producer: str | None = None) -> dict:
    """The ``quantization_config`` block of config.json (vLLM reads it first)."""
    from nvfp4 import __version__
    q = {"weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
         "input_activations": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
         "targets": ["Linear"]}
    return {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16, "kv_cache_quant_algo": None,
            "ignore": list(excluded), "exclude_modules": list(excluded),
            "producer": {"name": producer or "nvfp4-train-sm120", "version": __version__},
            "config_groups": {"group_0": q}}


def hf_quant_config(excluded: list[str], producer: str | None = None) -> dict:
    """hf_quant_config.json (TensorRT-LLM; vLLM reads it when config.json has no quantization_config)."""
    from nvfp4 import __version__
    return {"producer": {"name": producer or "nvfp4-train-sm120", "version": __version__},
            "quantization": {"quant_algo": "NVFP4", "group_size": 16, "kv_cache_quant_algo": None,
                             "exclude_modules": list(excluded)}}


def save_checkpoint(out_dir: str, state_dict: dict[str, torch.Tensor], excluded: list[str], *,
                    config: dict | None = None, recipe: Recipe | None = None, max_shard_bytes: int = 4 << 30) -> list[str]:
    """Write ``state_dict`` as safetensors (sharded above ``max_shard_bytes``, with model.safetensors.index.json),
    config.json (``config`` plus the quantization_config block; the training recipe under ``nvfp4_recipe``) and
    hf_quant_config.json into ``out_dir``. Returns the written file names."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    shards: list[dict[str, torch.Tensor]] = [{}]
    size = 0
    for k in sorted(state_dict):
        t = state_dict[k].contiguous()
        n = t.numel() * t.element_size()
        if shards[-1] and size + n > max_shard_bytes:
            shards.append({})
            size = 0
        shards[-1][k] = t
        size += n
    written = []
    meta = {"format": "pt"}
    if len(shards) == 1:
        save_file(shards[0], os.path.join(out_dir, "model.safetensors"), metadata=meta)
        written.append("model.safetensors")
    else:
        weight_map = {}
        for i, sh in enumerate(shards):
            fn = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
            save_file(sh, os.path.join(out_dir, fn), metadata=meta)
            weight_map.update({k: fn for k in sh})
            written.append(fn)
        total = sum(t.numel() * t.element_size() for t in state_dict.values())
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)
        written.append("model.safetensors.index.json")
    cfg = dict(config or {})
    cfg["quantization_config"] = quantization_config(excluded)
    if recipe is not None:
        cfg["nvfp4_recipe"] = recipe.to_dict()
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(out_dir, "hf_quant_config.json"), "w", encoding="utf-8") as f:
        json.dump(hf_quant_config(excluded), f, indent=2)
    return written + ["config.json", "hf_quant_config.json"]


# --- what a server computes (for checking an export) -------------------------------------------------------------

def server_quantize_activations(x: torch.Tensor, input_scale: torch.Tensor) -> torch.Tensor:
    """The dequantized NVFP4 activations a W4A4 server computes from bf16 ``x`` [M, K] with a static ``input_scale``,
    in vLLM's arithmetic (its scaled_fp4_quant kernel and ref_nvfp4_quant agree on every code): global scale
    gs = 1 / input_scale, block scale e4m3(gs * (block max * (1/6))), elements x * 1 / (scale * (1/gs)) rounded to
    E2M1 (nearest, ties to even, saturating). The values equal reference.quantize with the same amax except for
    elements within a float rounding of an E2M1 tie (about 0.1% of them), which the two orders of operations may
    round to different neighbours."""
    m, k = x.shape
    xb = x.to(torch.bfloat16).float().reshape(m, k // 16, 16)
    gs = 1.0 / input_scale.float().reshape(()).to(x.device)
    vmax = xb.abs().amax(-1, keepdim=True)
    scale = (gs * (vmax * (1.0 / ref.E2M1_MAX))).clamp(max=ref.E4M3_MAX).to(torch.float8_e4m3fn).float()
    inv = scale * (1.0 / gs)
    out_scale = 1.0 / (inv + (inv == 0) * 1e8)
    v = (xb * out_scale).clamp(-ref.E2M1_MAX, ref.E2M1_MAX)
    q = ref.e2m1_decode(ref.e2m1_round_rne(v)).float()
    return (q * (scale / gs)).reshape(m, k)


def served_linear(x: torch.Tensor, sd: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    """One exported linear layer as an NVFP4 W4A4 server computes it (pure PyTorch, slow): bf16 activations quantized
    with the static tensor scale input_scale and dynamic 16-element block scales (server_quantize_activations), times
    the dequantized weight, fp32 accumulation, plus the bias. For tests and spot checks of an export."""
    lead, k = x.shape[:-1], x.shape[-1]
    xd = server_quantize_activations(x.reshape(-1, k), sd[f"{name}.input_scale"])
    w = dequantize(sd[f"{name}.weight"].to(x.device), sd[f"{name}.weight_scale"].to(x.device),
                   sd[f"{name}.weight_scale_2"].to(x.device))
    y = xd @ w.t()
    if f"{name}.bias" in sd:
        y = y + sd[f"{name}.bias"].float().to(x.device)
    return y.reshape(*lead, -1)


__all__ = ["FUSED_GROUPS", "calibrate", "dequantize", "hf_quant_config", "modelopt_state_dict", "quantization_config",
           "quantize_weight", "save_checkpoint", "served_linear"]
