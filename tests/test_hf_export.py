"""Hugging Face integration (nvfp4.hf) and the 4-bit export (nvfp4.export), on small randomly initialized Llama /
Qwen2 models (no downloads). Exported weights must be the training forward's own quantization bit for bit (fused
q/k/v and gate/up groups: re-quantized with the group's shared tensor scale), and a server's W4A4 computation of the
exported tensors must reproduce the trained model's 4-bit forward."""
import json
import os

import pytest
import torch

from conftest import requires_sm120
from nvfp4 import NVFP4Linear, Recipe, export, ops
from nvfp4.linear import quantized_weight

transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")
import nvfp4.hf as nhf  # noqa: E402


def _tiny(arch="llama", layers=4, device="cpu"):
    torch.manual_seed(0)
    common = dict(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=layers,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    if arch == "llama":
        cfg = transformers.LlamaConfig(**common, tie_word_embeddings=False)
    else:
        cfg = transformers.Qwen2Config(**common, tie_word_embeddings=True)
    cfg._attn_implementation = "sdpa"
    return transformers.AutoModelForCausalLM.from_config(cfg).to(device)


# --- conversion bookkeeping (any device: emulated backend) -----------------------------------------------------------

@pytest.mark.parametrize("arch", ["llama", "qwen2"])
def test_prepare_keeps_recipe_layers_in_bf16(arch):
    m = _tiny(arch)
    names = nhf.prepare(m, backend="emulate")
    assert nhf.decoder_layers(m)[0] == "model.layers"
    # layers 0, 1 converted (7 projections each); 2, 3 (the last two) and the LM head kept
    assert len(names) == 14 and all(n.startswith(("model.layers.0.", "model.layers.1.")) for n in names)
    assert type(m.lm_head) is torch.nn.Linear
    assert type(m.model.layers[3].mlp.gate_proj) is torch.nn.Linear
    assert m.model.layers[0].self_attn.k_proj.recipe == Recipe.two_term()
    assert m.config.nvfp4_recipe == Recipe.two_term().to_dict()
    assert "forward" not in m.model.layers[0].mlp.__dict__  # the fused MLP needs the CUDA backend
    n = nhf.unprepare(m)
    assert n == 14 and not any(isinstance(x, NVFP4Linear) for x in m.modules())
    assert not hasattr(m.config, "nvfp4_recipe")


def test_prepare_options():
    m = _tiny(layers=6)
    names = nhf.prepare(m, recipe=None, bf16_last_layers=1, bf16_first_layers=1, skip=("model.layers.2.mlp",),
                        backend="emulate")
    layers = {int(n.split(".")[2]) for n in names}
    assert layers == {1, 2, 3, 4}
    assert type(m.model.layers[2].mlp.up_proj) is torch.nn.Linear
    assert m.model.layers[1].self_attn.q_proj.recipe is None


def test_state_dict_names_unchanged(tmp_path):
    m = _tiny()
    keys = list(m.state_dict())
    nhf.prepare(m, backend="emulate")
    assert list(m.state_dict()) == keys
    m.save_pretrained(tmp_path)
    back = transformers.AutoModelForCausalLM.from_pretrained(tmp_path)
    for k, v in m.state_dict().items():
        assert torch.equal(back.state_dict()[k], v), k


# --- CUDA: training, fusion, export ----------------------------------------------------------------------------

def _batch(n=4, t=64, vocab=512, seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (n, t), generator=g).cuda()
    return {"input_ids": ids, "labels": ids}


@requires_sm120
@pytest.mark.parametrize("arch", ["llama", "qwen2"])
def test_train_prepared_model(arch):
    m = _tiny(arch, device="cuda")
    base = _tiny(arch, device="cuda")
    nhf.prepare(m, fuse_wgrad_accumulation=True)
    assert "forward" in m.model.layers[0].mlp.__dict__  # fused SwiGLU
    b = _batch()
    with torch.autocast("cuda", torch.bfloat16):
        l0, lb = m(**b).loss.item(), base(**b).loss.item()
    assert abs(l0 - lb) / lb < 0.02, (l0, lb)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(40):  # memorize one batch
        with torch.autocast("cuda", torch.bfloat16):
            loss = m(**b).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    assert loss.item() < 0.5 * l0
    # high precision (the BF16 tail) computes exactly what the plain model computes
    nhf.unprepare(base)
    base.load_state_dict(m.state_dict())
    ops.set_high_precision(True)
    try:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            torch.testing.assert_close(m(**b).logits, base(**b).logits, atol=0, rtol=0)
    finally:
        ops.set_high_precision(False)


@requires_sm120
@pytest.mark.parametrize("recipe", [Recipe(), Recipe(weight_blocks="1d"), Recipe(four_six=True)],
                         ids=["2d", "1d", "four_six"])
def test_export_weights_are_the_trained_quantization(recipe):
    m = _tiny(device="cuda")
    nhf.prepare(m, recipe=recipe)
    amax = export.calibrate(m, [_batch(seed=s) for s in range(3)])
    sd, quantized, excluded = export.modelopt_state_dict(m, amax)
    assert len(quantized) == 14 and "lm_head" in excluded and "model.layers.3.mlp.down_proj" in excluded
    mods = dict(m.named_modules())
    for name in quantized:
        lin = mods[name]
        w = export.dequantize(sd[f"{name}.weight"], sd[f"{name}.weight_scale"], sd[f"{name}.weight_scale_2"])
        assert sd[f"{name}.weight"].dtype == torch.uint8 and sd[f"{name}.weight_scale"].dtype == torch.float8_e4m3fn
        assert sd[f"{name}.weight_scale_2"].shape == () and sd[f"{name}.input_scale"].shape == ()
        with recipe:
            wq, _ = quantized_weight(lin.weight, False, "cuda", None)
        trained = wq.dequantize().cpu()
        if name.endswith(("o_proj", "down_proj")):  # not fused by servers: the training quantization, bit for bit
            assert torch.equal(w, trained), name
        else:  # fused groups: quantized with the group's largest amax, about as accurate
            members = [f"{name.rsplit('.', 1)[0]}.{p}" for p in
                       (("q_proj", "k_proj", "v_proj") if "self_attn" in name else ("gate_proj", "up_proj"))]
            gmax = max(mods[n].weight.detach().abs().max() for n in members)
            want = export.dequantize(*export.quantize_weight(lin.weight, recipe, gmax))
            assert torch.equal(w, want.cpu()), name
            master = lin.weight.detach().float().cpu()
            assert (w - master).square().mean() < 1.5 * (trained - master).square().mean(), name
    for layer in ("model.layers.0", "model.layers.1"):
        for grp in (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")):
            pre = "self_attn" if grp[0] == "q_proj" else "mlp"
            s2 = {sd[f"{layer}.{pre}.{p}.weight_scale_2"].item() for p in grp}
            si = {sd[f"{layer}.{pre}.{p}.input_scale"].item() for p in grp}
            assert len(s2) == 1 and len(si) == 1
    # input_scale is the calibrated amax / (6 * 448)
    assert sd["model.layers.0.self_attn.o_proj.input_scale"].item() == pytest.approx(
        amax["model.layers.0.self_attn.o_proj"].item() / 2688, rel=1e-6)


@requires_sm120
@pytest.mark.parametrize("arch", ["llama", "qwen2"])
def test_served_model_matches_trained_forward(arch, tmp_path):
    """Replace every NVFP4 layer by what a W4A4 server computes from the exported tensors: the logits match the
    model's own (one-term) 4-bit forward, and the files load back."""
    m = _tiny(arch, device="cuda")
    nhf.prepare(m, recipe=Recipe())
    b = _batch(seed=7)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        want = m(**b).logits.float()
    out = nhf.export_vllm(m, str(tmp_path), [_batch(seed=s) for s in range(4)] + [b])
    from safetensors.torch import load_file
    sd = load_file(os.path.join(tmp_path, "model.safetensors"))
    mods = dict(m.named_modules())
    for layer in m.model.layers:  # the fused MLP calls its linears' kernels directly: unfuse it
        layer.mlp.__dict__.pop("forward", None)
    for name in out["quantized"]:
        lin = mods[name]
        lin.forward = (lambda n: (lambda x, residual=None: export.served_linear(x, sd, n).to(x.dtype)))(name)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        got = m(**b).logits.float()
    nhf.unprepare(m)
    for lin in m.modules():
        lin.__dict__.pop("forward", None)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        bf16 = m(**b).logits.float()
    # the served model is as close to the BF16 model as the trained 4-bit forward (static activation scales and
    # the fused groups' shared scales cost nothing measurable; on this random model both are ~27% off in logits)
    rel = lambda a, c: ((a - c).norm() / c.norm()).item()  # noqa: E731
    assert rel(got, bf16) < 1.1 * rel(want, bf16), (rel(got, bf16), rel(want, bf16))
    cfg = json.load(open(os.path.join(tmp_path, "config.json")))
    q = cfg["quantization_config"]
    assert q["quant_method"] == "modelopt" and q["quant_algo"] == "NVFP4" and "lm_head" in q["ignore"]
    assert cfg["nvfp4_recipe"] == Recipe().to_dict() and cfg["model_type"] == arch
    hq = json.load(open(os.path.join(tmp_path, "hf_quant_config.json")))
    assert hq["quantization"]["quant_algo"] == "NVFP4"
    if arch == "qwen2":  # biases of q / k / v are exported; the tied LM head is not written twice
        assert "model.layers.0.self_attn.q_proj.bias" in sd
        assert "model.embed_tokens.weight" in sd and "lm_head.weight" not in sd
    else:
        assert "lm_head.weight" in sd


@requires_sm120
@pytest.mark.parametrize("bias", [False, True])
def test_served_linear_matches_layer(bias):
    """One layer, calibrated on its own input: a server quantizes the activations to the same block scales and (but
    for elements at E2M1 rounding ties, which its order of float operations may round the other way) the same values
    as the layer, and its W4A4 result equals the layer's NVFP4 forward up to those and the bf16 output rounding."""
    from nvfp4 import reference as ref
    torch.manual_seed(3)
    lin = NVFP4Linear(384, 256, bias=bias, device="cuda")
    m = torch.nn.Sequential(lin)
    x = torch.randn(200, 384, device="cuda") * 3
    sd, quantized, excluded = export.modelopt_state_dict(m, export.calibrate(m, [x]))
    assert quantized == ["0"] and excluded == []
    served_x = export.server_quantize_activations(x, sd["0.input_scale"])
    ours_x = ref.dequantize(*ref.quantize(x.to(torch.bfloat16).float(), amax=sd["0.input_scale"].cuda() * 2688.0))
    # same values up to the last bit of the dequantizing multiply (scale / gs vs scale * gdec), but for ties
    assert torch.isclose(served_x, ours_x, rtol=1e-6, atol=0).float().mean() > 0.995
    with torch.no_grad():
        y = lin(x).float()
    ys = export.served_linear(x, sd, "0")
    assert ((ys - y).norm() / y.norm()).item() < 3e-2


@requires_sm120
def test_sharded_checkpoint(tmp_path):
    m = _tiny(device="cuda")
    nhf.prepare(m)
    amax = export.calibrate(m, [_batch()])
    sd, _, excluded = export.modelopt_state_dict(m, amax)
    files = export.save_checkpoint(str(tmp_path), sd, excluded, max_shard_bytes=1 << 20)
    idx = json.load(open(os.path.join(tmp_path, "model.safetensors.index.json")))
    assert len({*idx["weight_map"].values()}) > 1 and set(idx["weight_map"]) == set(sd)
    assert "config.json" in files


def test_calibrate_needs_nvfp4_layers():
    with pytest.raises(ValueError, match="no NVFP4Linear"):
        export.calibrate(torch.nn.Linear(4, 4), [torch.randn(2, 4)])
