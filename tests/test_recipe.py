"""nvfp4.Recipe: per-layer numerics. A layer with a recipe computes exactly what it computes with recipe=None and the
same process-wide switches (forward and backward, bit for bit), independently of the other layers and of the
process-wide setting, which it leaves as it found it. CPU tests use the emulated backend; CUDA tests the kernels,
the fused sub-blocks and torch.compile."""
import copy
import json
import pickle

import pytest
import torch

from conftest import COMPILE_BACKEND, requires_sm120
from nvfp4 import NVFP4Linear, Recipe, convert_linears, ops, recipe_of, set_recipe
from nvfp4.fused import layernorm_linear, layernorm_mlp, rmsnorm_swiglu_mlp

RECIPES = {
    "two_term": Recipe.two_term(),
    "1d": Recipe(weight_blocks="1d"),
    "four_six": Recipe(four_six=True),
    "ms_eden": Recipe(ms_eden=True),
    "ms_eden_dgrad": Recipe(ms_eden=True, ms_eden_dgrad=True),
    "all": Recipe(fprop_terms=2, four_six=True, ms_eden=True),
}


@pytest.fixture(autouse=True)
def _restore():
    yield
    Recipe().activate()


# --- the value -----------------------------------------------------------------------------------------------

def test_defaults_and_presets():
    assert Recipe() == Recipe.nvidia() == Recipe.active()
    assert Recipe.two_term().fprop_terms == 2
    assert hash(Recipe.two_term()) == hash(Recipe(fprop_terms=2))


@pytest.mark.parametrize("bad", [dict(fprop_terms=3), dict(weight_blocks="2D"), dict(ms_eden_dgrad=True),
                                 dict(four_six=1)])
def test_validation(bad):
    with pytest.raises((ValueError, TypeError)):
        Recipe(**bad)


@pytest.mark.parametrize("name", list(RECIPES))
def test_serialization(name):
    r = RECIPES[name]
    d = json.loads(json.dumps(r.to_dict()))
    assert d["format"] == "nvfp4-recipe/1"
    assert Recipe.from_dict(d) == r
    assert pickle.loads(pickle.dumps(r)) == r
    with pytest.raises(ValueError, match="unknown"):
        Recipe.from_dict({**d, "new_field": 1})
    with pytest.raises(ValueError, match="format"):
        Recipe.from_dict({**d, "format": "nvfp4-recipe/9"})


def test_activate_and_scopes():
    r = Recipe(fprop_terms=2, weight_blocks="1d", four_six=True, ms_eden=True, ms_eden_dgrad=True)
    prev = r.activate()
    assert prev == Recipe() and Recipe.active() == r
    assert (ops.fprop_terms(), ops.weight_blocks(), ops.four_six(), ops.ms_eden(), ops.ms_eden_dgrad()) == \
        (2, "1d", True, True, True)
    prev.activate()
    assert Recipe.active() == Recipe()
    with Recipe.two_term():
        assert ops.fprop_terms() == 2
        with Recipe(four_six=True) as inner:
            assert Recipe.active() == inner
        assert Recipe.active() == Recipe.two_term()
    assert Recipe.active() == Recipe()
    with pytest.raises(KeyError), Recipe(four_six=True):  # restored when the block raises
        raise KeyError
    assert Recipe.active() == Recipe()


# --- layers (emulated backend: runs anywhere) ----------------------------------------------------------------

def _run(layer, x, seed=1):
    torch.manual_seed(seed)
    x = x.clone().requires_grad_(True)
    layer.zero_grad(set_to_none=True)
    y = layer(x)
    y.float().square().mean().backward()
    return y.detach(), x.grad, layer.weight.grad, layer.bias.grad


def _same(a, b):
    for u, v in zip(a, b, strict=True):
        assert (u is None and v is None) or torch.equal(u, v)


def _layer(device, backend, recipe=None, seed=0):
    torch.manual_seed(seed)
    return NVFP4Linear(256, 128, device=device, backend=backend, recipe=recipe)


@pytest.mark.parametrize("name", list(RECIPES))
def test_layer_recipe_equals_process_wide_emulated(name):
    _check_layer_recipe("cpu", "emulate", RECIPES[name])


def _check_layer_recipe(device, backend, r):
    x = torch.randn(3, 40, 256, device=device)
    own = _run(_layer(device, backend, r), x)
    assert Recipe.active() == Recipe()                       # the layer left the process-wide setting alone
    with r:
        ref = _run(_layer(device, backend, None), x)
    _same(own, ref)
    if r != Recipe():
        plain = _run(_layer(device, backend, None), x)       # and a layer without a recipe is unaffected
        assert not torch.equal(own[0], plain[0]) or not torch.equal(own[2], plain[2])


def test_layer_recipe_overrides_process_wide_emulated():
    """A layer's recipe wins over the process-wide one, in forward and backward (here: one term inside a two-term
    process, and 2d blocks inside a 1d process)."""
    x = torch.randn(2, 64, 256)
    with Recipe():
        ref = _run(_layer("cpu", "emulate", None), x)
    with Recipe(fprop_terms=2, weight_blocks="1d", four_six=True):
        own = _run(_layer("cpu", "emulate", Recipe()), x)
        assert Recipe.active() == Recipe(fprop_terms=2, weight_blocks="1d", four_six=True)
    _same(own, ref)


def test_model_helpers():
    m = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 128),
                            torch.nn.Linear(128, 100))
    names = convert_linears(m, recipe=Recipe.two_term(), backend="emulate")
    assert names == ["0", "2"]
    assert recipe_of(m) == Recipe.two_term()
    assert "recipe=Recipe(fprop_terms=2" in repr(m[0])
    assert copy.deepcopy(m)[0].recipe == Recipe.two_term()
    assert set_recipe(m, None) == 2 and recipe_of(m) == Recipe()  # None: the process-wide one
    m[0].recipe = Recipe(four_six=True)
    with pytest.raises(ValueError, match="different recipes"):
        recipe_of(m)
    assert recipe_of(torch.nn.Linear(4, 4)) is None
    with pytest.raises(TypeError):
        NVFP4Linear(128, 128, recipe={"fprop_terms": 2})
    with pytest.raises(TypeError):
        set_recipe(m, "two_term")


# --- CUDA --------------------------------------------------------------------------------------------------

@requires_sm120
@pytest.mark.parametrize("name", list(RECIPES))
def test_layer_recipe_equals_process_wide_cuda(name):
    _check_layer_recipe("cuda", "cuda", RECIPES[name])


def _block(kind, recipe, seed=0):
    torch.manual_seed(seed)
    d, f = 256, 512
    if kind == "rms":
        norm = torch.nn.RMSNorm(d, device="cuda")
        lins = [NVFP4Linear(d, f, device="cuda", recipe=recipe), NVFP4Linear(d, f, device="cuda", recipe=recipe),
                NVFP4Linear(f, d, device="cuda", recipe=recipe)]
    else:
        norm = torch.nn.LayerNorm(d, device="cuda")
        lins = [NVFP4Linear(d, f, device="cuda", recipe=recipe), NVFP4Linear(f, d, device="cuda", recipe=recipe)]
    return norm, lins


def _run_block(kind, norm, lins, x):
    torch.manual_seed(5)
    x = x.clone().requires_grad_(True)
    if kind == "rms":
        y = rmsnorm_swiglu_mlp(x, norm, *lins, residual=True)
    elif kind == "ln":
        y = layernorm_mlp(x, norm, *lins, residual=True)
    else:
        y = layernorm_linear(x, norm, lins[0])
    y.float().square().mean().backward()
    return [y.detach(), x.grad, norm.weight.grad] + [lin.weight.grad for lin in lins]


@requires_sm120
@pytest.mark.parametrize("kind", ["ln", "rms", "qkv"])
@pytest.mark.parametrize("name", ["two_term", "1d", "four_six", "ms_eden_dgrad"])
def test_fused_block_recipe(kind, name):
    r = RECIPES[name]
    x = torch.randn(2, 96, 256, device="cuda")
    own = _run_block(kind, *_block(kind, r), x)
    assert Recipe.active() == Recipe()
    with r:
        ref = _run_block(kind, *_block(kind, None), x)
    _same(own, ref)


@requires_sm120
def test_fused_block_needs_one_recipe():
    norm, lins = _block("ln", None)
    lins[1].recipe = Recipe.two_term()
    with pytest.raises(ValueError, match="same recipe"):
        layernorm_mlp(torch.randn(4, 256, device="cuda"), norm, *lins)


@requires_sm120
def test_weight_cache_follows_layer_blocks():
    """The weight cache is keyed on the layer's weight blocks: switching a layer's recipe re-quantizes."""
    torch.manual_seed(0)
    lin = NVFP4Linear(256, 256, device="cuda", cache_weight_quantization=True)
    x = torch.randn(64, 256, device="cuda")
    with torch.no_grad():
        y2d = lin(x)
        lin.recipe = Recipe(weight_blocks="1d")
        y1d = lin(x)
        lin.recipe = None
        with Recipe(weight_blocks="1d"):
            assert torch.equal(lin(x), y1d)
    assert not torch.equal(y2d, y1d)
    assert (lin.weight_quant_cache.misses, lin.weight_quant_cache.hits) == (2, 1)  # 2d, 1d, then 1d again


@requires_sm120
def test_compile_with_layer_recipe():
    """fprop_terms / weight_blocks per layer trace without graph breaks (fullgraph) and match eager."""
    torch.manual_seed(0)
    m = torch.nn.Sequential(NVFP4Linear(256, 512, device="cuda", recipe=Recipe.two_term()), torch.nn.GELU(),
                            NVFP4Linear(512, 256, device="cuda", recipe=Recipe(weight_blocks="1d")))
    x = torch.randn(128, 256, device="cuda")
    with torch.no_grad():
        eager = m(x)
        compiled = torch.compile(m, backend=COMPILE_BACKEND, fullgraph=True)(x)
    torch.testing.assert_close(compiled, eager, atol=0, rtol=0)


@requires_sm120
def test_compile_rejects_switches_that_differ():
    torch._dynamo.reset()
    lin = NVFP4Linear(256, 256, device="cuda", recipe=Recipe(four_six=True))
    x = torch.randn(64, 256, device="cuda")
    with pytest.raises(Exception, match="process-wide setting"):
        with torch.no_grad():
            torch.compile(lin, backend=COMPILE_BACKEND, fullgraph=True)(x)
    torch._dynamo.reset()
    with Recipe(four_six=True), torch.no_grad():  # activated before compiling: fine
        torch.testing.assert_close(torch.compile(lin, backend=COMPILE_BACKEND, fullgraph=True)(x), lin(x),
                                   atol=0, rtol=0)
