"""Recipes: the NVFP4 numerics choices as one value that can be attached to a model, saved and restored.

    from nvfp4 import Recipe, convert_linears
    convert_linears(model, recipe=Recipe.two_term())     # these layers use it, whatever else runs in the process
    json.dumps(Recipe.two_term().to_dict())              # store it with a checkpoint / in a config file

    with Recipe(four_six=True):                          # or: the process-wide default, for a scope
        ...

A recipe holds the switches that change what a layer computes (and so belong with a trained model):

    fprop_terms    1 or 2: forward activations in one or two NVFP4 terms (ops.set_fprop_terms)
    weight_blocks  "2d" (16x16 blocks, NVIDIA's recipe) or "1d" (ops.set_weight_blocks)
    four_six       Four Over Six block scales on round-to-nearest outputs (ops.set_four_six)
    ms_eden        MS-EDEN for the weight-gradient operands (ops.set_ms_eden)
    ms_eden_dgrad  MS-EDEN for the input-gradient operands too (ops.set_ms_eden(True, dgrad=True))

Not in a recipe: ``ops.set_high_precision`` (a training-phase switch: the BF16 tail flips it for every layer at
once), and the performance knobs ``ops.set_sm_margin`` / ``ops.set_dynamic_tiles`` (no effect on results).

A layer with ``recipe=None`` (the default) follows the process-wide setting, i.e. the ``ops.set_*`` switches,
which ``Recipe.activate()`` / ``with recipe:`` set together. A layer with its own recipe uses it in forward and
backward. ``fprop_terms`` and ``weight_blocks`` are passed to the kernels per call, so layers with different values
can share a process, a model and a ``torch.compile``'d graph. The other three are read by the quantizer kernels
from process-wide switches: a layer whose values differ from the process-wide ones sets them around its forward
and its backward (eager mode), and under ``torch.compile`` raises instead (activate the recipe before compiling).
Mixture-of-experts layers follow the process-wide setting.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch

from nvfp4 import ops

_STACK: list["Recipe"] = []  # recipes active through ``with``; each entry is the one to restore on exit


@dataclass(frozen=True)
class Recipe:
    """NVFP4 numerics choices (see the module docstring). Immutable and hashable."""

    fprop_terms: int = 1
    weight_blocks: str = "2d"
    four_six: bool = False
    ms_eden: bool = False
    ms_eden_dgrad: bool = False

    def __post_init__(self):
        if self.fprop_terms not in (1, 2):
            raise ValueError(f"fprop_terms must be 1 or 2, got {self.fprop_terms!r}")
        if self.weight_blocks not in ("2d", "1d"):
            raise ValueError(f"weight_blocks must be '2d' or '1d', got {self.weight_blocks!r}")
        if self.ms_eden_dgrad and not self.ms_eden:
            raise ValueError("ms_eden_dgrad needs ms_eden")
        for f in ("four_six", "ms_eden", "ms_eden_dgrad"):
            if not isinstance(getattr(self, f), bool):
                raise TypeError(f"{f} must be a bool, got {getattr(self, f)!r}")

    # --- presets ---------------------------------------------------------------------------------------------
    @classmethod
    def nvidia(cls) -> "Recipe":
        """NVIDIA's NVFP4 pretraining recipe (arXiv 2509.25149), the library's default: GPT-124M +1.34% vs BF16."""
        return cls()

    @classmethod
    def two_term(cls) -> "Recipe":
        """NVIDIA's recipe with two-term forward activations (v0.19): GPT-124M +0.70% vs BF16, -3.3% tokens/s."""
        return cls(fprop_terms=2)

    # --- serialization ---------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        """JSON-ready dict (with a format tag), e.g. for a checkpoint or a model config."""
        return {"format": "nvfp4-recipe/1", **dataclasses.asdict(self)}

    @classmethod
    def from_dict(cls, d: dict) -> "Recipe":
        """Inverse of to_dict. Unknown keys raise (a recipe from a newer version must not be silently dropped)."""
        d = dict(d)
        fmt = d.pop("format", "nvfp4-recipe/1")
        if fmt != "nvfp4-recipe/1":
            raise ValueError(f"unsupported recipe format {fmt!r}")
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown recipe fields {sorted(unknown)} (saved by a newer nvfp4?)")
        return cls(**d)

    # --- the process-wide setting ----------------------------------------------------------------------------
    @classmethod
    def active(cls) -> "Recipe":
        """The process-wide recipe (the current ``ops.set_*`` switches)."""
        return cls(fprop_terms=ops.fprop_terms(), weight_blocks=ops.weight_blocks(), four_six=ops.four_six(),
                   ms_eden=ops.ms_eden(), ms_eden_dgrad=ops.ms_eden_dgrad())

    def activate(self) -> "Recipe":
        """Make this the process-wide recipe (for layers with ``recipe=None``, MoE layers and the low-level ops).
        Returns the previous one."""
        prev = Recipe.active()
        ops.set_fprop_terms(self.fprop_terms)
        ops.set_weight_blocks(self.weight_blocks)
        _set_switches((self.four_six, self.ms_eden, self.ms_eden_dgrad))
        return prev

    def __enter__(self) -> "Recipe":
        _STACK.append(self.activate())
        return self

    def __exit__(self, *exc) -> bool:
        _STACK.pop().activate()
        return False

    @property
    def switches(self) -> tuple[bool, bool, bool]:
        """(four_six, ms_eden, ms_eden_dgrad): the switches the quantizer kernels read process-wide."""
        return (self.four_six, self.ms_eden, self.ms_eden_dgrad)


def _active_switches() -> tuple[bool, bool, bool]:
    return (ops.four_six(), ops.ms_eden(), ops.ms_eden_dgrad())


def _set_switches(sw) -> None:
    ops.set_four_six(sw[0])
    ops.set_ms_eden(sw[1], dgrad=sw[2])


def enter_switches(sw):
    """Set the kernels' process-wide switches to ``sw`` ((four_six, ms_eden, ms_eden_dgrad), or None: leave them)
    for a layer's forward or backward. Returns what exit_switches restores (None: nothing changed)."""
    if sw is None:
        return None
    cur = _active_switches()
    if sw == cur:
        return None
    if torch.compiler.is_compiling():
        raise RuntimeError(
            f"a layer's recipe sets (four_six, ms_eden, ms_eden_dgrad) = {sw}, the process-wide setting is {cur}: "
            "under torch.compile these must match. Call recipe.activate() before compiling (or give the layers "
            "recipe=None).")
    _set_switches(sw)
    return cur


def exit_switches(prev) -> None:
    if prev is not None:
        _set_switches(prev)


def terms_and_blocks(recipe: Recipe | None) -> tuple[int, str]:
    """(fprop_terms, weight_blocks) for a layer: its recipe's, or the process-wide ones."""
    if recipe is None:
        return ops.fprop_terms(), ops.weight_blocks()
    return recipe.fprop_terms, recipe.weight_blocks


def set_recipe(module: torch.nn.Module, recipe: Recipe | None) -> int:
    """Give every NVFP4 layer in ``module`` this recipe (None: follow the process-wide one). Returns the count."""
    from nvfp4.linear import NVFP4Linear
    if recipe is not None and not isinstance(recipe, Recipe):
        raise TypeError(f"expected a Recipe or None, got {type(recipe).__name__}")
    n = 0
    for m in module.modules():
        if isinstance(m, NVFP4Linear):
            m.recipe = recipe
            n += 1
    return n


def recipe_of(module: torch.nn.Module) -> Recipe | None:
    """The recipe the NVFP4 layers of ``module`` train with (their own, or for layers without one the process-wide
    one), or None if the module has no NVFP4 layers. Raises if they differ."""
    from nvfp4.linear import NVFP4Linear
    found = {m.recipe if m.recipe is not None else Recipe.active()
             for m in module.modules() if isinstance(m, NVFP4Linear)}
    if len(found) > 1:
        raise ValueError(f"the NVFP4 layers use {len(found)} different recipes: {sorted(map(repr, found))}")
    return next(iter(found), None)


__all__ = ["Recipe", "recipe_of", "set_recipe"]
