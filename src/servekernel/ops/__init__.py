"""Operator definitions: the trusted, framework-neutral half of a task (numpy only).

An `OperatorDef` knows how to build inputs for a shape + distribution + seed, how to compute the float64 truth, which
shapes are visible to the agent, and how to draw timing shapes from a serving trace. It is shared by the
`-gpu` (Triton) and `-tpu` (Pallas) variants of an operator, so the numeric contract cannot drift between platforms.

Kernel calling convention (stated in every instruction.md):
  GPU / Triton :  kernel(*inputs, *outputs)   # outputs are pre-allocated, NaN-poisoned, guard-banded; write in place
  TPU / Pallas :  kernel(*inputs) -> output   # a jax array, or a tuple of arrays for several outputs
Inputs arrive in `OperatorDef.inputs` order, outputs in `OperatorDef.outputs` order. Constants (eps, ...) are fixed
by the operator and stated in the instruction; nothing else is passed.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..dtypes import FINITE_MAX, is_float, round_to

TENSOR_KINDS = ("float", "fp32", "int32", "int64", "int8", "uint8")


@dataclass(frozen=True)
class TensorDef:
    """`kind`: "float" = the device compute dtype; "fp32" = always float32; otherwise an integer dtype."""
    name: str
    kind: str = "float"

    def __post_init__(self):
        if self.kind not in TENSOR_KINDS:
            raise ValueError(f"tensor {self.name}: kind {self.kind!r} not in {TENSOR_KINDS}")

    def dtype_name(self, compute_dtype: str) -> str:
        return {"float": compute_dtype, "fp32": "fp32"}.get(self.kind, self.kind)


@dataclass(frozen=True)
class OperatorDef:
    name: str
    inputs: tuple
    outputs: tuple
    make_inputs: Callable            # (shape: dict, dtype: str, seed: int, distribution: str) -> {name: ndarray}
    reference: Callable              # (inputs: {name: ndarray}, shape: dict, dtype: str) -> {name: float64/int ndarray}
    visible_shapes: tuple            # shapes the agent can see and benchmark against
    timing_shapes: Callable          # (trace: TraceStats, rng: Generator, n: int) -> [shape dict]
    shape_ok: Callable = field(default=lambda shape: True)       # joint constraints between shape params
    check: Callable | None = None    # optional custom checker: (inputs, outputs, ref, shape, dtype) -> (ok, detail)
    description: str = ""

    def input_names(self) -> list[str]:
        return [t.name for t in self.inputs]

    def output_names(self) -> list[str]:
        return [t.name for t in self.outputs]


@dataclass
class Case:
    """One concrete (shape, distribution, seed) instance: rounded inputs plus the float64/int truth."""
    shape: dict
    dtype: str
    distribution: str
    seed: int
    inputs: dict
    reference: dict


def get_operator(name: str) -> OperatorDef:
    mod_name = f"servekernel.ops.{name.replace('-', '_')}"
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError as e:
        if e.name == mod_name:
            raise KeyError(f"unknown operator {name!r} (no module {mod_name})") from e
        raise
    op = getattr(mod, "OP", None)
    if not isinstance(op, OperatorDef):
        raise KeyError(f"{mod_name} does not define OP: OperatorDef")
    return op


def materialize(op: OperatorDef, shape: dict, dtype: str, seed: int, distribution: str, *,
                inputs_only: bool = False) -> Case:
    """Build a case. Float inputs are rounded to the compute dtype BEFORE the reference is evaluated.

    `inputs_only` skips the (expensive, float64) reference: for timing inputs, whose outputs are never judged."""
    if not op.shape_ok(shape):
        raise ValueError(f"{op.name}: shape {shape} violates the operator's joint constraints")
    raw = op.make_inputs(shape, dtype, seed, distribution)
    inputs: dict = {}
    for t in op.inputs:
        if t.name not in raw:
            raise KeyError(f"{op.name}.make_inputs did not return {t.name!r}")
        a = np.asarray(raw[t.name])
        want = t.dtype_name(dtype)
        if is_float(want):
            inputs[t.name] = round_to(a, want)
        else:
            inputs[t.name] = a.astype(np.dtype({"int8": "int8", "uint8": "uint8", "int32": "int32",
                                                "int64": "int64"}[want]))
    for t in op.inputs:                                  # a generator bug must fail loudly, never reach a verdict
        a = inputs[t.name]
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise ValueError(
                f"{op.name}: input {t.name!r} has non-finite values after rounding to {t.dtype_name(dtype)} "
                f"(shape {shape}, distribution {distribution}). make_inputs must pass the real `dtype` to "
                f"distributions.make_values (not 'fp32') so fp16 values are clipped to a safe range.")
    if inputs_only:
        return Case(shape=dict(shape), dtype=dtype, distribution=distribution, seed=seed, inputs=inputs, reference={})
    ref_in = {k: (v.astype(np.float64) if v.dtype.kind == "f" else v) for k, v in inputs.items()}
    with np.errstate(all="ignore"):
        ref = op.reference(ref_in, shape, dtype)
    missing = [t.name for t in op.outputs if t.name not in ref]
    if missing:
        raise KeyError(f"{op.name}.reference did not return {missing}")
    for t in op.outputs:
        r = np.asarray(ref[t.name])
        want = t.dtype_name(dtype)
        if r.dtype.kind == "f":
            if not np.isfinite(r).all():
                raise ValueError(f"{op.name}: reference output {t.name!r} is non-finite for shape {shape}, "
                                 f"distribution {distribution}: the generator produced invalid inputs")
            if want in FINITE_MAX and np.abs(r).max(initial=0.0) > FINITE_MAX[want]:
                raise ValueError(f"{op.name}: reference output {t.name!r} overflows {want} "
                                 f"(|max|={np.abs(r).max():.4g} > {FINITE_MAX[want]:.4g}) for shape {shape}, "
                                 f"distribution {distribution}: scale the generated data down")
    return Case(shape=dict(shape), dtype=dtype, distribution=distribution, seed=seed, inputs=inputs, reference=ref)
