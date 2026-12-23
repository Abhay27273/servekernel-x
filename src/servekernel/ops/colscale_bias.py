"""colscale-bias (T4 diagnose tasks): out[r, c] = x[r, c] * scale[c] + bias[c] for a row-major [R, C] matrix.

The operator is deliberately trivial: the two T4 tasks plant ONE performance problem in an otherwise correct kernel
(uncoalesced access on GPU, tiny BlockSpec tiles on TPU) and ask the agent to find and fix it. Accumulation is a single
fp32 multiply-add, rounded once to the compute dtype.
"""
from __future__ import annotations

import numpy as np

from ..distributions import make_values
from . import OperatorDef, TensorDef


def _make_inputs(shape: dict, dtype: str, seed: int, dist: str) -> dict:
    r, c = shape["R"], shape["C"]
    x = make_values(dist, (r, c), seed, dtype)
    scale = 1.0 + 0.1 * make_values("normal", (c,), seed + 7919, dtype)
    bias = 0.1 * make_values("normal", (c,), seed + 104729, dtype)
    return {"x": x, "scale": scale, "bias": bias}


def _reference(inp: dict, shape: dict, dtype: str) -> dict:
    return {"out": inp["x"] * inp["scale"][None, :] + inp["bias"][None, :]}


def _timing_shapes(trace, rng: np.random.Generator, n: int) -> list[dict]:
    """Fixed, not trace-derived: the point of a diagnose task is the access pattern, which needs a wide, tall matrix."""
    shapes = [(4096, 4096), (8192, 2048), (2048, 8192), (12288, 4096)]
    return [{"R": shapes[i % 4][0], "C": shapes[i % 4][1]} for i in range(n)]


OP = OperatorDef(
    name="colscale-bias",
    inputs=(TensorDef("x"), TensorDef("scale"), TensorDef("bias")),
    outputs=(TensorDef("out"),),
    make_inputs=_make_inputs,
    reference=_reference,
    visible_shapes=({"R": 64, "C": 1024}, {"R": 300, "C": 2048}),
    timing_shapes=_timing_shapes,
    description="per-column scale and bias of a row-major [R, C] matrix (the vehicle for the T4 diagnose tasks)",
)
