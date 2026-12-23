"""rmsnorm-residual: vLLM `fused_add_rms_norm` semantics.

    h            = x + residual                      (computed in fp32, no intermediate rounding)
    residual_out = h                                 (stored in the compute dtype)
    out          = h * rsqrt(mean(h^2, axis=-1) + EPS) * weight

x, residual: [T, H] (T = tokens scheduled in the engine step, H = hidden size); weight: [H]; EPS = 1e-6.
The sum of squares MUST be accumulated in fp32: the `precision_trap` distribution drives |h| to ~3e4, where an fp16
accumulator overflows to inf for any realistic H.
"""
from __future__ import annotations

import numpy as np

from ..distributions import make_values
from ..shapes.model_dims import MODELS
from ..shapes.sampler import quantile_values
from . import OperatorDef, TensorDef

EPS = 1e-6


def _make_inputs(shape: dict, dtype: str, seed: int, dist: str) -> dict:
    t, h = shape["T"], shape["H"]
    x = make_values(dist, (t, h), seed, dtype)
    residual = make_values("normal", (t, h), seed + 7919, dtype)
    weight = 1.0 + 0.1 * make_values("normal", (h,), seed + 104729, dtype)
    return {"x": x, "residual": residual, "weight": weight}


def _reference(inp: dict, shape: dict, dtype: str) -> dict:
    h = inp["x"] + inp["residual"]
    inv = 1.0 / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + EPS)
    return {"out": h * inv * inp["weight"], "residual_out": h}


def _timing_shapes(trace, rng: np.random.Generator, n: int) -> list[dict]:
    """T from the per-step token distribution (p50/p75/p90/p99); H cycles through real model hidden sizes."""
    hs = [MODELS[m].hidden_size for m in ("llama-3.1-8b", "qwen2.5-7b", "qwen3-30b-a3b")]
    # T >= 384: below that the op moves too few bytes to clear the 5 us launch-bound SOL floor on the fastest target
    # device (v5e, 819 GB/s), where S would measure launch overhead (protocol scoring.min_timing_sol_s).
    ts = quantile_values(trace.step_tokens, (50, 75, 90, 99), 384, 8192)
    return [{"T": ts[i % len(ts)], "H": hs[i % len(hs)]} for i in range(n)]


OP = OperatorDef(
    name="rmsnorm-residual",
    inputs=(TensorDef("x"), TensorDef("residual"), TensorDef("weight")),
    outputs=(TensorDef("out"), TensorDef("residual_out")),
    make_inputs=_make_inputs,
    reference=_reference,
    visible_shapes=({"T": 5, "H": 1536}, {"T": 33, "H": 2048}),
    timing_shapes=_timing_shapes,
    description="fused residual-add + RMSNorm (vLLM fused_add_rms_norm semantics), eps=1e-6, fp32 accumulation",
)
