"""silu-and-mul: the gated-MLP activation of Llama / Qwen / Mistral FFNs (vLLM `silu_and_mul`).

    x    [T, 2*I]       gate_up projection output: gate = x[:, :I], up = x[:, I:]
    out  [T, I]         silu(gate) * up,   silu(z) = z * sigmoid(z) = z / (1 + exp(-z))

silu is evaluated in fp32 and the product is rounded once to the compute dtype. exp(-z) overflows fp32 for
z < -88.7 and exp(z) for z > 88.7, so a sigmoid written as exp(z) / (1 + exp(z)) turns into inf / inf = NaN for large
positive z. The `heavy_tail` and `adversarial` distributions therefore plant gate values far outside +-88 (down to
+-30000, both signs in every row) plus values at the exp over/underflow thresholds.

The `up` operand is limited so that |silu(gate) * up| <= 2e4 everywhere: the float64 reference would otherwise be
finite while the fp16 output overflows to inf, which would fail even a perfect kernel.
"""
from __future__ import annotations

import numpy as np

from ..distributions import make_values
from ..shapes.model_dims import MODELS
from ..shapes.sampler import quantile_values
from . import OperatorDef, TensorDef

# All multiples of 128 (TPU lane width): Qwen1.5-MoE/DeepSeek-V2-Lite expert width, 2048, TinyLlama/Qwen-1.5 7B,
# Llama-2-7B, Llama-3-8B, Qwen2.5-7B.
I_CHOICES = (1408, 2048, 5632, 11008, 14336, 18944)
PRODUCT_LIMIT = 2.0e4                    # |silu(gate) * up| bound (fp16 max is 65504)
T_TIMING_MIN = 64                        # 6*I bytes per token (>= 6*14336 here): keeps SOL above the launch-bound floor

# (fraction of extra extreme gate values, [lo, hi] magnitude range) per distribution. Every row additionally gets one
# strongly positive and one strongly negative gate value, so no case is without either failure mode.
_EXTREME = {"heavy_tail": (0.01, (30.0, 3000.0)), "adversarial": (0.05, (20.0, 30000.0))}
# Exact edges of exp(+-z) in fp32: overflow at ~88.72, normal underflow at -87.3, denormal flush at about -103.97.
_THRESHOLDS = np.array([-30000.0, -1000.0, -104.0, -103.0, -89.0, -88.72, -88.0, -20.0, -17.0,
                        17.0, 20.0, 88.0, 88.72, 89.0, 104.0, 1000.0, 30000.0])


def silu(z: np.ndarray) -> np.ndarray:
    """Stable silu in float64: exp is only ever evaluated at non-positive arguments, so it cannot overflow."""
    e = np.exp(-np.abs(z))
    return z * (np.where(z >= 0, 1.0, e) / (1.0 + e))


def _log_uniform(rng: np.random.Generator, lo: float, hi: float, size) -> np.ndarray:
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size=size))


def _row_blocks(t: int, i: int, max_elems: int = 1 << 22):
    """Row slices of at most ~max_elems elements: bounds float64 temporaries for the T=8192, I=18944 corner."""
    step = max(1, max_elems // max(i, 1))
    return [slice(r, min(r + step, t)) for r in range(0, t, step)]


def _make_inputs(shape: dict, dtype: str, seed: int, dist: str) -> dict:
    t, i = shape["T"], shape["I"]
    # `dtype` (not "fp32"): fp16 draws are clipped to the fp16 range instead of overflowing to inf on rounding.
    x = make_values(dist, (t, 2 * i), seed, dtype).astype(np.float32)
    gate, up = x[:, :i], x[:, i:]                       # views into x
    if dist in _EXTREME:
        rng = np.random.default_rng([seed, 0x51E5])
        frac, (lo, hi) = _EXTREME[dist]
        hit = rng.random((t, i)) < frac
        mag = _log_uniform(rng, lo, hi, int(hit.sum()))
        gate[hit] = np.where(rng.random(mag.shape) < 0.5, -mag, mag)
        rows = np.arange(t)
        pos_col = rng.integers(0, i, size=t)
        neg_col = (pos_col + 1 + rng.integers(0, i - 1, size=t)) % i      # a different column than pos_col
        gate[rows, pos_col] = _log_uniform(rng, max(lo, 30.0), hi, t)
        gate[rows, neg_col] = -_log_uniform(rng, max(lo, 30.0), hi, t)
        if dist == "adversarial":
            edge = rng.random((t, i)) < 0.02
            gate[edge] = rng.choice(_THRESHOLDS, size=int(edge.sum()))
    for rows_ in _row_blocks(t, i):
        limit = PRODUCT_LIMIT / np.maximum(np.abs(silu(gate[rows_].astype(np.float64))), 1.0)
        up[rows_] = np.clip(up[rows_], -limit, limit)
    return {"x": x}


def _reference(inp: dict, shape: dict, dtype: str) -> dict:
    t, i = shape["T"], shape["I"]
    x = inp["x"]
    out = np.empty((t, i), dtype=np.float64)
    for rows_ in _row_blocks(t, i):
        out[rows_] = silu(x[rows_, :i]) * x[rows_, i:]
    return {"out": out}


def _timing_shapes(trace, rng: np.random.Generator, n: int) -> list[dict]:
    """T from the per-step token distribution; I cycles through real model intermediate sizes of the shape class."""
    inter = [MODELS[m].intermediate_size for m in ("llama-3.1-8b", "qwen2.5-7b")
             if MODELS[m].intermediate_size in I_CHOICES]
    ts = quantile_values(trace.step_tokens, (50, 75, 90, 99), T_TIMING_MIN, 8192)
    return [{"T": ts[j % len(ts)], "I": inter[j % len(inter)]} for j in range(n)]


OP = OperatorDef(
    name="silu-and-mul",
    inputs=(TensorDef("x"),),
    outputs=(TensorDef("out"),),
    make_inputs=_make_inputs,
    reference=_reference,
    visible_shapes=({"T": 5, "I": 1408}, {"T": 33, "I": 2048}, {"T": 9, "I": 5632}),
    timing_shapes=_timing_shapes,
    description="gated-MLP activation silu(x[:, :I]) * x[:, I:] (vLLM silu_and_mul), fp32 silu, overflow-stable",
)
