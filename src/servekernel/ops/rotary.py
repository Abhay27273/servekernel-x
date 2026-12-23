"""rotary: NeoX-style rotary position embedding (vLLM `rotary_embedding`, is_neox_style=True), NOT in place.

    positions      int32  [T]            token positions, values in [0, MAX_POS)
    q              [T, Hq, D]            query heads
    k              [T, Hk, D]            key heads (Hq is a multiple of Hk: grouped-query attention)
    cos_sin_cache  [MAX_POS, D]          columns [0, D/2) = cos(pos * theta_j), [D/2, D) = sin(pos * theta_j)

with theta_j = 10000 ** (-2 j / D), j = 0 .. D/2-1 (the table is computed in float64 and then rounded to the compute
dtype; it is identical for every distribution). With half = D/2 and, for x in {q, k}, x1 = x[..., :half],
x2 = x[..., half:], cos / sin broadcast over heads:

    out[..., :half] = x1 * cos - x2 * sin
    out[..., half:] = x2 * cos + x1 * sin

Outputs: q_out [T, Hq, D], k_out [T, Hk, D] (fresh tensors; q and k are inputs and stay untouched).

`positions` are NOT sorted or contiguous: the generator draws them (nearly) without replacement from [0, MAX_POS),
forces both table ends (0 and MAX_POS-1) to appear, and injects a couple of repeated positions. At most two
positions repeat, so the cos/sin rows read from HBM number at least T - 2: that is what the SOL formula relies on.
"""
from __future__ import annotations

import numpy as np

from ..distributions import make_values
from ..shapes.model_dims import MODELS
from ..shapes.sampler import quantile_values
from . import OperatorDef, TensorDef

MAX_POS = 8192
ROPE_BASE = 10000.0

HQ_CHOICES = (8, 16, 32, 40)
HK_CHOICES = (1, 2, 4, 8)
D_CHOICES = (64, 128)

# Timing shapes need SOL >= protocol scoring.min_timing_sol_s on BOTH devices; the binding one is v5e (819 GB/s, so
# >= 4.1 MB of traffic). One token moves ~19-26 KB for the head layouts below, so T >= 384 is safely above it;
# the trace's p50/p75 step sizes (tens to ~130 tokens) would be launch-bound.
T_TIMING_MIN = 384


def _shape_ok(shape: dict) -> bool:
    hq, hk = shape["Hq"], shape["Hk"]
    return hk <= hq and hq % hk == 0


def cos_sin_cache(d: int) -> np.ndarray:
    """float64 [MAX_POS, d]: [cos | sin] of pos * theta_j."""
    half = d // 2
    theta = ROPE_BASE ** (-2.0 * np.arange(half, dtype=np.float64) / d)
    ang = np.arange(MAX_POS, dtype=np.float64)[:, None] * theta[None, :]
    return np.concatenate([np.cos(ang), np.sin(ang)], axis=1)


def make_positions(t: int, seed: int) -> np.ndarray:
    """int32 [T] in [0, MAX_POS): distinct but for <= 2 injected repeats; both table boundaries present (T >= 2)."""
    rng = np.random.default_rng([seed, 0x706F73])
    pos = rng.permutation(MAX_POS)[:t].astype(np.int32)
    if t >= 4:
        pos[2] = pos[1]                      # repeated position (two tokens of the same absolute position)
    if t >= 6:
        pos[4] = pos[3]
    lo, hi = 0, MAX_POS - 1
    if t == 1:
        pos[0] = (lo, hi, pos[0])[seed % 3]  # decode of a fresh sequence / of a sequence at the table end / random
    else:
        if lo not in pos:                    # slot 0 / t-1 are never repeat slots, so this keeps >= t-2 distinct
            pos[0] = lo
        if hi not in pos:
            pos[t - 1] = hi
    return pos


def _make_inputs(shape: dict, dtype: str, seed: int, dist: str) -> dict:
    t, hq, hk, d = shape["T"], shape["Hq"], shape["Hk"], shape["D"]
    # `dtype` (not "fp32") so fp16 draws are clipped to the fp16 range instead of overflowing to inf on rounding.
    q = make_values(dist, (t, hq, d), seed, dtype)
    k = make_values(dist, (t, hk, d), seed + 7919, dtype)
    return {"positions": make_positions(t, seed), "q": q, "k": k, "cos_sin_cache": cos_sin_cache(d)}


def _rotate(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """x [T, H, D] float64, cos/sin [T, D/2]; one head at a time (bounded temporaries for T=8192, H=40)."""
    _, h, d = x.shape
    half = d // 2
    out = np.empty_like(x)
    for head in range(h):
        x1, x2 = x[:, head, :half], x[:, head, half:]
        out[:, head, :half] = x1 * cos - x2 * sin
        out[:, head, half:] = x2 * cos + x1 * sin
    return out


def _reference(inp: dict, shape: dict, dtype: str) -> dict:
    half = shape["D"] // 2
    rows = inp["cos_sin_cache"][inp["positions"].astype(np.int64)]       # [T, D]
    cos, sin = rows[:, :half], rows[:, half:]
    return {"q_out": _rotate(inp["q"], cos, sin), "k_out": _rotate(inp["k"], cos, sin)}


def _timing_shapes(trace, rng: np.random.Generator, n: int) -> list[dict]:
    """T from the per-step token distribution (clipped to the launch-bound floor); head layouts of real models."""
    cfgs = [(m.num_heads, m.num_kv_heads, m.head_dim) for m in MODELS.values()
            if m.num_heads in HQ_CHOICES and m.num_kv_heads in HK_CHOICES and m.head_dim in D_CHOICES]
    cfgs = [c for c in cfgs if _shape_ok({"Hq": c[0], "Hk": c[1]})]
    ts = quantile_values(trace.step_tokens, (50, 75, 90, 99), T_TIMING_MIN, 8192)
    return [{"T": ts[i % len(ts)], "Hq": cfgs[i % len(cfgs)][0], "Hk": cfgs[i % len(cfgs)][1],
             "D": cfgs[i % len(cfgs)][2]} for i in range(n)]


OP = OperatorDef(
    name="rotary",
    inputs=(TensorDef("positions", "int32"), TensorDef("q"), TensorDef("k"), TensorDef("cos_sin_cache")),
    outputs=(TensorDef("q_out"), TensorDef("k_out")),
    make_inputs=_make_inputs,
    reference=_reference,
    visible_shapes=({"T": 5, "Hq": 8, "Hk": 2, "D": 64}, {"T": 33, "Hq": 16, "Hk": 4, "D": 128},
                    {"T": 18, "Hq": 40, "Hk": 8, "D": 128}),
    timing_shapes=_timing_shapes,
    shape_ok=_shape_ok,
    description="NeoX-style rotary embedding of q and k from a cos/sin cache gathered by position (not in place)",
)
