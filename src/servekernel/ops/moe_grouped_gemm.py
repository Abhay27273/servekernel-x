"""moe-grouped-gemm: the expert-MLP half of a Mixture-of-Experts layer, after routing (Qwen3-30B-A3B / Mixtral style).

Tokens `x` [T, H] have been routed to `K` distinct experts each (`topk_ids` [T, K], int32, `topk_weights` [T, K], fp32).
Expert `e` owns a fused gate+up projection `w13[e]` [H, 2I] (columns [:I] = gate, [I:] = up) and a down projection
`w2[e]` [I, H]. For every (token t, slot k) with e = topk_ids[t, k]:

    g, u = x[t] @ w13[e][:, :I],  x[t] @ w13[e][:, I:]            fp32 accumulation
    a    = round_to_compute_dtype( silu(g) * u )                  silu in fp32; THE ONLY intermediate rounding
    y    = a @ w2[e]                                              fp32 accumulation, NOT rounded
    out[t] += topk_weights[t, k] * y                              fp32; one final rounding to the compute dtype

Experts that receive no token contribute nothing. Routing weights are arbitrary fp32 coefficients (not required to sum
to one).

Routing distributions (this operator's reason to exist; all deterministic functions of the seed):

  normal          every token draws K distinct experts uniformly at random              (near-uniform load)
  heavy_tail      Zipf(1.5)-skewed expert popularity over a random half of the experts; the other half is DEAD
                  (never chosen), so a few experts get most tokens, many get none
  adversarial     all tokens route to the same K experts S (every other expert is empty), except up to two
                  "straggler" tokens that swap one member of S for a fresh expert, so those fresh experts receive
                  EXACTLY ONE token (single-row tail blocks); with T == 1 every chosen expert has exactly one token
  precision_trap  perfectly balanced round-robin routing (loads differ by at most one); x is the precision-trap
                  distribution (+B, -B, tiny residual with ~1e6:1 range inside every row) rescaled so every row has
                  an RMS inside a narrow, dtype-dependent band (TRAP_RMS: fp16 [2, 3], bf16 [1.5, 2.5]).
                  The band is calibrated against simulated kernels (10-40 seeds each): exact fp32-accumulating
                  kernels pass every case, while a GEMM accumulated per K tile in fp16/bf16 fails every case and a
                  sequential half-precision accumulator fails 10-60% of the elements. It cannot be wider: the
                  tolerance is absolute-plus-relative, and a larger activation scale makes the one-ulp flips of the
                  rounded intermediate (fp32 silu / summation order vs the float64 reference, inevitable in ANY
                  fp32 kernel) exceed the tolerance on near-zero outputs: exact kernels start failing at RMS ~8-10.

Value distributions apply to x. w13 ~ N(0, 1/H), w2 ~ N(0, 1/I) (so activations keep the scale of x) and are fixed by
the seed alone.
"""
from __future__ import annotations

import math

import numpy as np

from ..distributions import make_values, names
from ..dtypes import round_to
from ..shapes.model_dims import MODELS
from ..shapes.sampler import quantile_values
from . import OperatorDef, TensorDef

# Joint bound on expert-weight size: E*H*I elements per projection-third. The bound equals Qwen3-30B-A3B's
# (128 experts, H=2048, I=768): at most 3 * 201M fp16 elements = 1.2 GB of weights, which fits a 16 GB T4 with room and
# keeps the host-side float64 reference (hidden correctness shapes) from needing tens of GB of RAM.
MAX_EXPERT_ELEMS = 128 * 2048 * 768

ZIPF_EXPONENT = 1.5
ADVERSARIAL_STRAGGLERS = 2          # tokens that leave the hot set so that some experts receive exactly one token
TRAP_RMS = {"fp16": (2.0, 3.0), "bf16": (1.5, 2.5), "fp32": (2.0, 3.0)}   # per-row RMS band of x, per compute dtype
ACT_RMS_CAP = 8.0                   # rows of the other distributions are scaled down to at most this RMS (rare)
_LOGIT_SCALE = {"normal": 1.0, "heavy_tail": 1.0, "adversarial": 6.0, "precision_trap": 3.0}


def _rng(seed: int, dist: str, stream: int) -> np.random.Generator:
    return np.random.default_rng([seed, names().index(dist), stream, 0x30E])


def _topk_of_keys(keys: np.ndarray, k: int) -> np.ndarray:
    """Per row, the column indices of the k largest keys (distinct by construction)."""
    return np.argsort(-keys, axis=1, kind="stable")[:, :k]


def _route_normal(rng, t: int, e: int, k: int) -> np.ndarray:
    return _topk_of_keys(rng.random((t, e)), k)


def _route_heavy_tail(rng, t: int, e: int, k: int) -> np.ndarray:
    alive = max(k, e // 2)
    order = rng.permutation(e)                                      # order[r] = expert with popularity rank r
    pop = np.zeros(e)
    pop[order[:alive]] = (np.arange(alive) + 1.0) ** -ZIPF_EXPONENT
    u = np.clip(rng.random((t, e)), 1e-12, 1.0 - 1e-12)
    with np.errstate(divide="ignore"):
        keys = np.log(pop)[None, :] - np.log(-np.log(u))            # Gumbel-top-k == sampling without replacement
    return _topk_of_keys(keys, k)


def _route_adversarial(rng, t: int, e: int, k: int) -> np.ndarray:
    hot = rng.choice(e, size=k, replace=False)
    ids = rng.permuted(np.tile(hot, (t, 1)), axis=1)
    n_str = min(ADVERSARIAL_STRAGGLERS, e - k, t - 1)
    if n_str > 0:
        cold = np.setdiff1d(np.arange(e), hot)
        fresh = rng.choice(cold, size=n_str, replace=False)
        rows = rng.choice(t, size=n_str, replace=False)
        for row, f in zip(rows, fresh, strict=True):
            ids[row, rng.integers(k)] = f                           # `f` now has exactly one token
    return ids


def _route_balanced(rng, t: int, e: int, k: int) -> np.ndarray:
    perm = rng.permutation(e)
    start = int(rng.integers(e))
    pos = (start + np.arange(t)[:, None] * k + np.arange(k)[None, :]) % e   # k consecutive residues: distinct
    return perm[pos]


_ROUTERS = {"normal": _route_normal, "heavy_tail": _route_heavy_tail, "adversarial": _route_adversarial,
            "precision_trap": _route_balanced}


def _routing_weights(rng, dist: str, t: int, k: int) -> np.ndarray:
    z = rng.standard_normal((t, k)) * _LOGIT_SCALE[dist]
    z -= z.max(axis=1, keepdims=True)
    w = np.exp(z)
    return (w / w.sum(axis=1, keepdims=True)).astype(np.float32)


def _activations(dist: str, dtype: str, t: int, h: int, seed: int, rng) -> np.ndarray:
    x = make_values(dist, (t, h), seed, "fp32").astype(np.float64)
    rms = np.sqrt(np.mean(x * x, axis=1, keepdims=True))
    if dist == "precision_trap":
        # Keep the in-row +B/-B/residual structure (~1e6:1) but pin the row scale so |out| stays below the fp16 range.
        lo, hi = TRAP_RMS[dtype]
        target = np.exp(rng.uniform(math.log(lo), math.log(hi), size=(t, 1)))
        x = x * (target / np.maximum(rms, 1e-300))
    else:
        x = x * np.minimum(1.0, ACT_RMS_CAP / np.maximum(rms, 1e-300))
    return x.astype(np.float32)


def _make_inputs(shape: dict, dtype: str, seed: int, dist: str) -> dict:
    t, h, i, e, k = (shape[n] for n in ("T", "H", "I", "E", "K"))
    x = _activations(dist, dtype, t, h, seed, _rng(seed, dist, 1))
    ids = _ROUTERS[dist](_rng(seed, dist, 2), t, e, k).astype(np.int32)
    topk_weights = _routing_weights(_rng(seed, dist, 3), dist, t, k)
    rw = np.random.default_rng([seed, 0xE9E7, 13])                    # expert weights: seed only
    w13 = rw.standard_normal((e, h, 2 * i), dtype=np.float32)
    w13 *= np.float32(1.0 / math.sqrt(h))
    w2 = rw.standard_normal((e, i, h), dtype=np.float32)
    w2 *= np.float32(1.0 / math.sqrt(i))
    return {"x": x, "topk_ids": ids, "topk_weights": topk_weights, "w13": w13, "w2": w2}


def _reference(inp: dict, shape: dict, dtype: str) -> dict:
    x, ids, tw, w13, w2 = inp["x"], inp["topk_ids"], inp["topk_weights"], inp["w13"], inp["w2"]
    t, h = x.shape
    e_total, _, i2 = w13.shape
    i = i2 // 2
    out = np.zeros((t, h), dtype=np.float64)
    for e in range(e_total):
        tok, slot = np.nonzero(ids == e)                              # tokens routed to expert e (empty => skip)
        if tok.size == 0:
            continue
        xe = x[tok]
        g = xe @ w13[e][:, :i]
        u = xe @ w13[e][:, i:]
        with np.errstate(over="ignore"):
            act = g / (1.0 + np.exp(-g)) * u                          # silu(g) * u in float64
        act = round_to(act, dtype).astype(np.float64)                 # the one intermediate rounding
        y = act @ w2[e]
        np.add.at(out, tok, tw[tok, slot].astype(np.float64)[:, None] * y)
    return {"out": out}


def _shape_ok(shape: dict) -> bool:
    return shape["K"] <= shape["E"] and shape["E"] * shape["H"] * shape["I"] <= MAX_EXPERT_ELEMS


def _timing_shapes(trace, rng: np.random.Generator, n: int) -> list[dict]:
    """T from the per-step token distribution (p50/p75/p90/p99); H, I, E, K are Qwen3-30B-A3B's real MoE dims."""
    m = MODELS["qwen3-30b-a3b"]
    ts = quantile_values(trace.step_tokens, (50, 75, 90, 99), 1, 4096)
    return [{"T": ts[j % len(ts)], "H": m.hidden_size, "I": m.moe_intermediate_size, "E": m.num_experts,
             "K": m.experts_per_token} for j in range(n)]


OP = OperatorDef(
    name="moe-grouped-gemm",
    inputs=(TensorDef("x"), TensorDef("topk_ids", "int32"), TensorDef("topk_weights", "fp32"), TensorDef("w13"),
            TensorDef("w2")),
    outputs=(TensorDef("out"),),
    make_inputs=_make_inputs,
    reference=_reference,
    visible_shapes=({"T": 6, "H": 1024, "I": 512, "E": 8, "K": 2}, {"T": 21, "H": 1024, "I": 768, "E": 16, "K": 4}),
    timing_shapes=_timing_shapes,
    shape_ok=_shape_ok,
    description="MoE expert MLP after routing: sum_k w_k * (silu(x@Wgate) * (x@Wup) -> rounded) @ Wdown, fp32 accumulation",
)
