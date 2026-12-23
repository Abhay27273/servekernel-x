"""ragged-prefill-attn: causal GQA self-attention over a RAGGED prefill batch (vLLM / FlashInfer "varlen" layout).

B sequences of different lengths are packed back-to-back along ONE token axis (no padding):

    q: [N, Hq, D]    k, v: [N, Hkv, D]    cu_seqlens: int32 [B+1]    out: [N, Hq, D]      Hq = Hkv * G

`cu_seqlens[0] = 0`, `cu_seqlens[B] = N`, every sequence has length >= 1, sequence s owns tokens
`cu_seqlens[s] <= i < cu_seqlens[s+1]`. For token i of sequence s and query head h (kv head h // G):

    out[i, h] = sum_{j in [cu[s], i]} softmax_j( q[i, h] . k[j, h // G] * D**-0.5 ) * v[j, h // G]

Softmax is evaluated in fp32 (max-subtracted) and tokens never attend across sequences. In the reference everything is
float64.

Shape parameters (all are parameters, so the SOL formulas in the specs are exact / provably valid lower bounds):
N total tokens (1..8192), B number of sequences (1..32, B <= N), Hkv (1,2,4,8), G (1,4,8), D (64,128).
The individual sequence lengths are NOT shape parameters: `make_inputs` derives them deterministically from the seed
and the distribution (uniform random composition for `normal` / `precision_trap`; one long sequence plus many
length-1 sequences for `adversarial`; a Pareto-weighted split for `heavy_tail`). The SOL flops bound only depends on
(N, B) because `sum(L_s^2) >= N^2 / B` for ANY partition of N into B parts (convexity).

Value distributions (`servekernel.distributions.make_values`) are applied to q, k and v:
* `normal`, `heavy_tail` (v tail-truncated at +-8, see `_V_CLIP`), `adversarial`: used as drawn.
* `precision_trap`: the raw trap rows (+a, -a, eps, ...) are normalised and re-scaled so attention scores span
  roughly +-(2..300): a softmax WITHOUT max subtraction overflows (exp(>88) = inf; all-negative rows underflow to
  0/0 = NaN, and every length-1 sequence is such a row), and scores rounded to fp16/bf16 (or accumulated in half
  precision) are off by O(0.1..1), i.e. 10..100 % in the softmax weights.
"""
from __future__ import annotations

import numpy as np

from ..distributions import make_values
from ..shapes.model_dims import MODELS
from ..shapes.sampler import clip_int, quantile_values
from . import OperatorDef, TensorDef

HKV_CHOICES = (1, 2, 4, 8)
G_CHOICES = (1, 4, 8)
D_CHOICES = (64, 128)
MAX_TOKENS = 8192
MAX_SEQS = 32

_V_CLIP = 8.0          # |v| bound for heavy_tail: keeps P.V rounding (fp16 2^-11, bf16 2^-9 per weight) inside tolerance
_TRAP_QK_GAIN = (0.0, 0.8)     # log10 range of the per-row gain on trap q and k rows: |score| up to ~ 2..300
_TRAP_V_GAIN = (-0.6, 0.6)     # log10 range of the per-row gain on trap v rows
_REF_CHUNK = 512               # query rows per reference block (bounds the float64 score matrix at 512 x L)


# --------------------------------------------------------------------------------------------- ragged lengths
def sequence_lengths(n: int, b: int, distribution: str, seed: int) -> np.ndarray:
    """Deterministic partition of `n` tokens into `b` lengths, every length >= 1. int64 [b], sums to n."""
    if not 1 <= b <= n:
        raise ValueError(f"cannot split {n} tokens into {b} non-empty sequences")
    rng = np.random.default_rng([seed, 0xA77E, 0x1E57])
    if b == 1:
        return np.array([n], dtype=np.int64)
    if distribution == "adversarial":                        # one huge sequence + (b-1) sequences of length 1
        lens = np.ones(b, dtype=np.int64)
        lens[int(rng.integers(b))] = n - (b - 1)
        return lens
    if distribution == "heavy_tail":                         # Pareto(1.2) weights, floor + remainder to the largest
        w = rng.pareto(1.2, size=b) + 1.0
        extra = n - b
        alloc = np.floor(extra * w / w.sum()).astype(np.int64)
        lens = 1 + alloc
        lens[int(np.argmax(w))] += extra - int(alloc.sum())
        return lens
    cuts = np.sort(rng.choice(np.arange(1, n), size=b - 1, replace=False))      # uniform random composition of n
    return np.diff(np.concatenate(([0], cuts, [n]))).astype(np.int64)


def _cu_seqlens(lens: np.ndarray) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(lens))).astype(np.int32)


# --------------------------------------------------------------------------------------------- inputs
def _unit_rows(x: np.ndarray) -> np.ndarray:
    """Divide every (token, head) row by its largest magnitude (rows of zeros stay zero)."""
    m = np.abs(x).max(axis=-1, keepdims=True)
    return x / np.where(m > 0, m, 1.0)


def _make_inputs(shape: dict, dtype: str, seed: int, dist: str) -> dict:
    n, b, hkv, g, d = shape["N"], shape["B"], shape["Hkv"], shape["G"], shape["D"]
    hq = hkv * g
    q = make_values(dist, (n, hq, d), seed, dtype).astype(np.float64)
    k = make_values(dist, (n, hkv, d), seed + 7919, dtype).astype(np.float64)
    v = make_values(dist, (n, hkv, d), seed + 104729, dtype).astype(np.float64)
    if dist == "heavy_tail":
        v = np.clip(v, -_V_CLIP, _V_CLIP)
    elif dist == "precision_trap":
        rng = np.random.default_rng([seed, 0x7A9, 0x6A1])

        def gain(heads: int, lo_hi: tuple) -> np.ndarray:
            return 10.0 ** rng.uniform(lo_hi[0], lo_hi[1], size=(n, heads, 1))

        def sign(heads: int) -> np.ndarray:
            return rng.choice([-1.0, 1.0], size=(n, heads, 1))

        q = _unit_rows(q) * gain(hq, _TRAP_QK_GAIN) * sign(hq)
        k = _unit_rows(k) * gain(hkv, _TRAP_QK_GAIN) * sign(hkv)
        v = _unit_rows(v) * gain(hkv, _TRAP_V_GAIN)
    return {"q": q, "k": k, "v": v, "cu_seqlens": _cu_seqlens(sequence_lengths(n, b, dist, seed))}


# --------------------------------------------------------------------------------------------- reference
def _reference(inp: dict, shape: dict, dtype: str) -> dict:
    """float64, loops over (sequence, kv head, query head, block of query rows); the score matrix is truncated to the
    causal prefix [0, r1) of the sequence so memory stays bounded for N = 8192."""
    q, k, v, cu = inp["q"], inp["k"], inp["v"], inp["cu_seqlens"]
    n, hq, d = q.shape
    hkv = k.shape[1]
    g = hq // hkv
    scale = d ** -0.5
    out = np.zeros((n, hq, d), dtype=np.float64)
    for s in range(len(cu) - 1):
        a, e = int(cu[s]), int(cu[s + 1])
        length = e - a
        for kvh in range(hkv):
            ks, vs = k[a:e, kvh], v[a:e, kvh]
            for h in range(kvh * g, (kvh + 1) * g):
                qs = q[a:e, h]
                for r0 in range(0, length, _REF_CHUNK):
                    r1 = min(r0 + _REF_CHUNK, length)
                    sc = (qs[r0:r1] @ ks[:r1].T) * scale                                  # [r1-r0, r1]
                    allowed = np.arange(r1)[None, :] <= (r0 + np.arange(r1 - r0))[:, None]   # j <= i inside sequence
                    sc = np.where(allowed, sc, -np.inf)
                    sc -= sc.max(axis=1, keepdims=True)
                    p = np.exp(sc)
                    p /= p.sum(axis=1, keepdims=True)
                    out[a + r0:a + r1, h] = p @ vs[:r1]
    return {"out": out}


# --------------------------------------------------------------------------------------------- shapes
def _shape_ok(shape: dict) -> bool:
    return 1 <= shape["B"] <= shape["N"]


def _nearest(choices: tuple, value: int) -> int:
    return min(choices, key=lambda c: (abs(c - value), c))


def _model_dims() -> list[tuple[int, int, int]]:
    """(Hkv, G, D) of real models, snapped to the shape class (Qwen2.5-7B has G = 7, which is not in the class)."""
    dims = []
    for name in ("llama-3.1-8b", "qwen3-30b-a3b", "qwen2.5-7b"):
        m = MODELS[name]
        dims.append((_nearest(HKV_CHOICES, m.num_kv_heads), _nearest(G_CHOICES, m.num_heads // m.num_kv_heads),
                     _nearest(D_CHOICES, m.head_dim)))
    return list(dict.fromkeys(dims))                       # Qwen3 and Qwen2.5 snap to the same (4, 8, 128)


def _timing_shapes(trace, rng: np.random.Generator, n: int) -> list[dict]:
    """N = tokens of a prefill chunk in an engine step (steps that prefill at all); B = how many prompts of typical
    length fit in that chunk (running prefill sequences). The last archetype is one whole long prompt (B = 1).
    N is floored at 512 so the roofline bound stays above the launch-bound floor on both devices."""
    pf = np.asarray(trace.step_prefill_tokens)
    pf = pf[pf > 0] if (pf > 0).any() else np.asarray(trace.step_tokens)
    plen = np.asarray(trace.prompt_lens)
    n_lo, n_hi = 512, 4096
    n50, n75 = quantile_values(pf, (50, 75), n_lo, n_hi)
    n25, = quantile_values(pf, (25,), n_lo, n_hi)
    long_prompt, = quantile_values(plen, (90,), n_lo, n_hi)
    p25, p50 = quantile_values(plen, (25, 50), 1, MAX_TOKENS)
    archetypes = [(n50, p25), (n75, p50), (long_prompt, None), (n25, p50)]
    dims = _model_dims()
    shapes = []
    for i in range(n):
        tokens, typical = archetypes[i % len(archetypes)]
        b = 1 if typical is None else clip_int(-(-tokens // max(1, min(typical, tokens))), 1, min(MAX_SEQS, tokens))
        hkv, g, d = dims[i % len(dims)]
        shapes.append({"N": tokens, "B": b, "Hkv": hkv, "G": g, "D": d})
    return shapes


OP = OperatorDef(
    name="ragged-prefill-attn",
    inputs=(TensorDef("q"), TensorDef("k"), TensorDef("v"), TensorDef("cu_seqlens", "int32")),
    outputs=(TensorDef("out"),),
    make_inputs=_make_inputs,
    reference=_reference,
    visible_shapes=({"N": 7, "B": 4, "Hkv": 1, "G": 1, "D": 64},
                    {"N": 100, "B": 3, "Hkv": 2, "G": 4, "D": 64},
                    {"N": 300, "B": 6, "Hkv": 2, "G": 4, "D": 128}),
    timing_shapes=_timing_shapes,
    shape_ok=_shape_ok,
    description="causal GQA prefill attention over a ragged (cu_seqlens) packed batch, fp32 softmax, scale D**-0.5",
)
