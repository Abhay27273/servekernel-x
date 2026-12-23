"""paged-decode-gqa: single-token decode attention, grouped-query, over a PAGED KV cache (vLLM-style block table).

    q           [B, Hq, D]         one query token per running sequence, Hq = Hkv * G
    k_cache     [P, PS, Hkv, D]    P physical pages of PS tokens each (shared by all sequences)
    v_cache     [P, PS, Hkv, D]
    block_table int32 [B, MP]      block_table[b, i] = physical page holding tokens [i*PS, (i+1)*PS) of sequence b
    seq_lens    int32 [B]          1 <= seq_lens[b] <= MP * PS

    out[b, h] = softmax(q[b, h] . K_b[:, h // G]^T * D**-0.5) @ V_b[:, h // G]       (softmax in fp32)

where K_b is the concatenation of the pages block_table[b, 0 .. ceil(len/PS)) truncated to seq_lens[b] tokens.

Shape params (all of them, so the SOL formula is an exact function of the shape): B sequences, L = TOTAL number of KV
tokens across the batch (sum of seq_lens), Hkv, G, D, PS. The per-sequence lengths are a seeded skewed partition of L
into B parts in [1, S_CAP]; MP is the longest sequence's page count (a derived quantity, read from the table shape).

Adversity built into every `make_inputs` call (all deterministic from the seed):
  * physical pages are a random permutation of the pool (non-contiguous, interleaved across sequences), and the pool
    holds spare pages no sequence references;
  * when B > 1 one sequence has length exactly 1; when B >= 3 another has a length that is an exact multiple of PS
    (so `len // PS + 1` style off-by-ones read an INVALID table entry); the other lengths are skewed and ragged;
  * table entries at/after ceil(len/PS) are INVALID: -1 on even rows, an out-of-range id (>= P) on odd rows;
  * every K/V slot that no sequence reads (the unused tail of a sequence's last page, unreferenced pages) holds large
    finite garbage, so a kernel that forgets to mask a tail or follows an invalid entry is wrong under EVERY value
    distribution, not just the harsh ones;
  * `adversarial` additionally shares prefix pages between sequences (the same physical ids in several rows).

`precision_trap` for attention: raw `make_values("precision_trap")` for q and K would give scores of ~1e9, where even
an fp32 kernel is ill-conditioned (summation order alone moves the softmax). Instead q and K share a large
per-kv-head direction, so each (b, head) has ALL its scores offset by a common value of up to ~+-200 (exp overflows
or underflows fp32 without max-subtraction) while the spread between tokens stays moderate (competing tokens, so
fp16/bf16 score or probability storage is visible). V uses the raw precision_trap values (|V| up to the dtype limit),
which overflows an fp16 `sum(p * V)` accumulator. Every score is still computable to ~1e-4 by an fp32 kernel.
"""
from __future__ import annotations

import numpy as np

from ..distributions import make_values
from ..shapes.model_dims import MODELS
from ..shapes.sampler import clip_int, quantile_values
from . import OperatorDef, TensorDef

S_CAP = 8192                 # longest sequence the generator will produce
L_MAX = 131072               # largest total KV length in the shape class (cache <= ~0.6 GB in fp16 at Hkv=8, D=128)
B_MAX = 64
FP16_LIM = 32752.0           # same clip as servekernel.distributions for fp16
K_GARBAGE_SCALE = 64.0       # |k| of never-read slots: scores ~ +-64 * |q|, dwarfing any live score under `normal`
V_GARBAGE_SCALE = 1024.0
TRAP_ALPHA = 4.0             # precision_trap: norm of the shared key component per element
TRAP_BETA = 5.0              # precision_trap: |q| component along it, uniform in [-TRAP_BETA, TRAP_BETA]


def shape_ok(shape: dict) -> bool:
    """B <= L <= B*S_CAP, tightened so that (for B > 1) a length-1 sequence always fits next to the others."""
    b, n = shape["B"], shape["L"]
    if not (b <= n <= b * S_CAP):
        return False
    return b == 1 or n <= (b - 1) * S_CAP + 1


def _cdiv(a, b):
    return -(-a // b)


def _partition(rng: np.random.Generator, total: int, n: int, cap: int) -> np.ndarray:
    """Skewed random split of `total` into n parts, each in [1, cap]. Needs n <= total <= n*cap."""
    lens = np.ones(n, dtype=np.int64)
    rem = total - n
    w = np.exp(rng.standard_normal(n))                       # lognormal weights: a few long, many short sequences
    while rem > 0:
        free = np.flatnonzero(lens < cap)
        share = w[free] / w[free].sum()
        add = np.minimum(np.floor(share * rem).astype(np.int64), cap - lens[free])
        if int(add.sum()) == 0:                              # rem is smaller than the shares: hand out single tokens
            take = rng.permutation(free)[:rem]
            lens[take] += 1
            rem -= int(take.size)
        else:
            lens[free] += add
            rem -= int(add.sum())
    return lens


def _lengths(shape: dict, seed: int) -> np.ndarray:
    n_seq, total, ps = shape["B"], shape["L"], shape["PS"]
    rng = np.random.default_rng([seed, 0x1E45])
    lens = _partition(rng, total, n_seq, S_CAP)
    if n_seq > 1 and int(lens.min()) > 1:                    # guarantee a length-1 sequence (shape_ok makes it feasible)
        j = int(np.argmin(lens))
        give = int(lens[j]) - 1
        lens[j] = 1
        for i in rng.permutation([k for k in range(n_seq) if k != j]):
            t = min(give, S_CAP - int(lens[i]))
            lens[i] += t
            give -= t
            if give == 0:
                break
        assert give == 0
    if n_seq >= 3:                                           # one other sequence ends exactly on a page boundary
        cand = [int(i) for i in rng.permutation(n_seq) if lens[i] != 1]
        done = False
        for i in cand:
            target = min(max(ps, round(lens[i] / ps) * ps), S_CAP)
            delta = int(lens[i]) - target                    # tokens to hand to / take from another sequence
            if delta == 0:
                done = True
            else:
                for k in cand:
                    if k != i and 2 <= lens[k] + delta <= S_CAP:
                        lens[i], lens[k] = target, lens[k] + delta
                        done = True
                        break
            if done:
                break
    return lens


def _invalid_id(row: int, n_pages_pool: int) -> int:
    return -1 if row % 2 == 0 else n_pages_pool + 1 + (row % 5)


def _block_table(lens: np.ndarray, ps: int, seed: int):
    """(block_table [B, MP] int32, pool size P, rng for the optional sharing pass)."""
    n_seq = len(lens)
    npg = _cdiv(lens, ps)
    total, mp = int(npg.sum()), int(npg.max())
    pool = total + 1 + total // 8                            # spare pages nobody references
    rng = np.random.default_rng([seed, 0xB10C])
    perm = rng.permutation(pool)                             # physical ids: random, non-contiguous
    bt = np.empty((n_seq, mp), dtype=np.int32)
    ptr = 0
    for b in range(n_seq):
        bt[b, :] = _invalid_id(b, pool)
        bt[b, : npg[b]] = perm[ptr: ptr + npg[b]]
        ptr += int(npg[b])
    return bt, pool, rng


def _apply_sharing(bt: np.ndarray, lens: np.ndarray, ps: int, rng: np.random.Generator) -> bool:
    """Make later rows reuse earlier rows' leading (full) pages. Returns True if any page is shared."""
    n_seq = len(lens)
    full = lens // ps
    order = [int(i) for i in rng.permutation(n_seq)]
    shared = False
    for pos in range(1, n_seq):
        r = order[pos]
        d = order[int(rng.integers(0, pos))]
        s_max = int(min(full[r], full[d]))
        if s_max >= 1 and rng.random() < 0.6:
            s = int(rng.integers(1, s_max + 1))
            bt[r, :s] = bt[d, :s]
            shared = True
    if not shared:                                           # force one shared prefix when two rows have a full page
        top = [int(i) for i in np.argsort(-full, kind="stable")[:2]]
        if len(top) == 2 and full[top[1]] >= 1:
            s = max(1, int(full[top[1]]) // 2)
            bt[top[1], :s] = bt[top[0], :s]
            shared = True
    return shared


def _live_mask(bt: np.ndarray, lens: np.ndarray, ps: int, pool: int) -> np.ndarray:
    live = np.zeros((pool, ps), dtype=bool)
    for b in range(len(lens)):
        n = int(lens[b])
        for i in range(_cdiv(n, ps)):
            live[bt[b, i], : min(ps, n - i * ps)] = True
    return live


def _draw(dist: str, shape: tuple, seed: int, dtype: str) -> np.ndarray:
    x = make_values(dist, shape, seed, "fp32")
    if dtype == "fp16":
        np.clip(x, -FP16_LIM, FP16_LIM, out=x)
    return x


def _qkv(shape: dict, dtype: str, seed: int, dist: str, pool: int):
    n_seq, hkv, g, d, ps = shape["B"], shape["Hkv"], shape["G"], shape["D"], shape["PS"]
    q_shape, kv_shape = (n_seq, hkv * g, d), (pool, ps, hkv, d)
    v = _draw(dist, kv_shape, seed + 104729, dtype)
    if dist != "precision_trap":
        return _draw(dist, q_shape, seed, dtype), _draw(dist, kv_shape, seed + 7919, dtype), v
    rng = np.random.default_rng([seed, 0x7A9E])
    u = rng.standard_normal((hkv, d)).astype(np.float32)               # shared per-kv-head direction
    beta = rng.uniform(-TRAP_BETA, TRAP_BETA, size=(n_seq, hkv, g, 1)).astype(np.float32)
    mag = (10.0 ** rng.uniform(-0.5, 0.5, size=(pool, ps, hkv, 1))).astype(np.float32)   # per-token key magnitude
    q = (beta * u[None, :, None, :]).reshape(q_shape) + _draw("normal", q_shape, seed, dtype)
    k = _draw("normal", kv_shape, seed + 7919, dtype)
    k *= mag
    k += TRAP_ALPHA * u[None, None, :, :]
    return q, k, v


def _make_inputs(shape: dict, dtype: str, seed: int, dist: str) -> dict:
    ps = shape["PS"]
    lens = _lengths(shape, seed)
    bt, pool, rng = _block_table(lens, ps, seed)
    if dist == "adversarial":
        _apply_sharing(bt, lens, ps, rng)
    q, k, v = _qkv(shape, dtype, seed, dist, pool)
    dead = ~_live_mask(bt, lens, ps, pool)                   # [P, PS] slots no sequence reads
    n_dead = int(dead.sum())
    if n_dead:
        grng = np.random.default_rng([seed, 0xDEAD])
        kv_dims = (shape["Hkv"], shape["D"])
        k[dead] = K_GARBAGE_SCALE * grng.standard_normal((n_dead, *kv_dims)).astype(np.float32)
        v[dead] = V_GARBAGE_SCALE * grng.standard_normal((n_dead, *kv_dims)).astype(np.float32)
    return {"q": q, "k_cache": k, "v_cache": v, "block_table": bt, "seq_lens": lens.astype(np.int32)}


def _reference(inp: dict, shape: dict, dtype: str) -> dict:
    q, kc, vc = inp["q"], inp["k_cache"], inp["v_cache"]
    bt, lens = inp["block_table"], inp["seq_lens"]
    n_seq, hq, d = q.shape
    ps, hkv = kc.shape[1], kc.shape[2]
    g = hq // hkv
    out = np.zeros((n_seq, hq, d), dtype=np.float64)
    for b in range(n_seq):
        n = int(lens[b])
        pages = bt[b, : _cdiv(n, ps)]                        # never touches the INVALID entries
        kb = kc[pages].reshape(-1, hkv, d)[:n].transpose(1, 0, 2).copy()     # [Hkv, n, D], token order
        vb = vc[pages].reshape(-1, hkv, d)[:n].transpose(1, 0, 2).copy()
        for h in range(hkv):
            s = (q[b, h * g:(h + 1) * g] @ kb[h].T) * d ** -0.5               # [G, n]
            s = s - s.max(axis=-1, keepdims=True)
            p = np.exp(s)
            out[b, h * g:(h + 1) * g] = (p / p.sum(axis=-1, keepdims=True)) @ vb[h]
    return {"out": out}


def _timing_shapes(trace, rng: np.random.Generator, n: int) -> list[dict]:
    """B = running decode sequences per step, L = B * a context length, both from the trace; Hkv / G / D from real
    model dims (GQA group size 7 of qwen2.5-7b is rounded up to the nearest class value, 8); PS cycles 16 / 32."""
    models = [MODELS[m] for m in ("llama-3.1-8b", "qwen2.5-7b", "qwen3-30b-a3b")]
    b_q = quantile_values(trace.step_decode, (25, 50, 75, 90), 1, B_MAX)
    c_q = quantile_values(trace.ctx_lens, (50, 50, 75, 90), 1, S_CAP // 2)
    out = []
    for i in range(n):
        m = models[i % len(models)]
        grp = m.num_heads // m.num_kv_heads
        g = min((1, 4, 8), key=lambda c: (abs(c - grp), -c))
        b = b_q[i % len(b_q)]
        hi = min(L_MAX, S_CAP if b == 1 else (b - 1) * S_CAP + 1)
        out.append({"B": b, "L": clip_int(b * c_q[i % len(c_q)], b, hi), "Hkv": m.num_kv_heads, "G": g,
                    "D": m.head_dim, "PS": (16, 32)[i % 2]})
    return out


OP = OperatorDef(
    name="paged-decode-gqa",
    inputs=(TensorDef("q"), TensorDef("k_cache"), TensorDef("v_cache"),
            TensorDef("block_table", "int32"), TensorDef("seq_lens", "int32")),
    outputs=(TensorDef("out"),),
    make_inputs=_make_inputs,
    reference=_reference,
    visible_shapes=({"B": 3, "L": 300, "Hkv": 2, "G": 4, "D": 128, "PS": 16},
                    {"B": 5, "L": 600, "Hkv": 4, "G": 8, "D": 128, "PS": 32}),
    timing_shapes=_timing_shapes,
    shape_ok=shape_ok,
    description="single-token GQA decode attention over a paged KV cache (block table), fp32 softmax, scale D**-0.5",
)
