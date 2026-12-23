"""sampling: temperature + top-k + top-p (nucleus) sampling, the last step of every decode step.

Inputs  logits [B, V] (compute dtype), temperature [B] fp32 (> 0), top_k [B] int32 (0 or >= V: off),
        top_p [B] fp32 (in (0, 1]; 1.0: off), u [B] fp32 (uniform in [0, 1), the pre-drawn random number).
Output  token [B] int32.

Semantics (per row; exact real arithmetic on the given values, evaluated in float64 by `reference`)::

    z_i = logits_i / temperature - max_j(logits_j / temperature)          # z_i <= 0
    p_i = exp(z_i) / sum_j exp(z_j)                                       # full-vocabulary softmax
    tau_k = (top_k)-th largest p_i        if 0 < top_k < V else 0
    tau_p = max{t : sum_{p_i >= t} p_i >= top_p}                          # = p of the first sorted rank whose
                                          if top_p < 1 else 0             #   cumulative mass reaches top_p
    tau   = max(tau_k, tau_p);  kept set K = {i : p_i >= tau}             # ALL ties at tau are kept
    C_i   = sum_{j in K, j <= i} p_j / sum_{j in K} p_j                   # renormalised CDF in INDEX order
    token = min{ i in K : C_i > u }                                       # half-open [C_{i-1}, C_i): u = 0 is safe

top_p is evaluated on the full-vocabulary probabilities (NOT renormalised after top-k, unlike HF / vLLM). The kept set
is a threshold on p, so it is unique, needs no sort, and a kernel can find tau by bisection on the logit threshold.

Verification contract (why integer equality is safe): `compare_case` compares int outputs exactly, and a kernel that
finds tau by bisection in fp32 is only accurate to about 1e-4. So `make_inputs` CONSTRUCTS the ambiguity away: for every
row it certifies, in float64, that the reference token is unchanged for ANY kept set K' with
{p >= tau_max} <= K' <= {p >= tau_min}, where
  * tau_max / tau_min are the largest / smallest cutoff a kernel can legitimately land on: the top_p mass test may be off
    by EPS_M = 1e-4 (cutoff group of top_p - EPS_M ... top_p + EPS_M) and the bracket of a bisection may extend
    RHO = 1e-3 (relative) below the cutoff; the top_k-th largest p is exact (a count). Everything at or above tau_max is
    kept by every kernel (fp32 scaling is monotone, exact ties stay ties);
  * u is at least SLACK_U = 1e-4 (CDF units, worst case over all such K') away from every CDF boundary, which covers
    probabilities / normaliser / cumulative sums with a systematic relative error up to SLACK_U / 2 = 5e-5 (fp32
    sums: ~1e-6).
Rows that are too flat to leave a safe region (CDF boundaries denser than 1e-4, e.g. V = 152k with a near-uniform row)
are sharpened (logits scaled about the row maximum) until at least SAFE_MIN of the u-axis is safe; `u` is then moved to
the nearest safe point. `OperatorDef.check` is deliberately unused: the default comparison runs first and is exact.

Distributions (all rows get the per-row params below, covering the 5 x 5 (top_k, top_p) grid in blocks of 25 rows):
  normal          logits = 3 * N(0,1)
  heavy_tail      logits = 1.5 * t3 (very peaked rows)
  adversarial     logits snapped to a 0.25 grid (massive exact ties, incl. at the cutoff); per row: plain, one token
                  with ~all the mass, or two tied tokens at the top; plus rows with top_p = 1e-3 and top_k = V - 1
  precision_trap  logits = +-(180..800) row offset (exp() without max-subtraction overflows / underflows) + a few spike
                  tokens + a dense bulk, so sum(exp) is far above 2048 (fp16 / bf16 accumulation loses the bulk)
The raw `make_values("precision_trap")` tensor (a third of every row tied at the maximum) is a degenerate softmax input
(uniform over V/3 tokens: CDF boundaries denser than any achievable accuracy), so the trap is expressed as above.
"""
from __future__ import annotations

import numpy as np

from ..distributions import make_values, names
from ..dtypes import round_to
from ..shapes.model_dims import MODELS
from ..shapes.sampler import quantile_values
from . import OperatorDef, TensorDef

RHO = 1e-3          # relative slack on probabilities / cutoff location
EPS_M = 1e-4        # absolute slack on the cumulative mass compared with top_p
SLACK_U = 1e-4      # clearance (CDF units) between u and every CDF boundary that could move
W_MIN = 1e-3        # a safe u-interval narrower than this is never chosen when relocating u
SAFE_MIN = 0.3      # minimum total length of safe u-intervals (rows below it are sharpened)
SMIN = -100.0       # kernels may ignore tokens with z < SMIN (their probability is < 4e-44)
TOP_K_OPTS = (0, 1, 5, 50, None)                 # None: >= V (off)
TOP_P_OPTS = (0.1, 0.5, 0.9, 0.95, 1.0)
_SIGMA = {"normal": 3.0, "heavy_tail": 1.5}
_SHARPEN = 1.7             # > 1.5 so the step is never swallowed by round-to-nearest-even on the dtype grid
_MAX_SHARPEN = 16
_LOGIT_LIMIT = 6.0e4  # keeps fp16 inputs finite


# ------------------------------------------------------------------------------------------------ reference
def _sample_row(x: np.ndarray, temp: float, top_k: int, top_p: float, u: float) -> int:
    """Naive float64 implementation of the module-docstring semantics (sorts the row)."""
    v = x.size
    z = x / temp
    z = z - z.max()
    w = np.exp(z)
    prob = w / w.sum()
    q = np.sort(prob)[::-1]                                  # sorted descending
    cum = np.cumsum(q)
    tau_k = q[top_k - 1] if 0 < top_k < v else 0.0
    if top_p < 1.0:
        tau_p = q[min(int(np.searchsorted(cum, top_p, side="left")), v - 1)]
    else:
        tau_p = 0.0
    kept = prob >= max(tau_k, tau_p)
    c = np.cumsum(np.where(kept, prob, 0.0))
    c = c / c[-1]
    return min(int(np.searchsorted(c, u, side="right")), v - 1)      # first index with C_i > u


def _reference(inp: dict, shape: dict, dtype: str) -> dict:
    logits, temp, top_k, top_p, u = (inp[n] for n in ("logits", "temperature", "top_k", "top_p", "u"))
    tok = np.empty(logits.shape[0], dtype=np.int32)
    for b in range(logits.shape[0]):
        tok[b] = _sample_row(logits[b].astype(np.float64), float(temp[b]), int(top_k[b]), float(top_p[b]),
                             float(u[b]))
    return {"token": tok}


# ------------------------------------------------------------------------------------- stability certificate
_HEAD = 4096        # ranks that are sorted exactly; flatter rows fall back to a full sort


def _sorted_head(prob: np.ndarray, top_k: int, top_p: float) -> np.ndarray:
    """Descending probabilities covering every rank the cutoffs can touch (the top _HEAD, else the whole row)."""
    v = prob.size
    if v > 2 * _HEAD and top_k < _HEAD and (top_p >= 1.0 or top_p + EPS_M < 1.0 - 1e-9):
        head = np.sort(np.partition(prob, v - _HEAD)[v - _HEAD:])[::-1]
        if top_p >= 1.0 or float(head.sum()) > top_p + EPS_M + 1e-9:
            return head
    return np.sort(prob)[::-1]


class _Row:
    """float64 stability analysis of one row. K_min = tokens every acceptable kernel keeps, D = tokens it may or may
    not keep (K_max = K_min + D). Token i in K_min is the answer for EVERY kept set between K_min and K_max, with
    SLACK_U clearance, iff u lies in [lo_i, hi_i]. Derivation: with F'(i) = mass of the kept set at index <= i and
    M' its total mass, token i is the answer iff F'(i-1) <= u M' < F'(i); the worst case adds every D token before i
    (lower bound) or every D token after i (upper bound)."""

    def __init__(self, x: np.ndarray, temp: float, top_k: int, top_p: float):
        v = x.size
        z = x / temp
        z = z - z.max()
        prob = np.exp(z)
        prob = prob / prob.sum()
        q = _sorted_head(prob, top_k, top_p)
        cum = np.cumsum(q)
        last = q.size - 1

        def cut_p(c: float) -> float:
            return float(q[min(int(np.searchsorted(cum, c, side="left")), last)])

        # A kernel's cutoff sits on a group of tied probabilities (its mass test may be off by EPS_M, hence the range
        # [cut_p(top_p + EPS_M), cut_p(top_p - EPS_M)]) and its bracket may extend RHO below it. Everything at or
        # above the largest candidate group is kept by every kernel (fp32 scaling is monotone: near-ties above the
        # cutoff cannot flip).
        t_hi = t_lo = 0.0                                       # (largest, smallest) cutoff candidate, 0 = off
        if top_p < 1.0:
            t_hi = cut_p(max(top_p - EPS_M, 1e-12))
            t_lo = cut_p(min(top_p + EPS_M, 1.0)) * (1.0 - RHO)
        if 0 < top_k < v:
            kq = float(q[top_k - 1])
            t_hi = max(t_hi, kq)
            t_lo = max(t_lo, kq * (1.0 - RHO))
        self.prob = prob
        self.kmin = prob >= t_hi
        dband = (prob >= t_lo) & ~self.kmin
        self.a = np.cumsum(np.where(self.kmin, prob, 0.0))
        self.m0 = float(self.a[-1])
        self.dc = np.cumsum(np.where(dband, prob, 0.0)) if dband.any() else None
        self.d_total = float(self.dc[-1]) if self.dc is not None else 0.0

    def interval(self, i):
        """[lo, hi] for token(s) i (index or index array in K_min); empty when hi < lo."""
        d_before = self.dc[i] if self.dc is not None else 0.0
        lo = (self.a[i] - self.prob[i] + d_before + SLACK_U * self.m0) / (self.m0 + d_before)
        hi = (self.a[i] - SLACK_U * self.m0) / (self.m0 + (self.d_total - d_before))
        return lo, hi

    def wide(self):
        """Tokens whose safe interval is at least W_MIN long, with the intervals: (index, lo, hi)."""
        cand = np.flatnonzero(self.kmin & (self.prob >= W_MIN * self.m0))
        lo, hi = self.interval(cand)
        keep = hi - lo >= W_MIN
        return cand[keep], lo[keep], hi[keep]

    def answer(self, u: float) -> int:
        """Token selected by u when exactly K_min is kept."""
        return int(np.searchsorted(self.a, u * self.m0, side="right"))


def stability_certificate(inputs: dict, row: int) -> tuple[bool, int]:
    """(certified, token) for one row of `inputs`: is u inside the safe interval of the token it selects."""
    r = _Row(inputs["logits"][row].astype(np.float64), float(inputs["temperature"][row]), int(inputs["top_k"][row]),
             float(inputs["top_p"][row]))
    u = float(inputs["u"][row])
    i = r.answer(u)
    lo, hi = r.interval(i)
    return bool(lo <= u <= hi), i


# ----------------------------------------------------------------------------------------------- make_inputs
def _row_params(rng: np.random.Generator, b: int, v: int, dist: str):
    """temperature in [0.5, 2]; (top_k, top_p) cycle through all 25 combinations in shuffled blocks of 25 rows."""
    order: list[int] = []
    while len(order) < b:
        order.extend(rng.permutation(25).tolist())
    top_k = np.empty(b, dtype=np.int64)
    top_p = np.empty(b, dtype=np.float64)
    for r in range(b):
        ki, pi = divmod(order[r], 5)
        k = TOP_K_OPTS[ki]
        top_k[r] = k if k is not None else int(rng.choice([v, v + int(rng.integers(1, 1000)), 2**31 - 1]))
        top_p[r] = TOP_P_OPTS[pi]
    if dist == "adversarial":
        top_p[rng.random(b) < 0.15] = 1e-3                        # tiny nucleus: the top tie group only
        top_k[rng.random(b) < 0.10] = v - 1                       # top-k just below "off"
    temp = rng.uniform(0.5, 2.0, size=b)
    return temp.astype(np.float32), top_k.astype(np.int32), top_p.astype(np.float32)


def _logits(dist: str, b: int, v: int, seed: int, dtype: str, rng: np.random.Generator,
            temp: np.ndarray) -> np.ndarray:
    """float32 [B, V] logits already rounded to the compute dtype."""
    if dist in _SIGMA:
        x = _SIGMA[dist] * make_values(dist, (b, v), seed, "fp32").astype(np.float64)
    elif dist == "adversarial":
        g = make_values("adversarial", (b, v), seed, "fp32").astype(np.float64)
        x = np.round(g * 4.0) / 4.0                               # grid: exact ties, groups >= 0.25 apart
        kind = rng.integers(0, 5, size=b)                         # 0,1: plain; 2: one dominant token; 3,4: top tie
        for r in range(b):
            top = x[r].max()
            if kind[r] == 2:
                x[r, int(rng.integers(v))] = top + 40.0
            elif kind[r] >= 3:
                x[r, rng.choice(v, size=2, replace=False)] = top + 12.0
    else:  # precision_trap
        g = make_values("normal", (b, v), seed + 7, "fp32").astype(np.float64)
        off = rng.uniform(180.0, 800.0, size=b) * rng.choice([-1.0, 1.0], size=b)
        ulp = 2.0 ** (np.floor(np.log2(np.abs(off))) - (7 if dtype == "bf16" else 10))   # grid spacing at the offset
        x = np.empty((b, v))
        for r in range(b):
            n_spike = int(rng.integers(3, 12))
            # bulk depth ~ T * ln(V / n_spike): after the 1/T scaling the bulk carries about as much mass as the
            # spikes, so the row stays sampleable but a kernel that drops the bulk (fp16 sum) is far off; at least
            # two grid steps so bulk and spikes never collapse onto one representable value
            depth = max(temp[r] * (np.log(v / n_spike) + rng.uniform(-0.3, 1.0)), 2.0 * ulp[r])
            x[r] = off[r] - depth - 0.5 * temp[r] * np.abs(g[r])
            pos = rng.choice(v, size=n_spike, replace=False)
            x[r, pos] = off[r] - rng.choice([0.0, 0.0, 0.5, 1.0], size=n_spike)
    return round_to(np.clip(x, -_LOGIT_LIMIT, _LOGIT_LIMIT), dtype)


def _stabilise_row(x: np.ndarray, temp: float, top_k: int, top_p: float, rng: np.random.Generator, dtype: str):
    """Sharpen the row until enough of the u-axis is safe, then draw u (moved to the nearest safe point if needed)."""
    xr = x.astype(np.float64)
    for _ in range(_MAX_SHARPEN):
        row = _Row(xr, temp, top_k, top_p)
        idx, lo, hi = row.wide()
        if idx.size and float((hi - lo).sum()) >= SAFE_MIN:
            break
        top = xr.max()
        xr = round_to(np.clip(top + _SHARPEN * (xr - top), -_LOGIT_LIMIT, _LOGIT_LIMIT), dtype).astype(np.float64)
    else:
        raise RuntimeError("sampling.make_inputs: could not make a row stable (flat tie group?)")
    u0 = float(np.float32(rng.random()))                      # judge the value the kernel will actually see
    lo0, hi0 = row.interval(row.answer(u0))
    if not lo0 <= u0 <= hi0:
        j = int(np.argmin(np.maximum(np.maximum(lo - u0, u0 - hi), 0.0)))
        u0 = float(lo[j] + (hi[j] - lo[j]) * rng.uniform(0.25, 0.75))     # >= W_MIN / 4 inside the interval
    return xr.astype(np.float32), np.float32(u0)


def _make_inputs(shape: dict, dtype: str, seed: int, dist: str) -> dict:
    b, v = shape["B"], shape["V"]
    rng = np.random.default_rng([seed, names().index(dist), b, v, 0x5A3C])
    temp, top_k, top_p = _row_params(rng, b, v, dist)
    logits = _logits(dist, b, v, seed, dtype, rng, temp)
    u = np.empty(b, dtype=np.float32)
    for r in range(b):
        logits[r], u[r] = _stabilise_row(logits[r], float(temp[r]), int(top_k[r]), float(top_p[r]), rng, dtype)
    return {"logits": logits, "temperature": temp, "top_k": top_k, "top_p": top_p, "u": u}


# ------------------------------------------------------------------------------------------------- shapes
def _timing_shapes(trace, rng: np.random.Generator, n: int) -> list[dict]:
    """B = decode sequences per engine step (p50/p75/p90/p99, floored at 32 so the SOL time stays above the launch-
    bound floor); V cycles through the real vocab sizes of llama-3.1-8b (128256) and qwen3-30b-a3b (151936)."""
    vs = [MODELS[m].vocab_size for m in ("llama-3.1-8b", "qwen3-30b-a3b")]
    bs = quantile_values(trace.step_decode, (50, 75, 90, 99), 32, 256)
    return [{"B": bs[i % len(bs)], "V": vs[i % len(vs)]} for i in range(n)]


OP = OperatorDef(
    name="sampling",
    inputs=(TensorDef("logits"), TensorDef("temperature", "fp32"), TensorDef("top_k", "int32"),
            TensorDef("top_p", "fp32"), TensorDef("u", "fp32")),
    outputs=(TensorDef("token", "int32"),),
    make_inputs=_make_inputs,
    reference=_reference,
    visible_shapes=({"B": 4, "V": 1000}, {"B": 6, "V": 4099}),
    timing_shapes=_timing_shapes,
    description="temperature + top-k + top-p sampling from logits with a pre-drawn uniform u (inverse CDF over the "
                "kept set in index order); the kept set is a threshold on p so no sort is required",
)
