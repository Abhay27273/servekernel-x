"""quant-gemm-epilogue: INT8 weight-only linear layer (W8A16, AWQ/GPTQ-style serving) with a fused bias + SiLU epilogue.

    z   = x @ (wq * scales) + bias            (fp32 accumulation, fp32 bias add)
    out = z * sigmoid(z)                      (SiLU in fp32, rounded to the compute dtype once, at the very end)

x: [M, K] compute dtype (M = tokens scheduled in the engine step);  wq: [K, N] int8 (row-major, N contiguous);
scales: [N] fp32, strictly positive, one dequantisation scale per output channel (column of wq);  bias: [N] compute
dtype;  out: [M, N] compute dtype.

The dequantised weight is never a tensor: a kernel reads 1 byte per weight, which is what makes the operator
memory-bound at small M (decode) and tensor-core-bound at large M (prefill).

Input design (all of it deterministic in (shape, seed, distribution)):
  * `wq` follows the int8 path of `make_values` (clip(rint(32 * v), -127, 127)), so |wq| <= 127 (symmetric
    quantisation, -128 never occurs).  `scales = 4 / (127 sqrt(K)) * u`, u in [0.5, 2] log-uniform: a per-channel
    max-abs quantiser of a N(0, 1/K) weight, so the dequantised weights are O(1/sqrt(K)) and z = O(1) for unit
    activations (silu is exercised across its non-linear region, and |z| stays far inside the fp16 range).
  * `adversarial` multiplies wq by a random +-1 mask: the raw adversarial int8 draw is strongly negative on average
    (a column mean far from zero), which would saturate z into the linear branch of silu.  Zeros, ties and the
    saturated +-127 extremes survive the mask.
  * `precision_trap`: the generator's row structure (+B, -B, small) is kept for x, but (a) rows are renormalised so
    max|x| = B in [128, 512] (the raw rows reach 3e6, which is not representable in fp16), (b) the "small" columns are
    boosted 1e3x (otherwise they sit 6 decades under B, below fp32 resolution, and carry no signal), and (c) the
    weights of every (+B, -B) pair are tied (wq[3j+1] = wq[3j]), so the big terms cancel exactly in the K-sum.  A
    kernel with an fp16/bf16 accumulator keeps adding and subtracting numbers of size B*|W| ~ 10 with an ulp of
    ~1e-2, and its error is 1-2 orders of magnitude above the tolerance; an fp32 accumulator is ~1e-4 off.
"""
from __future__ import annotations

import math

import numpy as np

from ..distributions import make_values
from ..shapes.model_dims import MODELS
from ..shapes.sampler import quantile_values
from . import OperatorDef, TensorDef

K_CHOICES = (1024, 2048, 4096)
N_CHOICES = (1024, 2048, 4096, 11008)
M_MAX = 4096
TRAP_ROW_MAX = 512.0                      # B of the precision trap lies in [TRAP_ROW_MAX / 4, TRAP_ROW_MAX]
_SEED_W, _SEED_S, _SEED_B = 7919, 104729, 1299709


def _tame_trap(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Renormalise the raw precision-trap rows into the fp16 range; see the module docstring."""
    m, k = x.shape
    big = np.maximum(np.abs(x[:, 0:1]), 1e-30)                       # |B| of every row (column 0 is a +B column)
    target = TRAP_ROW_MAX * rng.uniform(0.25, 1.0, size=(m, 1))
    x = x * (target / big)
    x[:, 2::3] = np.clip(x[:, 2::3] * 1e3, -0.01 * target, 0.01 * target)   # residual terms carry signal again
    unpaired = [j for j in range(0, k, 3) if j + 1 >= k]             # a +B column without its -B partner
    x[:, unpaired] = 0.0
    return x


def _make_inputs(shape: dict, dtype: str, seed: int, dist: str) -> dict:
    m, k, n = shape["M"], shape["K"], shape["N"]
    trap = dist == "precision_trap"
    x = make_values(dist, (m, k), seed, "fp32" if trap else dtype)    # the trap is range-tamed by hand below
    wq = make_values("normal" if trap else dist, (k, n), seed + _SEED_W, "int8")
    if dist == "adversarial":
        sign = np.random.default_rng([seed, 0x51611]).integers(0, 2, size=(k, n), dtype=np.int8) * 2 - 1
        wq = (wq * sign).astype(np.int8)
    if trap:
        x = _tame_trap(x, np.random.default_rng([seed, 0x7A9]))
        wq[1::3] = wq[0::3][: len(range(1, k, 3))]                  # tie each (+B, -B) pair so it cancels exactly
    u = np.exp(np.random.default_rng([seed, _SEED_S]).uniform(math.log(0.5), math.log(2.0), size=n))
    scales = (4.0 / (127.0 * math.sqrt(k))) * u
    bias = 0.5 * make_values("normal" if trap else dist, (n,), seed + _SEED_B, dtype)
    return {"x": x, "wq": wq, "scales": scales.astype(np.float32), "bias": bias}


def _reference(inp: dict, shape: dict, dtype: str) -> dict:
    w = inp["wq"].astype(np.float64) * inp["scales"].astype(np.float64)[None, :]
    z = inp["x"] @ w + inp["bias"][None, :]
    return {"out": z * 0.5 * (1.0 + np.tanh(0.5 * z))}                # z * sigmoid(z), overflow-free


def _snap(v: int, choices: tuple) -> int:
    """Nearest allowed dimension (ties go to the larger one)."""
    return min(choices, key=lambda c: (abs(c - v), -c))


def _projection_dims() -> list[tuple[int, int]]:
    """(K, N) of real projections (q/o, gate/up, down) of the repo's model table, snapped into the shape class.

    The shape class only offers K in {1024, 2048, 4096} and N in {1024, 2048, 4096, 11008}; model dimensions such as
    14336 or 18944 are snapped to the nearest choice (11008 for the intermediate size), 3584 to 4096. Projections
    whose weight is too small to be above the launch-bound SOL floor are dropped.
    """
    out: list[tuple[int, int]] = []
    for name in ("llama-3.1-8b", "qwen2.5-7b", "qwen3-30b-a3b"):
        d = MODELS[name]
        qdim = d.num_heads * d.head_dim
        for k, n in ((d.hidden_size, d.intermediate_size), (d.hidden_size, qdim), (d.intermediate_size, d.hidden_size)):
            kn = (_snap(k, K_CHOICES), _snap(n, N_CHOICES))
            if kn[0] * kn[1] >= 1 << 21 and kn not in out:
                out.append(kn)
    return out


def _timing_shapes(trace, rng: np.random.Generator, n: int) -> list[dict]:
    """M from the per-step token distribution (p10 decode-ish ... p99 prefill-ish); (K, N) cycle through projections."""
    ms = quantile_values(trace.step_tokens, (10, 50, 90, 99), 1, M_MAX)
    kn = _projection_dims()
    return [{"M": ms[i % len(ms)], "K": kn[i % len(kn)][0], "N": kn[i % len(kn)][1]} for i in range(n)]


OP = OperatorDef(
    name="quant-gemm-epilogue",
    inputs=(TensorDef("x"), TensorDef("wq", "int8"), TensorDef("scales", "fp32"), TensorDef("bias")),
    outputs=(TensorDef("out"),),
    make_inputs=_make_inputs,
    reference=_reference,
    visible_shapes=({"M": 5, "K": 1024, "N": 1024}, {"M": 33, "K": 2048, "N": 2048},
                    {"M": 130, "K": 1024, "N": 2048}),
    timing_shapes=_timing_shapes,
    description="INT8 weight-only (W8A16) linear layer with fused bias + SiLU epilogue, fp32 accumulation",
)
