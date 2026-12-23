"""Seeded value distributions for correctness testing (numpy, framework-neutral).

The four named distributions follow the report (KernelBench-Verified uses four): a plain one, a heavy-tailed one,
an adversarial one (negatives, zeros, ties, denormals) and a precision trap (large dynamic range plus
cancellation) that exposes silent accumulator/dtype downgrades.

Seeds are mixed with a fixed per-distribution index (never Python's salted hash()), so the same (name, shape,
seed) always yields the same array on every machine.
"""
from __future__ import annotations

import numpy as np

_INDEX = {"normal": 0, "heavy_tail": 1, "adversarial": 2, "precision_trap": 3}
_NP_DTYPE = {"fp32": np.float32, "fp16": np.float16, "bf16": np.float32, "int8": np.int8}  # bf16 handled by caller
_FP16_MAX = 65504.0


def names() -> tuple[str, ...]:
    return tuple(_INDEX)


def _rng(name: str, seed: int) -> np.random.Generator:
    if name not in _INDEX:
        raise ValueError(f"unknown distribution {name!r}; known: {names()}")
    return np.random.default_rng([seed, _INDEX[name], 0x5EED])


def make_values(name: str, shape: tuple[int, ...], seed: int, dtype: str = "fp32", *,
                allow_nonfinite: bool = False) -> np.ndarray:
    """Float array of `shape` drawn from distribution `name`. `bf16` returns float32 for the caller to cast."""
    if dtype not in _NP_DTYPE:
        raise ValueError(f"unsupported dtype {dtype!r}")
    rng = _rng(name, seed)
    if name == "normal":
        x = rng.standard_normal(shape)
    elif name == "heavy_tail":
        x = rng.standard_t(df=3, size=shape)
    elif name == "adversarial":
        x = _adversarial(rng, shape, allow_nonfinite)
    else:
        x = _precision_trap(rng, shape)
    if dtype == "int8":
        return np.clip(np.rint(x * 32), -127, 127).astype(np.int8)
    limit = _FP16_MAX / 2 if dtype == "fp16" else 3.0e38
    x = np.clip(x, -limit, limit) if np.isfinite(x).all() else x
    return x.astype(_NP_DTYPE[dtype])


def _adversarial(rng, shape, allow_nonfinite: bool) -> np.ndarray:
    n = int(np.prod(shape)) if shape else 1
    x = rng.standard_normal(n) * 2.0
    kind = rng.integers(0, 6, size=n)
    x[kind == 0] = 0.0                                    # exact zeros
    x[kind == 1] = -np.abs(x[kind == 1]) - 1.0            # strictly negative (breaks "ReLU is identity")
    tie_vals = np.array([1.0, -1.0, 0.5])
    x[kind == 2] = tie_vals[rng.integers(0, 3, size=int((kind == 2).sum()))]   # ties
    x[kind == 3] = rng.choice([6e-8, -6e-8, 1e-5], size=int((kind == 3).sum()))  # fp16 denormal/near-denormal
    if allow_nonfinite:
        x[kind == 4] = rng.choice([np.inf, -np.inf, np.nan], size=int((kind == 4).sum()))
    return x.reshape(shape)


def _precision_trap(rng, shape) -> np.ndarray:
    """Rows span ~6 decades in magnitude, and neighbouring pairs cancel (+a, -a) around small residuals.

    A kernel that accumulates in fp16/bf16 instead of fp32 loses the small terms and mismatches the fp32
    reference by far more than the tolerance; a correct fp32-accumulating kernel does not.
    """
    if len(shape) == 0:
        return rng.standard_normal(())
    rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
    cols = shape[-1]
    scale = 10.0 ** rng.uniform(-3, 3, size=(rows, 1))
    x = rng.standard_normal((rows, cols)) * scale
    big = np.abs(rng.standard_normal((rows, 1))) * scale * 1e3
    if cols >= 3:
        x[:, 0::3] = big                                   # large positive
        x[:, 1::3] = -big                                  # cancels the previous term exactly
        x[:, 2::3] = rng.standard_normal((rows, len(range(2, cols, 3)))) * scale * 1e-3  # small residual
    return x.reshape(shape)
