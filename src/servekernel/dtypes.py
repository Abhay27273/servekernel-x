"""Compute-dtype handling shared by the trusted parent and the sandboxed worker.

Inputs travel between processes as float32 arrays that are *already rounded* to the compute dtype (fp16/bf16), so
the float64 reference sees exactly the numbers the kernel sees, and the cast back to fp16/bf16 in the worker is exact.
"""
from __future__ import annotations

import numpy as np

try:  # ml_dtypes ships with jax; bf16 rounding needs it
    import ml_dtypes
except ImportError:  # pragma: no cover - only on a machine without jax
    ml_dtypes = None

FLOAT_DTYPES = ("fp32", "fp16", "bf16")
FINITE_MAX = {"fp16": 65504.0, "bf16": 3.3895e38, "fp32": 3.4028e38}
INT_DTYPES = ("int8", "int32", "int64")


def resolve_dtype(spec_dtype: str, device_default: str) -> str:
    return device_default if spec_dtype == "device_default" else spec_dtype


def round_to(arr: np.ndarray, dtype: str) -> np.ndarray:
    """Round float values to `dtype` and return them as float32 (exactly representable)."""
    a = np.asarray(arr, dtype=np.float64)
    if dtype == "fp32":
        return a.astype(np.float32)
    if dtype == "fp16":
        # Overflow to inf is a data bug, not something to hide: callers clip first (distributions do).
        with np.errstate(over="ignore"):
            return a.astype(np.float16).astype(np.float32)
    if dtype == "bf16":
        if ml_dtypes is None:
            raise RuntimeError("bf16 needs the ml_dtypes package (pip install ml_dtypes)")
        return a.astype(np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)
    raise ValueError(f"not a float dtype: {dtype!r}")


def eps_of(dtype: str) -> float:
    """Machine epsilon of a float dtype (used to scale default tolerances)."""
    return {"fp32": 1.19e-7, "fp16": 9.77e-4, "bf16": 7.81e-3}[dtype]


def is_float(dtype: str) -> bool:
    return dtype in FLOAT_DTYPES
