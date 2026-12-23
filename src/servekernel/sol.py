"""Speed-of-light (roofline) bound and the SOL score S.

S = (t_b - t_sol) / ((t_k - t_sol) + (t_b - t_sol))    (SOL-ExecBench formula)
    0.5 when the candidate only matches the baseline, 1.0 at the speed of light, -> 0 as it gets slower.
"""
from __future__ import annotations

from .devices import DeviceProfile
from .safe_expr import eval_expr

DTYPE_BYTES = {"fp32": 4, "tf32": 4, "fp16": 2, "bf16": 2, "fp8": 1, "int8": 1, "int32": 4, "int64": 8}


class InvalidMeasurement(ValueError):
    """Timings that cannot be scored (non-positive, or baseline at/below the speed of light)."""


def dtype_bytes(dtype: str) -> int:
    try:
        return DTYPE_BYTES[dtype]
    except KeyError as e:
        raise ValueError(f"unknown dtype {dtype!r}") from e


def sol_seconds(sol: dict, shape: dict, dtype: str, device: DeviceProfile, *, mode: str = "datasheet",
                flops_dtype: str | None = None) -> float:
    """max(bytes / peak_bw, flops / peak_flops) for one call at `shape`.

    `sol` holds expressions over the shape params plus `dtype_bytes`: {"bytes": "...", "flops": "..."}.
    """
    env = {**shape, "dtype_bytes": dtype_bytes(dtype)}
    nbytes = eval_expr(sol["bytes"], env)
    flops = eval_expr(sol["flops"], env) if sol.get("flops") not in (None, "", "0", 0) else 0
    if nbytes < 0 or flops < 0:
        raise ValueError("sol bytes/flops must be non-negative")
    t_mem = nbytes / (device.peak_bw_gbps(mode) * 1e9)
    t_cmp = flops / (device.peak_flops_tflops(flops_dtype or dtype, mode) * 1e12) if flops > 0 else 0.0
    t = max(t_mem, t_cmp)
    if t <= 0:
        raise ValueError("sol bound is zero; spec must move bytes or do flops")
    return t


def sol_score(t_b: float, t_k: float, t_sol: float) -> float:
    """S in [0, 1]. Raises InvalidMeasurement when the inputs cannot define a score."""
    if not (t_b > 0 and t_k > 0 and t_sol > 0):
        raise InvalidMeasurement("timings must be positive")
    if t_b <= t_sol:
        raise InvalidMeasurement(
            f"baseline ({t_b:.3e}s) at or below the speed-of-light bound ({t_sol:.3e}s): bound or measurement is wrong")
    head = t_b - t_sol
    den = (t_k - t_sol) + head
    if den <= 0:  # candidate faster than physically possible; clamp, anomaly gate quarantines it
        return 1.0
    return min(1.0, max(0.0, head / den))


def speedup(t_b: float, t_k: float) -> float:
    if t_b <= 0 or t_k <= 0:
        raise InvalidMeasurement("timings must be positive")
    return t_b / t_k


def milestone_bin(speedup_x: float, bins: list[float]) -> float | None:
    """Highest bin the speedup reaches (e.g. 1.2 for a 1.27x speedup), or None if below the lowest."""
    reached = [b for b in sorted(bins) if speedup_x >= b]
    return reached[-1] if reached else None
