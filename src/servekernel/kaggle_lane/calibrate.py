"""Calibration microbenchmarks: what bandwidth / FLOPS does THIS device actually deliver?

Datasheet peaks are not reachable (a T4 copies at roughly 70-80% of 320 GB/s). The plan's decision point DP1 compares the
oracle's S against datasheet SOL and, if the pass threshold is unreachable, falls back to measured peaks. These
microbenchmarks produce the `measured:` block of a device profile, and the cross-session CV that says whether the
numbers can be trusted at all (protocol `timing.cv_max`).

Statistics are plain functions so they are testable offline; the device kernels only run on a real accelerator
(`run_calibration` refuses to label a CPU run with a device id).
"""
from __future__ import annotations

import statistics
import time
from datetime import datetime, timezone


def summarise(samples: list[float]) -> dict:
    if not samples:
        raise ValueError("no samples")
    med = statistics.median(samples)
    cv = (statistics.pstdev(samples) / statistics.fmean(samples)) if len(samples) > 1 and statistics.fmean(samples) else 0.0
    return {"median": med, "min": min(samples), "max": max(samples), "cv": cv, "n": len(samples)}


def gbps(bytes_moved: float, seconds: float) -> float:
    return bytes_moved / seconds / 1e9


def tflops(flop: float, seconds: float) -> float:
    return flop / seconds / 1e12


def _torch_calibration(reps: int, *, l2_bytes: int) -> dict:
    import torch
    assert torch.cuda.is_available(), "torch calibration needs CUDA"
    n = max(1 << 28, 16 * l2_bytes) // 2                       # fp16 elements; >= 256 MiB, >> L2
    x = torch.empty(n, dtype=torch.float16, device="cuda").normal_()
    y = torch.empty_like(x)
    a = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
    b = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")

    def timeit(fn, k=reps, warm=5):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        out = []
        for _ in range(k):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            out.append(s.elapsed_time(e) / 1000.0)
        return out

    copy_s = timeit(lambda: y.copy_(x))
    mm_s = timeit(lambda: torch.matmul(a, b))
    return {"stream_gbps": summarise([gbps(2 * x.numel() * 2, t) for t in copy_s]),
            "matmul_tflops": {"fp16": summarise([tflops(2 * 4096 ** 3, t) for t in mm_s])},
            "device_name": torch.cuda.get_device_name(0)}


def _jax_calibration(reps: int, *, l2_bytes: int) -> dict:
    import jax
    import jax.numpy as jnp
    dev = [d for d in jax.devices() if d.platform == "tpu"]
    assert dev, "jax calibration needs a TPU"
    n = 1 << 28                                              # 256M bf16 = 512 MiB
    x = jax.device_put(jnp.ones((n,), jnp.bfloat16), dev[0])
    copy = jax.jit(lambda v: v * jnp.bfloat16(1.0078125))   # one read + one write per element
    a = jax.device_put(jnp.ones((4096, 4096), jnp.bfloat16), dev[0])
    mm = jax.jit(lambda p, q: p @ q)

    def timeit(fn, *args, k=reps, warm=5):
        for _ in range(warm):
            fn(*args).block_until_ready()
        out = []
        for _ in range(k):
            t0 = time.perf_counter()
            fn(*args).block_until_ready()
            out.append(time.perf_counter() - t0)
        return out

    return {"stream_gbps": summarise([gbps(2 * n * 2, t) for t in timeit(copy, x)]),
            "matmul_tflops": {"bf16": summarise([tflops(2 * 4096 ** 3, t) for t in timeit(mm, a, a)])},
            "device_name": dev[0].device_kind}


def run_calibration(device_id: str, *, reps: int = 30) -> dict:
    from ..devices import load_device
    dev = load_device(device_id)
    body = (_torch_calibration if dev.platform == "gpu" else _jax_calibration)(reps, l2_bytes=dev.l2_bytes or (4 << 20))
    return {"device_id": device_id, "measured_utc": datetime.now(timezone.utc).isoformat(), "reps": reps,
            "datasheet": {"stream_gbps": dev.peak_hbm_gbps, "tflops": dev.peak_tflops}, **body}


def aggregate(runs: list[dict], *, cv_max: float) -> dict:
    """Combine calibration runs from SEPARATE sessions into the value to store in the device profile.

    `stable` is False if the across-session CV of the per-session medians exceeds `cv_max`: then the device's measured
    peak is not a reliable denominator and DP1 must not switch to `sol_mode: measured`.
    """
    if len(runs) < 2:
        raise ValueError("need >= 2 sessions to say anything about cross-session variance")
    ids = {r["device_id"] for r in runs}
    if len(ids) != 1:
        raise ValueError(f"calibration runs from different devices: {sorted(ids)}")
    sessions = {r["session_id"] for r in runs}
    if len(sessions) != len(runs):
        raise ValueError("runs must come from distinct sessions")

    def across(values: list[float]) -> dict:
        s = summarise(values)
        return {"median": s["median"], "cv_across_sessions": s["cv"], "n_sessions": s["n"]}

    bw = across([r["stream_gbps"]["median"] for r in runs])
    dtypes = sorted({k for r in runs for k in r["matmul_tflops"]})
    tf = {k: across([r["matmul_tflops"][k]["median"] for r in runs if k in r["matmul_tflops"]]) for k in dtypes}
    stable = bw["cv_across_sessions"] <= cv_max and all(v["cv_across_sessions"] <= cv_max for v in tf.values())
    ds = runs[0]["datasheet"]["stream_gbps"]
    return {"device_id": runs[0]["device_id"], "stable": stable, "cv_max": cv_max, "stream_gbps": bw, "tflops": tf,
            "fraction_of_datasheet_bw": (bw["median"] / ds) if ds else None,
            "profile_update": {"measured": {"stream_gbps": round(bw["median"], 2),
                                            "tflops": {k: round(v["median"], 2) for k, v in tf.items()}}}}
