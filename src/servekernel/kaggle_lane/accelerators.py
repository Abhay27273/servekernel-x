"""Which Kaggle accelerator each device profile needs, and how the session proves it really got it.

Identifiers come from the installed `kaggle` CLI (2.2.6) help text: 'NvidiaTeslaT4' (GPU T4 x2) and 'TpuV5E8'
(TPU v5e-8). The server silently substitutes a replacement for a retired shape, so every job checks the hardware it
actually received before it measures anything.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Accelerator:
    device_id: str
    machine_shape: str            # value for `kaggle kernels push --accelerator`
    platform: str                 # "gpu" | "tpu"
    name_regex: str               # must match the device name the session reports
    expected_count: int | None    # devices the session should expose (None: do not check)
    verified: bool                # the regex / count have been seen on real hardware


ACCELERATORS = {
    # seen on a real session (2026-12-22): torch reported ["Tesla T4", "Tesla T4"], so the regex and the count of 2 hold
    "t4": Accelerator("t4", "NvidiaTeslaT4", "gpu", r"\bT4\b", 2, verified=True),
    # jax reports a v5e chip as device_kind "TPU v5 lite" (not verified on this account yet)
    "tpu_v5e": Accelerator("tpu_v5e", "TpuV5E8", "tpu", r"v5\s*(lite|e)", 8, verified=False),
}


def accelerator_for(device_id: str) -> Accelerator:
    try:
        return ACCELERATORS[device_id]
    except KeyError:
        raise KeyError(f"no Kaggle accelerator is defined for device {device_id!r}; known: {sorted(ACCELERATORS)}") from None


def check_probe(device_id: str, probe: dict) -> tuple[bool, str]:
    """`probe` = {"platform": "gpu"|"tpu"|"cpu", "names": [str, ...]}. Returns (ok, explanation)."""
    acc = accelerator_for(device_id)
    if probe.get("platform") != acc.platform:
        return False, f"session platform is {probe.get('platform')!r}, device {device_id} needs {acc.platform!r}"
    names = probe.get("names") or []
    if not names:
        return False, "session reports no devices"
    bad = [n for n in names if not re.search(acc.name_regex, n, re.IGNORECASE)]
    if bad:
        return False, f"device name(s) {bad} do not match /{acc.name_regex}/ required for {device_id}"
    # Only the first device is ever timed on, so the count is advisory: a different count is reported, not fatal.
    note = "" if acc.expected_count in (None, len(names)) else f" (expected {acc.expected_count} devices, saw {len(names)})"
    return True, f"{len(names)} x {names[0]}{note}"
