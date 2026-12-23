"""Device profiles: hardware peaks, dtype and tolerance, kept separate from task specs so one spec scores on any device."""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources

import yaml


class DeviceError(ValueError):
    pass


@dataclass(frozen=True)
class DeviceProfile:
    id: str
    name: str
    platform: str
    status: str
    arch: str
    default_dtype: str
    supported_dtypes: tuple
    peak_hbm_gbps: float | None
    peak_tflops: dict
    l2_bytes: int | None
    tolerance: dict
    measured: dict = field(default_factory=dict)
    source: str = ""
    verified: bool = False

    def _require_ready(self) -> None:
        if self.status != "ready":
            raise DeviceError(f"device {self.id!r} is a stub (status={self.status}); fill and verify its peaks first")

    def peak_bw_gbps(self, mode: str = "datasheet") -> float:
        self._require_ready()
        if mode == "datasheet":
            bw = self.peak_hbm_gbps
        elif mode == "measured":
            bw = self.measured.get("stream_gbps")
            if bw is None:
                raise DeviceError(f"{self.id}: sol_mode=measured but no measured stream_gbps (run calibration)")
        else:
            raise DeviceError(f"unknown sol_mode {mode!r}")
        if bw is None or bw <= 0:
            raise DeviceError(f"{self.id}: no usable bandwidth for mode {mode!r}")
        return float(bw)

    def peak_flops_tflops(self, dtype: str, mode: str = "datasheet") -> float:
        self._require_ready()
        if mode == "measured":
            v = self.measured.get("tflops", {}).get(dtype)
            if v is not None:
                return float(v)
        v = self.peak_tflops.get(dtype)
        if v is None or v <= 0:
            raise DeviceError(f"{self.id}: no peak TFLOPS for dtype {dtype!r}")
        return float(v)


def list_devices() -> list[str]:
    root = resources.files("servekernel") / "devices"
    return sorted(p.name[:-5] for p in root.iterdir() if p.name.endswith(".yaml"))


def load_device(device_id: str) -> DeviceProfile:
    path = resources.files("servekernel") / "devices" / f"{device_id}.yaml"
    if not path.is_file():
        raise DeviceError(f"unknown device {device_id!r}; known: {list_devices()}")
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    return DeviceProfile(
        id=d["id"], name=d["name"], platform=d["platform"], status=d["status"], arch=d["arch"],
        default_dtype=d["default_dtype"], supported_dtypes=tuple(d["supported_dtypes"]),
        peak_hbm_gbps=d.get("peak_hbm_gbps"), peak_tflops=d.get("peak_tflops") or {},
        l2_bytes=d.get("l2_bytes"), tolerance=d["tolerance"], measured=d.get("measured") or {},
        source=d.get("source", ""), verified=bool(d.get("verified", False)))
