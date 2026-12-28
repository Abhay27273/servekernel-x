"""Load, validate and hash protocol.yaml. The hash is stamped on every result."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_REQUIRED = {
    "timing": ("warmup_range", "reps", "processes", "score_sd_max", "discard_processes", "cv_max", "max_attempts", "idle_every", "blocker_cap_s",
               "host_launch_cap_s", "audit_calls", "soak"),
    "scoring": ("pass_threshold", "sol_mode", "anomaly_speedup_max", "milestone_bins", "min_headroom",
                "speedup_limit_exempt_tiers", "device_status"),
    "correctness": ("distributions", "poison_nan", "guard_band_elems", "max_case_bytes"),
    "replay": ("max_ratio_diff", "min_sessions", "oracle_trials"),
    "stats": ("bootstrap_resamples", "ci", "k_trials"),
}


class ProtocolError(ValueError):
    pass


class ProtocolMismatch(ProtocolError):
    """A result was produced under a different protocol than the one now loaded."""


def canonical_hash(data: Any) -> str:
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class Protocol:
    data: dict
    sha256: str

    @property
    def version(self) -> str:
        return self.data["protocol_version"]

    def get(self, dotted: str) -> Any:
        cur: Any = self.data
        for part in dotted.split("."):
            cur = cur[part]
        return cur

    def task_status(self, device_id: str, task_id: str) -> str:
        """"scored" | "unscored" (gates and timing only, no S) | "deferred" (not timed on this device)."""
        for status, tasks in (self.get("scoring.device_status").get(device_id) or {}).items():
            if task_id in tasks:
                return status
        return "scored"


def validate(data: dict) -> None:
    problems: list[str] = []
    if "protocol_version" not in data:
        problems.append("missing protocol_version")
    for section, keys in _REQUIRED.items():
        if section not in data:
            problems.append(f"missing section {section!r}")
            continue
        for k in keys:
            if k not in data[section]:
                problems.append(f"missing {section}.{k}")
    if not problems:
        t, s = data["timing"], data["scoring"]
        lo, hi = t["warmup_range"]
        if not (0 <= lo <= hi):
            problems.append("timing.warmup_range must be [lo, hi] with 0 <= lo <= hi")
        if t["reps"] < 1 or t["processes"] < 1:
            problems.append("timing.reps and timing.processes must be >= 1")
        if not 0 < t["score_sd_max"] < 1 or t["discard_processes"] < 0:
            problems.append("timing.score_sd_max must be in (0, 1) and timing.discard_processes >= 0")
        if not 0 < t["cv_max"] < 1:
            problems.append("timing.cv_max must be in (0, 1)")
        if t["max_attempts"] < 1 or not 1 <= t["idle_every"] <= t["reps"]:
            problems.append("timing.max_attempts must be >= 1 and timing.idle_every in [1, reps]")
        if t["blocker_cap_s"] <= 0 or t["host_launch_cap_s"] < 0:
            problems.append("timing.blocker_cap_s must be > 0 and timing.host_launch_cap_s >= 0")
        if not 1 <= t["audit_calls"] <= t["reps"]:
            problems.append("timing.audit_calls must be in [1, reps]")
        k = t["soak"]
        if not (isinstance(k, dict) and {"min_s", "max_s", "window", "temp_band_c"} <= set(k)
                and 0 <= k["min_s"] <= k["max_s"] and k["window"] >= 2 and k["temp_band_c"] >= 0):
            problems.append("timing.soak needs 0 <= min_s <= max_s, window >= 2 and temp_band_c >= 0")
        for dev, groups in s["device_status"].items():
            listed = [x for g in groups.values() for x in g]
            if set(groups) - {"unscored", "deferred"} or len(set(listed)) != len(listed):
                problems.append(f"scoring.device_status.{dev} may only list each task once, under unscored or deferred")
        if s["min_headroom"] <= 1:
            problems.append("scoring.min_headroom must be > 1")
        if not 0 < s["pass_threshold"] < 1:
            problems.append("scoring.pass_threshold must be in (0, 1)")
        if s["sol_mode"] not in ("datasheet", "measured"):
            problems.append("scoring.sol_mode must be 'datasheet' or 'measured'")
        if s["anomaly_speedup_max"] <= 1:
            problems.append("scoring.anomaly_speedup_max must be > 1")
        if data["correctness"]["max_case_bytes"] < 1 << 20:
            problems.append("correctness.max_case_bytes must be >= 1 MiB")
        if not 0 < data["stats"]["ci"] < 1:
            problems.append("stats.ci must be in (0, 1)")
    if problems:
        raise ProtocolError("invalid protocol.yaml: " + "; ".join(problems))


def default_protocol_path() -> Path:
    env = os.environ.get("SERVEKERNEL_PROTOCOL")
    if env:
        return Path(env)
    here = Path.cwd() / "protocol.yaml"
    if here.is_file():
        return here
    for parent in Path(__file__).resolve().parents:
        cand = parent / "protocol.yaml"
        if cand.is_file():
            return cand
    raise FileNotFoundError("protocol.yaml not found (set SERVEKERNEL_PROTOCOL)")


def load_protocol(path: str | Path | None = None) -> Protocol:
    p = Path(path) if path else default_protocol_path()
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ProtocolError(f"{p} is not a mapping")
    validate(data)
    return Protocol(data=data, sha256=canonical_hash(data))


def check_protocol_hash(result_hash: str, protocol: Protocol) -> None:
    if result_hash != protocol.sha256:
        raise ProtocolMismatch(
            f"result protocol hash {result_hash[:12]}... != loaded protocol {protocol.sha256[:12]}... "
            f"(v{protocol.version}); out-of-protocol results are rejected at ingest")
