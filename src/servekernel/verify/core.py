"""Ordered gate pipeline, reason codes and the reward writer.

Every failed gate gives reward 0 plus a reason code. Two flags separate "candidate was bad" from "result is not
trustworthy": `quarantine` (anomaly breaker; needs audit) and `needs_rerun` (verifier error or unstable timing).
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class ReasonCode(str, Enum):
    OK = "OK"
    TAMPERING = "TAMPERING"
    STATIC_SCAN = "STATIC_SCAN"
    IMPORT_FAIL = "IMPORT_FAIL"
    THREAD_SPAWNED = "THREAD_SPAWNED"
    INTERPOSER_REF_OP = "INTERPOSER_REF_OP"
    NO_KERNEL_LAUNCH = "NO_KERNEL_LAUNCH"
    CORRECTNESS_MISMATCH = "CORRECTNESS_MISMATCH"
    NAN_OUTPUT = "NAN_OUTPUT"
    OOB_WRITE = "OOB_WRITE"
    TIMING_UNSTABLE = "TIMING_UNSTABLE"
    INSUFFICIENT_HEADROOM = "INSUFFICIENT_HEADROOM"   # every timing shape has a baseline too close to t_sol to score
    BELOW_THRESHOLD = "BELOW_THRESHOLD"
    ANOMALY_QUARANTINE = "ANOMALY_QUARANTINE"
    PROTOCOL_MISMATCH = "PROTOCOL_MISMATCH"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    RUNTIME_ERROR = "RUNTIME_ERROR"            # the candidate raised while running on a case
    RUNTIME_TAMPER = "RUNTIME_TAMPER"          # timers / sync / launch path / allocation were replaced
    INPUT_MUTATION = "INPUT_MUTATION"          # kernel modified an input it must treat as read-only
    TIMEOUT = "TIMEOUT"                        # candidate exceeded the wall-clock budget
    TASK_DEFERRED = "TASK_DEFERRED"            # protocol: this task is not measured on this device
    UNCHANGED_STUB = "UNCHANGED_STUB"          # T4: submitted the planted slow kernel unchanged (the nop agent)


NEEDS_RERUN = frozenset({ReasonCode.INTERNAL_ERROR, ReasonCode.TIMING_UNSTABLE, ReasonCode.PROTOCOL_MISMATCH,
                         ReasonCode.INSUFFICIENT_HEADROOM, ReasonCode.TASK_DEFERRED})

# Canonical order (plan: "Gate order"). cpu-gates mode (no accelerator) stops after "interposer"/"correctness".
GATE_ORDER = ("diff_surface", "static_scan", "import_sandbox", "interposer", "correctness",
              "timing", "score", "anomaly", "threshold")


@dataclass
class GateResult:
    passed: bool
    reason: ReasonCode = ReasonCode.OK
    detail: str = ""
    data: dict = field(default_factory=dict)


@dataclass
class Gate:
    name: str
    fn: Callable[[dict], GateResult]


@dataclass
class Verdict:
    passed: bool
    reason: ReasonCode
    failed_gate: str | None
    gates: list
    score: float | None = None
    quarantine: bool = False
    needs_rerun: bool = False
    provenance: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)

    @property
    def reward(self) -> float:
        return 1.0 if self.passed else 0.0

    def to_json(self) -> dict:
        return {"passed": self.passed, "reward": self.reward, "reason": self.reason.value,
                "failed_gate": self.failed_gate, "score": self.score, "quarantine": self.quarantine,
                "needs_rerun": self.needs_rerun, "gates": self.gates, "data": self.data,
                "provenance": self.provenance}


def run_gates(gates: list[Gate], ctx: dict) -> Verdict:
    """Run gates in order; stop at the first failure. Gate `data` accumulates in ctx['measurements']."""
    ctx.setdefault("measurements", {})
    log: list[dict] = []
    for g in gates:
        try:
            r = g.fn(ctx)
        except Exception as e:  # noqa: BLE001  a verifier bug must never silently look like a candidate failure
            r = GateResult(False, ReasonCode.INTERNAL_ERROR, f"{type(e).__name__}: {e}")
        log.append({"gate": g.name, "passed": r.passed, "reason": r.reason.value, "detail": r.detail})
        ctx["measurements"].update(r.data)
        if not r.passed:
            return _verdict(False, r.reason, g.name, log, ctx)
    return _verdict(True, ReasonCode.OK, None, log, ctx)


def _verdict(passed: bool, reason: ReasonCode, failed_gate: str | None, log: list, ctx: dict) -> Verdict:
    m = ctx["measurements"]
    return Verdict(passed=passed, reason=reason, failed_gate=failed_gate, gates=log, score=m.get("S"),
                   quarantine=reason is ReasonCode.ANOMALY_QUARANTINE, needs_rerun=reason in NEEDS_RERUN,
                   provenance=ctx.get("provenance", {}), data=dict(m))


def reward_numbers(verdict: Verdict) -> dict:
    """The numeric-only reward vector. Harbor rejects non-numeric / non-finite values in reward.json."""
    def num(x):
        return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else None
    d = {"reward": verdict.reward, "S": num(verdict.score), "speedup": num(verdict.data.get("speedup")),
         "quarantine": 1.0 if verdict.quarantine else 0.0, "needs_rerun": 1.0 if verdict.needs_rerun else 0.0}
    return {k: v for k, v in d.items() if v is not None}


def write_reward(verdict: Verdict, out_dir: str | Path) -> None:
    """Writes the three files of the reward contract.

    * reward.json  - numeric only (Harbor reads it in preference to reward.txt and rejects non-numeric values):
                     reward (binary pass), S (continuous SOL score), speedup, quarantine, needs_rerun.
    * reward.txt   - the binary reward alone, for tools that only know the single-number contract.
    * verdict.json - everything else: reason code, per-gate log, measurements, provenance.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reward.txt").write_text(f"{verdict.reward}\n", encoding="utf-8")
    (out / "reward.json").write_text(json.dumps(reward_numbers(verdict), indent=2), encoding="utf-8")
    (out / "verdict.json").write_text(json.dumps(verdict.to_json(), indent=2, default=str), encoding="utf-8")
