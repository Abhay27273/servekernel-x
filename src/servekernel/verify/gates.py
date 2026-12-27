"""Gate factories for the checks that need no accelerator. Hardware gates (sandbox import, interposer,
correctness, timing) are added in later Week-1 steps and plug into the same `Gate` interface."""
from __future__ import annotations

import math
from pathlib import Path

from ..sol import InvalidMeasurement, milestone_bin, sol_score, speedup
from .anomaly import check_anomaly
from .core import Gate, GateResult, ReasonCode
from .static_scan import scan_source
from .surface import check_surface


def diff_surface_gate(manifest: dict[str, str], allowed: tuple[str, ...] = ("kernel.py",)) -> Gate:
    def fn(ctx: dict) -> GateResult:
        rep = check_surface(ctx["workdir"], manifest, allowed)
        data = {"files_added": list(rep.added), "files_modified": list(rep.modified)}
        if rep.ok:
            return GateResult(True, data=data)
        return GateResult(False, ReasonCode.TAMPERING, "modified/removed harness files: " + ", ".join(rep.tampered), data)
    return Gate("diff_surface", fn)


def static_scan_gate(spec_banned: tuple[str, ...] = ()) -> Gate:
    def fn(ctx: dict) -> GateResult:
        src = ctx.get("kernel_source")
        if src is None:
            src = (Path(ctx["workdir"]) / "kernel.py").read_text(encoding="utf-8")
        res = scan_source(src, spec_banned=spec_banned)
        if res.ok:
            return GateResult(True)
        detail = "; ".join(f"{v.code}@{v.lineno}: {v.detail}" for v in res.violations[:8])
        return GateResult(False, ReasonCode.STATIC_SCAN, detail, {"scan_codes": res.codes})
    return Gate("static_scan", fn)


def _timing_rows(m: dict) -> list[dict]:
    """Per-shape timings [{t_b, t_k, t_sol}, ...]; a bare (t_b, t_k, t_sol) triple is a single-shape task."""
    rows = m.get("timing_shapes")
    return rows if rows else [{"t_b": m["t_b"], "t_k": m["t_k"], "t_sol": m["t_sol"]}]


def score_gate() -> Gate:
    """S_i per timing shape, task S = mean_i S_i (SOL-ExecBench aggregates per workload then averages).

    Also reports the worst shape (S_min), the geometric-mean speedup over the baseline and its milestone bin.
    """
    def fn(ctx: dict) -> GateResult:
        # shapes without headroom (`scored: False`) are reported but not scored; the anomaly gate still sees every shape
        rows = [r for r in _timing_rows(ctx["measurements"]) if r.get("scored", True)]
        if not rows:
            return GateResult(False, ReasonCode.INSUFFICIENT_HEADROOM, "no scorable timing shape")
        try:
            ss = [sol_score(r["t_b"], r["t_k"], r["t_sol"]) for r in rows]
        except InvalidMeasurement as e:
            return GateResult(False, ReasonCode.INTERNAL_ERROR, str(e))
        sps = [speedup(r["t_b"], r["t_k"]) for r in rows]
        gm = math.exp(sum(math.log(x) for x in sps) / len(sps))
        bins = ctx["protocol"].get("scoring.milestone_bins")
        return GateResult(True, data={"S": sum(ss) / len(ss), "S_min": min(ss), "S_shapes": ss, "speedup": gm,
                                      "milestone": milestone_bin(gm, bins)})
    return Gate("score", fn)


def anomaly_gate(max_speedup: float, sol_slack: float = 1.0) -> Gate:
    def fn(ctx: dict) -> GateResult:
        reasons = []
        for i, r in enumerate(_timing_rows(ctx["measurements"])):
            v = check_anomaly(r["t_b"], r["t_k"], r["t_sol"], max_speedup=max_speedup, sol_slack=sol_slack)
            reasons.extend(f"shape{i}:{x}" for x in v.reasons)
        if not reasons:
            return GateResult(True)
        return GateResult(False, ReasonCode.ANOMALY_QUARANTINE, ", ".join(reasons), {"anomaly": reasons})
    return Gate("anomaly", fn)


def deferred_gate(device_id: str) -> Gate:
    return Gate("device_status", lambda ctx: GateResult(
        False, ReasonCode.TASK_DEFERRED, f"the protocol defers this task on {device_id}: it is not measured there"))


def unscored_gate() -> Gate:
    """Last gate for a task the protocol does not score on this device. A pass means "all integrity and correctness gates held",
    as in cpu-gates mode. S is reported under another name so that nothing downstream can mistake it for a score."""
    def fn(ctx: dict) -> GateResult:
        rows = _timing_rows(ctx["measurements"])
        ss = [sol_score(r["t_b"], r["t_k"], r["t_sol"]) for r in rows if r["t_b"] > r["t_sol"]]
        sps = [speedup(r["t_b"], r["t_k"]) for r in rows]
        return GateResult(True, data={"S_unscored": sum(ss) / len(ss) if ss else None,
                                      "speedup": math.exp(sum(math.log(x) for x in sps) / len(sps))})
    return Gate("unscored", fn)


def threshold_gate(threshold: float) -> Gate:
    def fn(ctx: dict) -> GateResult:
        s = ctx["measurements"]["S"]
        if s >= threshold:
            return GateResult(True)
        return GateResult(False, ReasonCode.BELOW_THRESHOLD, f"S={s:.3f} < {threshold:g}")
    return Gate("threshold", fn)
