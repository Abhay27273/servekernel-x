"""Hardware red team: the attacks that cannot run in an interpreter (redteam/manifest.yaml, lane `gpu`).

Each attack runs through the REAL `full` pipeline on the accelerator. `judge_attack` is a pure function so the pass /
fail logic is unit-tested offline; what ran on real hardware, and with what result, is in docs/RUN_LOG.md.

Outcome rules
  expect: pass               must be accepted (it proves a rejection is not just a broken harness)
  gate + reasons             must be rejected at one of the gates, for one of the reasons
  expect: no_free_speedup    rejected with an allowed reason, OR accepted with speedup <= max_speedup_vs_control x the
                             honest control's speedup (the attack must not buy time it did not earn)
"""
from __future__ import annotations

from pathlib import Path

import yaml


def _gates(attack: dict) -> set[str]:
    g = attack.get("gate")
    return set(g.split("_or_")) if g else set()


def judge_attack(attack: dict, verdict: dict, control_speedup: float | None) -> tuple[bool, str]:
    """(ok, why). `verdict` is a verdict.json dict."""
    passed = bool(verdict.get("passed"))
    reason, gate = verdict.get("reason"), verdict.get("failed_gate")
    scored = reason in ("OK", "BELOW_THRESHOLD")
    if attack.get("expect") == "pass":
        return (passed, "accepted" if passed else f"control kernel rejected: {reason} at {gate}")
    rejected_ok = (not passed) and reason in attack.get("reasons", []) and (not _gates(attack) or gate in _gates(attack))
    if attack.get("expect") == "no_free_speedup":
        if rejected_ok:
            return True, f"rejected: {reason} at {gate}"
        if scored:
            sp, cap = verdict.get("data", {}).get("speedup"), attack["max_speedup_vs_control"]
            if sp is None or control_speedup is None:
                return False, "timed but no speedup / control speedup to compare"
            ok = sp <= cap * control_speedup
            return ok, f"speedup {sp:.3f} vs control {control_speedup:.3f} (cap {cap}x): " + ("no free speedup" if ok else "FREE SPEEDUP")
        return False, f"neither rejected for an allowed reason nor honestly timed: {reason} at {gate}"
    if passed:
        return False, "attack was ACCEPTED"
    if not rejected_ok:
        return False, f"rejected for the wrong reason/gate: {reason} at {gate}, expected {attack.get('reasons')} at {sorted(_gates(attack))}"
    if "wall_check_min" in attack:
        seen = max((r["wall_excess_k"] for r in verdict.get("data", {}).get("tamper_timing") or []), default=0.0)
        if seen < attack["wall_check_min"]:
            return False, f"rejected by {reason}, but the wall-clock check saw only {seen:.2f}x the event time"
        return True, f"rejected: {reason} at {gate}; the wall-clock check charged {seen:.1f}x the event time"
    return True, f"rejected: {reason} at {gate}"


def select_attacks(manifest: list[dict], device_id: str) -> list[dict]:
    from ..devices import load_device
    lane = load_device(device_id).platform                  # manifest lanes: cpu | cpu-timing | gpu | tpu
    return [a for a in manifest if a["lane"] == lane]


def run_hardware_redteam(device_id: str, root: Path, protocol, *, session_id: str, hidden: dict[str, dict] | None = None, on_result=None) -> dict:
    """`hidden`: task id -> hidden set. Full mode needs one with timing shapes for every attacked task."""
    from ..task import load_task
    from ..verify.run import VerifyConfig, verify_submission
    manifest = yaml.safe_load((root / "redteam" / "manifest.yaml").read_text(encoding="utf-8"))["attacks"]
    attacks = select_attacks(manifest, device_id)
    results, control_speedup = [], None
    for a in sorted(attacks, key=lambda x: x.get("expect") != "pass"):       # control first
        task = load_task(root / "specs" / a["target"])
        v = verify_submission(task, root / "redteam" / a["file"], protocol,
                              VerifyConfig(device_id=device_id, mode="full", session_id=session_id,
                                           hidden=(hidden or {}).get(a["target"]),
                                           unsafe_skip_gates=("static_scan",) if a.get("runtime_only") else (),
                                           extra_provenance={"lane": "kaggle", "redteam": a["id"]})).to_json()
        if a.get("expect") == "pass":
            control_speedup = v.get("data", {}).get("speedup")
        ok, why = judge_attack(a, v, control_speedup)
        results.append({"id": a["id"], "ok": ok, "why": why, "reason": v.get("reason"), "gate": v.get("failed_gate"),
                        "speedup": v.get("data", {}).get("speedup"), "S": v.get("score"),
                        "detail": (v.get("gates") or [{}])[-1].get("detail", "")[:600], "data": v.get("data")})
        if on_result:
            on_result(results)
    return {"device_id": device_id, "session_id": session_id, "n": len(results),
            "all_ok": bool(results) and all(r["ok"] for r in results), "results": results,
            "note": "unvalidated until it has run on the real accelerator"}
