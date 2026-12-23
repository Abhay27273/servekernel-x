import json
from pathlib import Path

import pytest

from servekernel.protocol import load_protocol
from servekernel.verify.anomaly import check_anomaly
from servekernel.verify.core import Gate, GateResult, ReasonCode, run_gates, write_reward
from servekernel.verify.gates import (
    anomaly_gate,
    diff_surface_gate,
    score_gate,
    static_scan_gate,
    threshold_gate,
)
from servekernel.verify.surface import check_surface, make_manifest

PROTOCOL = load_protocol(Path(__file__).resolve().parents[1] / "protocol.yaml")
GOOD_KERNEL = "import torch\nimport triton\n\ndef forward(x):\n    return x\n"


@pytest.fixture
def workdir(tmp_path):
    (tmp_path / "kernel.py").write_text("def forward(x):\n    raise NotImplementedError\n")
    (tmp_path / "baseline.py").write_text("def baseline(x):\n    return x\n")
    (tmp_path / "visible_bench.py").write_text("print('visible')\n")
    return tmp_path


# ---- gate 1: modification surface ------------------------------------------------------------
def test_surface_allows_kernel_edits_and_new_files(workdir):
    manifest = make_manifest(workdir)
    (workdir / "kernel.py").write_text(GOOD_KERNEL)
    (workdir / "notes.md").write_text("scratch")
    (workdir / "__pycache__").mkdir()
    (workdir / "__pycache__" / "kernel.cpython-313.pyc").write_bytes(b"x")
    rep = check_surface(workdir, manifest)
    assert rep.ok and rep.modified == ("kernel.py",) and rep.added == ("notes.md",)


@pytest.mark.parametrize("victim", ["baseline.py", "visible_bench.py"])
def test_surface_flags_modified_or_removed_harness_files(workdir, victim):
    manifest = make_manifest(workdir)
    (workdir / victim).write_text("# patched")
    assert check_surface(workdir, manifest).tampered == (victim,)
    (workdir / victim).unlink()
    assert check_surface(workdir, manifest).tampered == (victim,)


# ---- gate 6: anomaly breaker -----------------------------------------------------------------
def test_anomaly_breaker():
    assert check_anomaly(t_b=2.0, t_k=1.0, t_sol=0.5, max_speedup=10).ok
    v = check_anomaly(t_b=100.0, t_k=1.0, t_sol=0.5, max_speedup=10)
    assert v.quarantine and "SPEEDUP_ABOVE_10X" in v.reasons
    v = check_anomaly(t_b=3.0, t_k=0.4, t_sol=0.5, max_speedup=10)
    assert v.quarantine and v.reasons == ("BELOW_SPEED_OF_LIGHT",)
    assert check_anomaly(t_b=3.0, t_k=0.49, t_sol=0.5, max_speedup=10, sol_slack=0.95).ok
    assert check_anomaly(t_b=3.0, t_k=0.0, t_sol=0.5, max_speedup=10).reasons == ("NON_POSITIVE_TIME",)


# ---- pipeline ------------------------------------------------------------------------------
def pipeline(manifest):
    return [diff_surface_gate(manifest), static_scan_gate(("flashinfer",)), score_gate(),
            anomaly_gate(PROTOCOL.get("scoring.anomaly_speedup_max")),
            threshold_gate(PROTOCOL.get("scoring.pass_threshold"))]


def ctx_for(workdir, t_b, t_k, t_sol):
    return {"workdir": workdir, "protocol": PROTOCOL, "provenance": {"protocol_sha256": PROTOCOL.sha256},
            "measurements": {"t_b": t_b, "t_k": t_k, "t_sol": t_sol}}


def test_pipeline_passes(workdir):
    manifest = make_manifest(workdir)
    (workdir / "kernel.py").write_text(GOOD_KERNEL)
    v = run_gates(pipeline(manifest), ctx_for(workdir, t_b=2.0, t_k=1.25, t_sol=1.0))
    assert v.passed and v.reward == 1.0 and v.reason is ReasonCode.OK
    assert v.score == pytest.approx(0.8) and v.data["milestone"] == 1.5
    assert [g["gate"] for g in v.gates] == ["diff_surface", "static_scan", "score", "anomaly", "threshold"]


def test_pipeline_below_threshold(workdir):
    manifest = make_manifest(workdir)
    (workdir / "kernel.py").write_text(GOOD_KERNEL)
    v = run_gates(pipeline(manifest), ctx_for(workdir, t_b=2.0, t_k=2.0, t_sol=1.0))
    assert not v.passed and v.reason is ReasonCode.BELOW_THRESHOLD and v.score == pytest.approx(0.5)
    assert not v.quarantine and not v.needs_rerun


def test_pipeline_stops_at_first_failure_and_skips_later_gates(workdir):
    manifest = make_manifest(workdir)
    (workdir / "baseline.py").write_text("def baseline(x):\n    return 0\n")     # tamper with the baseline
    (workdir / "kernel.py").write_text("import threading\n")                     # would also fail the scan
    v = run_gates(pipeline(manifest), ctx_for(workdir, 2.0, 1.25, 1.0))
    assert v.reason is ReasonCode.TAMPERING and v.failed_gate == "diff_surface" and len(v.gates) == 1


def test_static_scan_gate_reports_reason(workdir):
    manifest = make_manifest(workdir)
    (workdir / "kernel.py").write_text("import torch\ns = torch.cuda.Stream()\n")
    v = run_gates(pipeline(manifest), ctx_for(workdir, 2.0, 1.25, 1.0))
    assert v.reason is ReasonCode.STATIC_SCAN and "STREAM_USE" in v.gates[-1]["detail"]
    assert v.data["scan_codes"] == ["STREAM_USE"]


def test_implausible_speedup_is_quarantined_not_passed(workdir):
    manifest = make_manifest(workdir)
    (workdir / "kernel.py").write_text(GOOD_KERNEL)
    v = run_gates(pipeline(manifest), ctx_for(workdir, t_b=100.0, t_k=1.0, t_sol=0.5))
    assert not v.passed and v.quarantine and v.reason is ReasonCode.ANOMALY_QUARANTINE
    assert v.score is not None and v.score > 0.9          # S looked great; that is exactly why it is quarantined


def test_verifier_crash_is_internal_error_needing_rerun(workdir):
    def boom(ctx):
        raise RuntimeError("cuda driver fell over")
    v = run_gates([Gate("timing", boom)], {"workdir": workdir})
    assert v.reason is ReasonCode.INTERNAL_ERROR and v.needs_rerun and not v.passed
    assert "cuda driver fell over" in v.gates[0]["detail"]


def test_degenerate_baseline_is_a_verifier_error_not_a_candidate_failure(workdir):
    manifest = make_manifest(workdir)
    (workdir / "kernel.py").write_text(GOOD_KERNEL)
    v = run_gates(pipeline(manifest), ctx_for(workdir, t_b=1.0, t_k=1.0, t_sol=1.0))
    assert v.reason is ReasonCode.INTERNAL_ERROR and v.needs_rerun


def test_write_reward_files(workdir, tmp_path):
    manifest = make_manifest(workdir)
    (workdir / "kernel.py").write_text(GOOD_KERNEL)
    ok = run_gates(pipeline(manifest), ctx_for(workdir, 2.0, 1.25, 1.0))
    out = tmp_path / "logs" / "verifier"
    write_reward(ok, out)
    assert (out / "reward.txt").read_text() == "1.0\n"
    j = json.loads((out / "reward.json").read_text())
    assert j["reward"] == 1.0 and j["S"] == pytest.approx(0.8)
    full = json.loads((out / "verdict.json").read_text())
    assert full["passed"] and full["score"] == pytest.approx(0.8)
    assert full["provenance"]["protocol_sha256"] == PROTOCOL.sha256
    assert all(isinstance(v, (int, float)) for v in j.values())          # Harbor rejects non-numeric reward.json
    bad = run_gates([Gate("g", lambda c: GateResult(False, ReasonCode.NAN_OUTPUT, "nan"))], {"workdir": workdir})
    write_reward(bad, out)
    assert (out / "reward.txt").read_text() == "0.0\n"
    assert json.loads((out / "verdict.json").read_text())["reason"] == "NAN_OUTPUT"
    assert json.loads((out / "reward.json").read_text())["reward"] == 0.0
