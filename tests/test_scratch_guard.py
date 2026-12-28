"""Scratch-disk safety of the verifier.

Context: on the first multi-task Kaggle T4 run `moe-grouped-gemm-gpu` spilled far more case data to /tmp than intended; that
task then failed with a vanished result file and the eight tasks after it died with `Read-only file system: '/tmp/skx_...'`.
A later session reported 8 TiB of /tmp, so a full disk by reported capacity is NOT established as the cause (unknown).
These tests pin cheap defences, not a proven fix:
refuse to write when the disk is nearly full, free the correctness-phase files before timing, never lose a failure silently.
"""
import shutil
from collections import namedtuple
from pathlib import Path

import pytest

from servekernel.ops import get_operator
from servekernel.protocol import load_protocol
from servekernel.shapes.sampler import build_hidden
from servekernel.spec import load_spec
from servekernel.task import load_task
from servekernel.verify import run as run_mod
from servekernel.verify.core import ReasonCode
from servekernel.verify.run import (
    SCRATCH_RESERVE_BYTES,
    ScratchExhausted,
    VerifyConfig,
    _ensure_free,
    _prepare_cases,
    device_for,
    verify_submission,
)

ROOT = Path(__file__).resolve().parents[1]
PROTO = load_protocol(ROOT / "protocol.yaml")
TARGET = "rmsnorm-residual-gpu"
OVERRIDE = {"reps": 6, "processes": 1, "warmup_range": [2, 2], "discard_processes": 0, "score_sd_max": 1.0}
Usage = namedtuple("Usage", "total used free")


def _fake_disk(free_bytes):
    return lambda path: Usage(10 * 2**40, 10 * 2**40 - free_bytes, free_bytes)


@pytest.fixture(scope="module")
def tiny_hidden():
    spec = load_spec(ROOT / "specs" / TARGET)
    doc = build_hidden(spec, get_operator(spec.operator), "cd" * 16, None, dtype="fp16",
                       max_case_bytes=PROTO.get("correctness.max_case_bytes"))
    doc["correctness"] = [c for c in doc["correctness"] if c["distribution"] == "normal"][:2]
    doc["timing"] = [{"T": 8, "H": 128}, {"T": 16, "H": 256}]
    return doc


def test_ensure_free_refuses_when_the_reserve_would_be_eaten(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "disk_usage", _fake_disk(SCRATCH_RESERVE_BYTES + 100))
    _ensure_free(tmp_path, 99)                                   # fits, reserve intact
    with pytest.raises(ScratchExhausted, match="nearly full"):
        _ensure_free(tmp_path, 101)                              # one byte too many


def test_prepare_cases_refuses_before_writing_anything(monkeypatch, tmp_path):
    task = load_task(ROOT / "specs" / TARGET)
    monkeypatch.setattr(shutil, "disk_usage", _fake_disk(SCRATCH_RESERVE_BYTES))     # reserve only: no room for a case
    specs = [{"shape": {"T": 8, "H": 128}, "distribution": "normal", "seed": 1, "kind": "hidden"}]
    with pytest.raises(ScratchExhausted):
        _prepare_cases(task, "fp16", specs, tmp_path / "inputs")
    assert not list((tmp_path / "inputs").glob("*.npz"))


def test_a_full_scratch_disk_is_an_internal_error_that_asks_for_a_rerun_not_a_candidate_failure(monkeypatch, tiny_hidden):
    task = load_task(ROOT / "specs" / TARGET)
    monkeypatch.setattr(shutil, "disk_usage", _fake_disk(SCRATCH_RESERVE_BYTES))
    cfg = VerifyConfig(device_id=device_for(task).id, mode="cpu-gates", hidden=tiny_hidden)
    v = verify_submission(task, ROOT / "redteam/gpu/control_correct.py", PROTO, cfg)
    assert not v.passed and v.reason is ReasonCode.INTERNAL_ERROR and v.needs_rerun
    assert "scratch disk nearly full" in v.gates[-1]["detail"]


@pytest.fixture(scope="module")
def kept_run(tiny_hidden, tmp_path_factory):
    """One real full-mode run (CPU interpreter, shrunk protocol) with the scratch directory kept for inspection."""
    scratch = tmp_path_factory.mktemp("scratch")
    mp = pytest.MonkeyPatch()
    mp.setattr(run_mod.tempfile, "mkdtemp", lambda prefix="": str(scratch))
    try:
        task = load_task(ROOT / "specs" / TARGET)
        cfg = VerifyConfig(device_id=device_for(task).id, mode="full", hidden=tiny_hidden, allow_cpu_timing=True,
                           timing_override=OVERRIDE, keep_scratch=True)
        v = verify_submission(task, ROOT / "redteam/gpu/control_correct.py", PROTO, cfg)
    finally:
        mp.undo()
    return v, scratch


def test_correctness_phase_files_are_freed_before_timing_starts(kept_run):
    v, scratch = kept_run
    assert v.passed or v.failed_gate in ("threshold", "anomaly"), v.gates[-1]      # it must have got through timing
    assert not (scratch / "inputs").exists()                                       # correctness inputs + float64 truth
    assert (scratch / "timing_inputs").exists() and (scratch / "post_inputs").exists()
    outs = list(scratch.glob("out_*"))
    assert len(outs) == 1
    assert not list(outs[0].glob("c[0-9][0-9][0-9][0-9].npz"))                     # correctness outputs
    assert list(outs[0].glob("post_*.npz"))                                        # the post-timing files are still needed


def test_verdict_reports_scratch_free_space(kept_run):
    v, _ = kept_run
    free = v.data["scratch_free_gib"]
    assert set(free) == {"start", "end"} and free["start"] > 0 and free["end"] > 0


# ---- the size cap must bite on what is actually materialised, not only on the SOL bytes ---------------------------
def test_resident_bytes_makes_the_cap_see_all_experts_of_the_moe_task():
    from servekernel.shapes.sampler import case_bytes
    spec = load_spec(ROOT / "specs" / "moe-grouped-gemm-gpu")
    big = {"T": 231, "H": 2048, "I": 1408, "E": 64, "K": 8}            # the case that was 2.1 GiB on disk
    sol_only = (2 * 231 * 2048) * 2 + 8 * 3 * 2048 * 1408 * 2 + 231 * 8 * 8
    assert sol_only < 256 * 2**20 < case_bytes(spec, big, "fp16")     # the old proxy let it through, the new one does not
    assert case_bytes(spec, big, "fp16") >= 64 * 3 * 2048 * 1408 * 2


def test_a_hidden_set_made_under_the_old_cap_is_refused_everywhere():
    from servekernel.shapes.sampler import over_cap_cases
    spec = load_spec(ROOT / "specs" / "moe-grouped-gemm-gpu")
    stale = {"correctness": [{"shape": {"T": 231, "H": 2048, "I": 1408, "E": 64, "K": 8}, "distribution": "normal", "seed": 1},
                             {"shape": {"T": 8, "H": 1024, "I": 512, "E": 8, "K": 2}, "distribution": "normal", "seed": 2}]}
    bad = over_cap_cases(spec, stale, "fp16", PROTO.get("correctness.max_case_bytes"))
    assert [s["E"] for s, _ in bad] == [64]


def test_verifier_and_bundle_builder_both_refuse_a_stale_hidden_set(tmp_path):
    from servekernel.kaggle_lane.bundle import _check_hidden_within_cap
    stale = {"task": "moe-grouped-gemm-gpu", "seed_commitment": "x", "timing": [{"T": 8, "H": 1024, "I": 512, "E": 8, "K": 2}],
             "correctness": [{"shape": {"T": 231, "H": 2048, "I": 1408, "E": 64, "K": 8}, "distribution": "normal", "seed": 1}]}
    f = tmp_path / "hidden.json"
    f.write_text(__import__("json").dumps(stale), encoding="utf-8")
    spec_dir = ROOT / "specs" / "moe-grouped-gemm-gpu"
    with pytest.raises(ValueError, match="gen-hidden"):
        _check_hidden_within_cap(spec_dir, f, "t4", PROTO)
    task = load_task(spec_dir)
    with pytest.raises(ValueError, match="predates the current cap"):
        verify_submission(task, ROOT / "specs/moe-grouped-gemm-gpu/kernel_stub.py", PROTO,
                          VerifyConfig(device_id="t4", mode="cpu-gates", hidden=stale))


def test_a_freshly_generated_moe_hidden_set_respects_the_cap_by_construction():
    from servekernel.shapes.sampler import over_cap_cases
    spec = load_spec(ROOT / "specs" / "moe-grouped-gemm-gpu")
    doc = build_hidden(spec, get_operator(spec.operator), "ab" * 16, None, dtype="fp16",
                       max_case_bytes=PROTO.get("correctness.max_case_bytes"))
    assert doc["correctness"] and not over_cap_cases(spec, doc, "fp16", PROTO.get("correctness.max_case_bytes"))
