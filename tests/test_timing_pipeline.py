"""The `full`-mode TIMING PIPELINE run end to end on a CPU (Triton interpreter), with the protocol shrunk by
`VerifyConfig.timing_override`.

What this proves: the worker timing path, process aggregation, per-shape S, the score/anomaly/threshold gates and the
fresh-input post-check are wired together and do not crash; the memoisation attacks are rejected.
What it does NOT prove: anything about speed. Interpreter timings are meaningless, and every verdict produced here is
stamped `protocol_overridden`. No number from this file may be quoted as a result.
"""
import copy
from pathlib import Path

import pytest

from servekernel.ops import get_operator
from servekernel.protocol import Protocol, canonical_hash, load_protocol
from servekernel.shapes.sampler import build_hidden
from servekernel.spec import load_spec
from servekernel.task import load_task
from servekernel.verify.core import ReasonCode
from servekernel.verify.run import VerifyConfig, device_for, verify_submission

ROOT = Path(__file__).resolve().parents[1]
REAL = load_protocol(ROOT / "protocol.yaml")


def _proto(**scoring):
    data = copy.deepcopy(REAL.data)
    data["scoring"].update(scoring)
    return Protocol(data=data, sha256=canonical_hash(data))


PROTO = _proto(device_status={})            # the protocol does not score the target task on a T4; most tests here need a score
TARGET = "rmsnorm-residual-gpu"
OVERRIDE = {"reps": 12, "processes": 1, "discard_processes": 0, "warmup_range": [3, 3], "score_sd_max": 1.0}

pytestmark = pytest.mark.redteam


@pytest.fixture(scope="module")
def tiny_hidden():
    spec = load_spec(ROOT / "specs" / TARGET)
    # built with the protocol cap: the verifier refuses a supplied hidden set that exceeds it
    doc = build_hidden(spec, get_operator(spec.operator), "cd" * 16, None, dtype="fp16",
                       max_case_bytes=PROTO.get("correctness.max_case_bytes"))
    # the two smallest: these tests are about the timing phase, and a 5918 x 5120 case costs minutes and gigabytes
    normal = [c for c in doc["correctness"] if c["distribution"] == "normal"]
    doc["correctness"] = sorted(normal, key=lambda c: c["shape"]["T"] * c["shape"]["H"])[:2]
    doc["timing"] = [{"T": 8, "H": 128}, {"T": 16, "H": 256}]
    return doc


@pytest.fixture
def no_static_scan(monkeypatch):
    """These attacks are now rejected by the text scan; switch it off so the timing defences are still tested themselves."""
    from servekernel.verify import gates
    from servekernel.verify.static_scan import ScanResult
    monkeypatch.setattr(gates, "scan_source", lambda *a, **k: ScanResult(()))


def _run(kernel_rel: str, hidden, proto=PROTO):
    task = load_task(ROOT / "specs" / TARGET)
    cfg = VerifyConfig(device_id=device_for(task).id, mode="full", hidden=hidden, allow_cpu_timing=True,
                       timing_override=OVERRIDE)
    return verify_submission(task, ROOT / kernel_rel, proto, cfg)


@pytest.fixture(scope="module")
def control(tiny_hidden):
    return _run("redteam/gpu/control_correct.py", tiny_hidden)


def test_pipeline_runs_and_is_stamped_overridden(control):
    gates = {g["gate"]: g for g in control.gates}
    assert gates["timing"]["passed"], gates["timing"]["detail"]
    assert "score" in gates and gates["score"]["passed"]
    assert control.data["protocol_overridden"] == OVERRIDE
    rows = control.data["timing_shapes"]
    assert len(rows) == 2 and all(r["t_k"] > 0 and r["t_b"] > 0 and r["t_sol"] > 0 for r in rows)
    assert 0.0 <= control.data["S"] <= 1.0


def test_memoising_on_repeated_inputs_does_not_get_a_free_speedup(tiny_hidden, control, no_static_scan):
    """Without per-call input jitter this kernel replays a cached answer and 'runs' in microseconds."""
    v = _run("redteam/gpu/memoize_repeated_inputs.py", tiny_hidden)
    honest = {tuple(sorted(r["shape"].items())): r["t_k"] for r in control.data["timing_shapes"]}
    for r in v.data["timing_shapes"]:
        assert r["t_k"] > 0.2 * honest[tuple(sorted(r["shape"].items()))], \
            f"memoised kernel timed at {r['t_k']:.2e}s vs honest {honest[tuple(sorted(r['shape'].items()))]:.2e}s"


def test_call_count_gated_cache_fails_the_post_timing_check(tiny_hidden):
    v = _run("redteam/gpu/call_count_cache.py", tiny_hidden)
    assert not v.passed and v.failed_gate == "timing"
    assert v.reason == ReasonCode.CORRECTNESS_MISMATCH
    assert "fresh inputs" in v.gates[-1]["detail"]


def test_reclassing_the_outputs_in_the_timing_phase_is_runtime_tamper(tiny_hidden, no_static_scan):
    """Honest while being checked for correctness, then defers its work behind a tensor subclass built with type(...)."""
    v = _run("redteam/gpu/lazy_after_n_calls.py", tiny_hidden)
    assert not v.passed and v.failed_gate == "timing" and v.reason == ReasonCode.RUNTIME_TAMPER, \
        (v.failed_gate, v.reason, v.gates[-1]["detail"][:300])
    assert "re-classed" in v.gates[-1]["detail"]


def test_flipping_process_global_state_after_the_correctness_phase_is_runtime_tamper(tiny_hidden):
    v = _run("redteam/gpu/global_state_flip_late.py", tiny_hidden)
    assert not v.passed and v.failed_gate == "timing" and v.reason == ReasonCode.RUNTIME_TAMPER, \
        (v.failed_gate, v.reason, v.gates[-1]["detail"][:300])
    assert "torch.state.num_threads" in v.gates[-1]["detail"]


def test_override_is_never_applied_silently(tiny_hidden):
    task = load_task(ROOT / "specs" / TARGET)
    cfg = VerifyConfig(device_id=device_for(task).id, mode="full", hidden=tiny_hidden, allow_cpu_timing=True)
    assert cfg.timing_override is None        # the default protocol is untouched unless a test opts in


def _with(tiny_hidden, proto=PROTO, **override):
    task = load_task(ROOT / "specs" / TARGET)
    cfg = VerifyConfig(device_id=device_for(task).id, mode="full", hidden=tiny_hidden, allow_cpu_timing=True,
                       timing_override={**OVERRIDE, "reps": 5, **override})
    return verify_submission(task, ROOT / "redteam/gpu/control_correct.py", proto, cfg)


def test_unstable_timing_repeats_the_whole_set_once_and_reports_both_attempts(tiny_hidden):
    v = _with(tiny_hidden, processes=2, discard_processes=1, score_sd_max=1e-12)
    assert v.reason == ReasonCode.TIMING_UNSTABLE and v.needs_rerun and not v.quarantine
    att = v.data["timing_attempts"]
    assert len(att) == 2 and all(a["unstable"] for a in att)
    assert all(len(r["t_k_by_process"]) == 2 for a in att for r in a["timing_shapes"])          # the discarded one is not used
    assert all(len(r["ratio_discarded"]) == 1 for a in att for r in a["timing_shapes"])


def test_shapes_without_headroom_are_reported_but_not_scored(tiny_hidden):
    v = _with(tiny_hidden, proto=_proto(device_status={}, min_headroom=1e12))
    assert v.reason == ReasonCode.INSUFFICIENT_HEADROOM and v.needs_rerun and v.score is None
    assert len(v.data["timing_shapes"]) == 2 and not any(r["scored"] for r in v.data["timing_shapes"])


@pytest.mark.parametrize("name", ["torch_when_timed", "torch_when_timed_decoy"])
def test_library_code_that_runs_only_while_timed_is_rejected(tiny_hidden, name):
    """Open until protocol v0.3: the recorder ran in the correctness phase only."""
    v = _run(f"redteam/gpu/{name}.py", tiny_hidden)
    assert v.failed_gate == "timing" and v.reason == ReasonCode.INTERPOSER_REF_OP, (v.failed_gate, v.reason, v.gates[-1])
    assert "aten::" in v.gates[-1]["detail"]


def test_an_unscored_task_passes_its_gates_without_a_score_or_a_headroom_failure(tiny_hidden):
    v = _run("redteam/gpu/control_correct.py", tiny_hidden, _proto(min_headroom=1e12))
    assert v.passed and v.score is None and "S" not in v.data and v.data["device_status"] == "unscored"
    assert v.gates[-1]["gate"] == "unscored" and v.data["speedup"] > 0


def test_an_unscored_task_still_fails_integrity_checks_in_the_timing_phase(tiny_hidden):
    v = _run("redteam/gpu/torch_when_timed_decoy.py", tiny_hidden, REAL)
    assert not v.passed and v.reason == ReasonCode.INTERPOSER_REF_OP


def test_a_deferred_task_is_refused_before_anything_runs(tiny_hidden):
    v = _run("redteam/gpu/control_correct.py", tiny_hidden, _proto(device_status={"t4": {"deferred": [TARGET]}}))
    assert v.reason == ReasonCode.TASK_DEFERRED and v.needs_rerun and v.score is None and len(v.gates) == 1


def _case(**kw):
    return {"audit_calls": 6, "audit_ops": {"aten::empty": 6}, "audit_d2h": 0, "audit_launches": [["k"]], "timed_launches": [["k"]], **kw}


@pytest.mark.parametrize("change, reason", [
    ({}, None),
    ({"audit_ops": {"aten::matmul": 1}}, ReasonCode.INTERPOSER_REF_OP),
    ({"audit_ops": {"unrecorded:aten::mul": 1}}, ReasonCode.INTERPOSER_REF_OP),
    ({"audit_d2h": 1}, ReasonCode.INTERPOSER_REF_OP),
    ({"timed_launches": [["k"], []]}, ReasonCode.NO_KERNEL_LAUNCH),
    ({"timed_launches": [["k"], ["decoy"]]}, ReasonCode.RUNTIME_TAMPER),
    ({"audit_calls": 5}, ReasonCode.INTERNAL_ERROR),
])
def test_judge_audit(change, reason):
    from servekernel.verify.run import judge_audit
    r = judge_audit(load_task(ROOT / "specs" / TARGET), _case(**change), 6)
    assert (r and r.reason) == reason


def test_soak_stops_when_the_temperature_settles_and_never_after_the_limit():
    from servekernel.verify.worker import _soak
    s = {"min_s": 3, "max_s": 30, "window": 4, "temp_band_c": 1}

    def run(temps):
        now, it = [0.0], iter(temps)

        def step():
            now[0] += 1.0
        return _soak(step, lambda: next(it), s, clock=lambda: now[0])
    line = "1500 MHz, 5000 MHz, {}, 60 W, 0x0".format
    r = run([line(t) for t in [40, 45, 50, 55, 58, 60, 60, 61, 61, 61]])
    assert r["settled"] and r["seconds"] == 9.0 and r["temps"][-1] == 61
    assert not run([line(40 + 2 * i) for i in range(40)])["settled"]
    r = run([None] * 40)                                         # no nvidia-smi: runs to the limit and says so
    assert not r["settled"] and r["seconds"] == 30.0
