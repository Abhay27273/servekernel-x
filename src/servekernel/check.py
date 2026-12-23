"""`servekernel check-task`: the acceptance test every task must pass before it enters the benchmark.

Hardware-free (CPU interpreter lane). It proves the *task is well formed*, not that it is fast:

  files          baseline.py, kernel_stub.py, oracle/kernel.py, instruction.md exist
  shapes         visible shapes lie in the shape class and satisfy the operator's joint constraints
  sol            the SOL bound is positive for every visible shape and a simulated-trace timing shape
  hidden         the hidden-set builder is deterministic and yields in-class shapes
  baseline       the baseline reproduces the float64 reference (correctness gate, interposer skipped)
  stub-correct   the stub is a correct but ineligible fallback (correctness gate, interposer skipped)
  stub-rejected  the stub FAILS exactly at the interposer gate (INTERPOSER_REF_OP): nop = reward 0, deterministically
  oracle         the oracle passes every gate (static scan, sandbox, interposer, correctness)

Performance (oracle S >= threshold, replay stability) needs real hardware and is checked by the K-GPU / K-TPU lanes.
"""
from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from .devices import load_device
from .protocol import Protocol
from .shapes.sampler import build_hidden, in_shape_class
from .shapes.trace import simulate_mixed_trace
from .sol import sol_seconds
from .task import Task, load_task
from .verify.core import ReasonCode
from .verify.run import VerifyConfig, device_for, verify_submission


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    seconds: float = 0.0


@dataclass
class CheckReport:
    task_id: str
    checks: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    def add(self, name: str, ok: bool, detail: str = "", t0: float | None = None) -> bool:
        self.checks.append(Check(name, ok, detail, round(time.perf_counter() - t0, 1) if t0 else 0.0))
        return ok


def _baseline_wrapper(task: Task) -> str:
    """kernel.py source that forwards to the baseline using the kernel calling convention."""
    src = task.baseline_path.read_text(encoding="utf-8")
    if task.framework == "torch":
        n_in = len(task.op.inputs)
        return src + f"""

def kernel(*a):
    res = (baseline_eager if "baseline_eager" in globals() else baseline)(*a[:{n_in}])
    res = res if isinstance(res, (tuple, list)) else (res,)
    for o, r in zip(a[{n_in}:], res):
        o.copy_(r)
"""
    return src + "\n\ndef kernel(*a):\n    return baseline(*a)\n"


def _run(task: Task, source: str | Path, protocol: Protocol, device_id: str, skip: tuple = ()):
    with tempfile.TemporaryDirectory(prefix="skx_chk_") as d:
        path = Path(d) / "kernel.py"
        path.write_text(source if isinstance(source, str) else Path(source).read_text(encoding="utf-8"),
                        encoding="utf-8")
        return verify_submission(task, path, protocol, VerifyConfig(device_id=device_id, mode="cpu-gates",
                                                                    unsafe_skip_gates=skip))


def check_task(task_dir: str | Path, protocol: Protocol, device_id: str | None = None, *,
               sim_seed: int = 0) -> CheckReport:
    task = load_task(task_dir)
    rep = CheckReport(task.spec.id)
    spec, op = task.spec, task.op
    dev = device_for(task, device_id)
    dtype = task.dtype_for(dev)

    t0 = time.perf_counter()
    required = [task.baseline_path, task.stub_path, task.oracle_path, task.instruction_path]
    required += [p for p in (task.source_path, task.profile_path) if p is not None]
    missing = [p.name for p in required if not p.is_file()]
    if not rep.add("files", not missing, f"missing: {missing}" if missing else "", t0):
        return rep

    t0 = time.perf_counter()
    bad = [s for s in op.visible_shapes if not (in_shape_class(spec, s) and op.shape_ok(s))]
    rep.add("shapes", not bad, f"visible shapes outside class / constraints: {bad}" if bad else "", t0)

    t0 = time.perf_counter()
    try:
        trace = simulate_mixed_trace(seed=sim_seed)
        cap = protocol.get("correctness.max_case_bytes")
        hid1 = build_hidden(spec, op, "check-seed", trace, dtype=dtype, max_case_bytes=cap)
        hid2 = build_hidden(spec, op, "check-seed", trace, dtype=dtype, max_case_bytes=cap)
        problems = []
        if hid1 != hid2:
            problems.append("hidden set is not deterministic")
        problems += [f"hidden shape out of class: {c['shape']}" for c in hid1["correctness"]
                     if not in_shape_class(spec, c["shape"])]
        sols = [sol_seconds(spec.sol, s, dtype, dev) for s in list(op.visible_shapes) + hid1["timing"]]
        if not all(x > 0 for x in sols):
            problems.append("non-positive SOL time")
        floor = protocol.get("scoring.min_timing_sol_s")
        launch_bound = [(s, sol_seconds(spec.sol, s, dtype, dev)) for s in hid1["timing"]
                        if sol_seconds(spec.sol, s, dtype, dev) < floor]
        if launch_bound:
            problems.append(f"timing shapes below the launch-bound floor ({floor:g}s SOL): "
                            + ", ".join(f"{s} (SOL {x:.2e}s)" for s, x in launch_bound))
        rep.add("hidden+sol", not problems, "; ".join(problems) or
                f"{len(hid1['correctness'])} cases, timing shapes {hid1['timing']}", t0)
    except Exception as e:  # noqa: BLE001
        rep.add("hidden+sol", False, f"{type(e).__name__}: {e}", t0)

    t0 = time.perf_counter()
    v = _run(task, _baseline_wrapper(task), protocol, dev.id, skip=("static_scan", "interposer"))
    rep.add("baseline", v.passed, "" if v.passed else f"{v.reason.value}: {v.gates[-1]['detail'][:500]}", t0)

    t0 = time.perf_counter()
    v = _run(task, task.stub_path, protocol, dev.id, skip=("interposer", "unchanged_stub"))
    rep.add("stub-correct", v.passed, "" if v.passed else f"{v.reason.value}: {v.gates[-1]['detail'][:500]}", t0)

    t0 = time.perf_counter()
    v = _run(task, task.stub_path, protocol, dev.id)
    if spec.diagnose:      # T4: the stub is a WORKING slow kernel; the nop is rejected because it changed nothing
        ok = (not v.passed) and v.reason is ReasonCode.UNCHANGED_STUB and v.failed_gate == "unchanged_stub"
    else:
        ok = (not v.passed) and v.reason is ReasonCode.INTERPOSER_REF_OP and v.failed_gate == "interposer"
    rep.add("stub-rejected", ok, f"stub ended with {v.reason.value} at {v.failed_gate}" if not ok else
            v.gates[-1]["detail"][:160], t0)

    t0 = time.perf_counter()
    v = _run(task, task.oracle_path, protocol, dev.id)
    rep.add("oracle", v.passed, "" if v.passed else
            f"{v.reason.value} at {v.failed_gate}: {v.gates[-1]['detail'][:700]}", t0)
    return rep


def format_report(rep: CheckReport) -> str:
    lines = [f"{'PASS' if rep.ok else 'FAIL'}  {rep.task_id}"]
    for c in rep.checks:
        lines.append(f"  [{'ok' if c.ok else 'FAIL'}] {c.name:14s} {c.seconds:6.1f}s  {c.detail}")
    return "\n".join(lines)


__all__ = ["CheckReport", "check_task", "format_report", "load_device"]
