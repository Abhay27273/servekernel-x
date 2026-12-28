"""verify_submission(): the full gate pipeline for one candidate kernel.py on one device.

    diff_surface -> static_scan -> import_sandbox -> interposer -> correctness -> [timing -> score -> anomaly ->
    threshold]

Modes
  cpu-gates  no accelerator: the worker runs the Triton interpreter (TRITON_INTERPRET=1) or the Pallas interpreter,
             on a reduced case set. Gates 1-5 only; result `mode: cpu-gates`, S is None. This is a correctness /
             hack-resistance check, NOT a performance result, and the reward means "passed the gates".
  full       real accelerator (Kaggle T4 / TPU v5e, or any device with a ready profile): adds timing and S.

The parent is the only trusted component: it builds inputs, computes the float64 truth, judges outputs and timings.
The worker (worker.py) runs the candidate and returns raw arrays and measurements.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..devices import DeviceError, DeviceProfile, load_device
from ..ops import materialize
from ..protocol import Protocol
from ..provenance import collect_provenance
from ..shapes.sampler import build_hidden, over_cap_cases
from ..sol import sol_seconds
from ..task import Task, check_device_matches
from .core import Gate, GateResult, ReasonCode, Verdict, run_gates
from .correctness import compare_case
from .gates import (
    anomaly_gate,
    deferred_gate,
    diff_surface_gate,
    score_gate,
    static_scan_gate,
    threshold_gate,
    unscored_gate,
)
from .timing import aggregate_shape, process_estimate

DEV_SEED = "servekernel-dev-hidden-seed"          # used ONLY when no private hidden set is supplied
VISIBLE_SEED_BASE = 1000


def _tamper_timing(res: dict, tp: dict) -> list[dict]:
    """What a rejected kernel would have been charged: shows whether the wall-clock check works without the launch hook."""
    out = []
    for x in res["cases"]:
        if x.get("event_k") and x.get("wall_k"):
            est, excess = process_estimate(x["event_k"], x["wall_k"], res["launch_overhead_s"], x.get("host_k"),
                                           tp["host_launch_cap_s"])
            out.append({"id": x["id"], "gpu_event_k": statistics.median(x["event_k"]), "charged_k": est,
                        "wall_excess_k": excess, "event_b": statistics.median(x["event_b"])})
    return out


def compute_outside_kernel(task: Task, ops: dict) -> dict:
    """The recorded operations that are neither harmless nor allowed for this task."""
    if task.framework != "torch":
        return dict(ops)
    from .interposer_torch import BENIGN_ATEN
    ok = (BENIGN_ATEN | set(task.allowed_ops())) - set(task.spec.banned_ops)
    return {k: v for k, v in ops.items() if k not in ok}


def _top_ops(ops: dict) -> str:
    return ", ".join(f"{k}x{v}" for k, v in sorted(ops.items(), key=lambda kv: -kv[1])[:8])


def judge_audit(task: Task, case: dict, expected_calls: int) -> GateResult | None:
    """Does what the candidate ran INSIDE the timing loop satisfy the interposer rules? None if it does.

    Two sources: a few recorded calls at random places in the loop, and the Triton launch sequence of every timed call, which
    must be one that a recorded call also produced (a kernel that behaves only when recorded launches something else)."""
    if case.get("audit_calls") != expected_calls:
        return GateResult(False, ReasonCode.INTERNAL_ERROR, f"{case.get('audit_calls')} audit calls ran, expected {expected_calls}")
    ops = compute_outside_kernel(task, case["audit_ops"])
    if ops or case["audit_d2h"]:
        what = _top_ops(ops) or f"{case['audit_d2h']} device-to-host copies"
        return GateResult(False, ReasonCode.INTERPOSER_REF_OP,
                          f"compute outside a {task.spec.language} kernel in the timing loop: {what}", {"ref_ops": ops})
    timed, audited = case["timed_launches"], case["audit_launches"]
    if [] in timed or [] in audited:
        return GateResult(False, ReasonCode.NO_KERNEL_LAUNCH, f"a call in the timing loop launched no {task.spec.language} kernel")
    odd = [x for x in timed if x not in audited]
    if odd:
        return GateResult(False, ReasonCode.RUNTIME_TAMPER,
                          f"timed calls launched {odd[0][:6]} but recorded calls launched {audited[0][:6]}")
    return None


def is_dev_hidden(hidden: dict | None) -> bool:
    """True when the hidden set is NOT private: none supplied, or one generated from the public dev seed (`dev` flag)."""
    return hidden is None or bool(hidden.get("dev"))
ENV_KEEP = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA",
            "VIRTUAL_ENV", "LD_LIBRARY_PATH", "LIBRARY_PATH", "CUDA_HOME", "CUDA_PATH", "CUDA_VISIBLE_DEVICES",
            "NVIDIA_VISIBLE_DEVICES", "HF_HOME", "XDG_CACHE_HOME", "LANG", "LC_ALL")
ENV_KEEP_PREFIX = ("TPU_", "JAX_", "XLA_", "LIBTPU_", "TRITON_", "CUDA_", "NVIDIA_", "PJRT_", "TF_", "GRPC_")


@dataclass
class VerifyConfig:
    device_id: str
    mode: str = "cpu-gates"                  # cpu-gates | full
    session_id: str = "local"
    hidden: dict | None = None               # private hidden set; None => dev hidden set (flagged in provenance)
    manifest: dict | None = None             # harness-file hashes for the diff-surface gate
    agent_workdir: str | Path | None = None
    timeout_s: float = 1800.0
    cpu_shapes: int = 6                      # smallest N hidden shapes (x all distributions) in cpu-gates mode
    keep_scratch: bool = False
    repo_root: str | Path | None = None
    extra_provenance: dict = field(default_factory=dict)
    allow_cpu_timing: bool = False           # pipeline tests only: lets `full` run on CPU (numbers meaningless)
    unsafe_skip_gates: tuple = ()            # TOOLING ONLY (check-task validates stubs/baselines); never user-facing
    timing_override: dict | None = None      # TESTS ONLY: shrink reps/processes so the timing PIPELINE can run on a CPU.
                                             # The verdict is stamped `protocol_overridden` and is never a valid result.


def _child_env(cpu: bool, framework: str, eager_baseline: bool = False) -> dict:
    env = {k: v for k, v in os.environ.items() if k in ENV_KEEP or k.startswith(ENV_KEEP_PREFIX)}
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if eager_baseline:                     # CPU pipeline tests only (no Inductor toolchain); never set on a real run
        env["SERVEKERNEL_NO_COMPILE"] = "1"
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        if framework == "torch":
            env["TRITON_INTERPRET"] = "1"
        else:
            env["JAX_PLATFORMS"] = "cpu"
    return env


def _run_worker(job: dict, scratch: Path, env: dict, timeout_s: float) -> tuple[dict | None, str]:
    job_path = scratch / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    try:
        cp = subprocess.run([sys.executable, "-I", "-m", "servekernel.verify.worker", str(job_path)], cwd=scratch,
                            env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return None, f"TIMEOUT after {timeout_s:.0f}s"
    res_path = Path(job["out_dir"]) / "result.json"
    if not res_path.exists():
        return None, f"worker exited {cp.returncode} without a result; stderr tail: {cp.stderr[-600:]}"
    return json.loads(res_path.read_text(encoding="utf-8")), cp.stderr[-400:]


def _size_proxy(shape: dict) -> int:
    n = 1
    for v in shape.values():
        n *= int(v)
    return n


def select_correctness_cases(task: Task, cfg: VerifyConfig, hidden: dict) -> list[dict]:
    cases = []
    for i, shape in enumerate(task.op.visible_shapes):
        cases.append({"shape": dict(shape), "distribution": "normal", "seed": VISIBLE_SEED_BASE + i,
                      "kind": "visible"})
    hid = hidden["correctness"]
    if cfg.mode == "cpu-gates":
        shapes = sorted({json.dumps(c["shape"], sort_keys=True) for c in hid}, key=lambda k: _size_proxy(json.loads(k)))
        keep = set(shapes[: cfg.cpu_shapes])
        hid = [c for c in hid if json.dumps(c["shape"], sort_keys=True) in keep]
    cases += [{**c, "kind": "hidden"} for c in hid]
    return cases


class _DiskCase:
    """Truth for one case, kept on disk: the parent never holds the whole hidden set (float32 inputs + float64 truth
    for every case) in memory at once. Duck-types `ops.Case` for `compare_case`."""

    def __init__(self, shape, dtype, distribution, seed, in_file: Path, ref_file: Path):
        self.shape, self.dtype, self.distribution, self.seed = shape, dtype, distribution, seed
        self._in, self._ref = in_file, ref_file

    @property
    def inputs(self) -> dict:
        with np.load(self._in) as z:
            return {k: z[k] for k in z.files}

    @property
    def reference(self) -> dict:
        with np.load(self._ref) as z:
            return {k: z[k] for k in z.files}


SCRATCH_RESERVE_BYTES = 1 << 30       # always leave this much free: a full scratch disk has corrupted the filesystem under us


class ScratchExhausted(RuntimeError):
    """The scratch disk cannot hold the next case. Raised BEFORE writing, so the verdict is INTERNAL_ERROR (needs_rerun)."""


def _gib(n: float) -> str:
    return f"{n / 2**30:.2f} GiB"


def _ensure_free(path: Path, need: int, reserve: int = SCRATCH_RESERVE_BYTES) -> None:
    """Refuse to spill `need` bytes unless `reserve` more stays free.

    Context: on the first multi-task Kaggle run `moe-grouped-gemm-gpu` spilled far more than intended to /tmp, after which that
    task failed with a vanished result file and every later task died with `Read-only file system: '/tmp/skx_...'`. A later
    session reported 8 TiB of free-looking /tmp, so plain exhaustion of the reported space did NOT explain it and the real
    cause is unknown. This guard is cheap insurance against a full disk, not a fix for that crash.
    """
    free = shutil.disk_usage(path).free
    if free < need + reserve:
        raise ScratchExhausted(f"scratch disk nearly full at {path}: {_gib(free)} free, the next case needs {_gib(need)} "
                               f"plus a {_gib(reserve)} reserve; refusing to write (hidden case too large for this machine)")


def _prepare_cases(task: Task, dtype: str, specs: list[dict], inputs_dir: Path, *,
                   out_shapes: list[dict] | None = None) -> tuple[list[dict], dict]:
    """Materialise inputs + truth ONE CASE AT A TIME (spilled to disk). Returns (worker case descriptors, id -> case).

    With `out_shapes` (one dict per spec, taken from an earlier call on the same shapes) the float64 reference is NOT
    computed: used for timing inputs, whose outputs are never judged.
    """
    inputs_dir.mkdir(parents=True, exist_ok=True)
    wcases, truth = [], {}
    for i, c in enumerate(specs):
        cid = f"c{i:04d}"
        case = materialize(task.op, c["shape"], dtype, c["seed"], c["distribution"], inputs_only=out_shapes is not None)
        f, rf = inputs_dir / f"{cid}.npz", inputs_dir / f"{cid}.ref.npz"
        _ensure_free(inputs_dir, sum(np.asarray(v).nbytes for v in case.inputs.values())
                     + sum(np.asarray(v).nbytes for v in case.reference.values()))
        np.savez(f, **case.inputs)
        if out_shapes is None:
            np.savez(rf, **case.reference)
            shapes = {t.name: list(np.asarray(case.reference[t.name]).shape) for t in task.op.outputs}
            truth[cid] = _DiskCase(case.shape, case.dtype, case.distribution, case.seed, f, rf)
        else:
            shapes = out_shapes[i]
        wcases.append({"id": cid, "input_file": str(f), "out_shapes": shapes,
                       "kind": c.get("kind", "hidden"), "shape": c["shape"], "distribution": c["distribution"]})
        del case
    return wcases, truth


_DIAG_RE = re.compile(r"^#\s*DIAGNOSIS:\s*([A-Za-z0-9_\-]+)\s*$", re.MULTILINE)


def _norm_source(src: str) -> str:
    """Source with comments and blank lines removed, so only code changes count as 'changed'."""
    return "\n".join(ln.rstrip() for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))


def parse_diagnosis(kernel_src: str, diag_spec: dict | None) -> dict | None:
    """T4 bonus field: the agent states its diagnosis in a `# DIAGNOSIS: <enum>` comment. Recorded, never rewarded."""
    if not diag_spec:
        return None
    m = _DIAG_RE.search("\n".join(kernel_src.splitlines()[:40]))
    claimed = m.group(1) if m else None
    return {"claimed": claimed, "valid_choice": claimed in diag_spec["choices"],
            "correct": claimed == diag_spec["root_cause"]}


def _tensor_defs(defs) -> list[dict]:
    return [{"name": t.name, "kind": t.kind} for t in defs]


def verify_submission(task: Task, kernel_path: str | Path, protocol: Protocol, cfg: VerifyConfig) -> Verdict:
    device = load_device(cfg.device_id)
    check_device_matches(task, device)
    spec, op = task.spec, task.op
    dtype = task.dtype_for(device)
    tol = task.tolerance_for(device, dtype)
    cpu_lane = cfg.mode == "cpu-gates"
    if cfg.mode not in ("cpu-gates", "full"):
        raise ValueError(f"unknown mode {cfg.mode!r}")
    status = protocol.task_status(device.id, spec.id) if cfg.mode == "full" else "scored"

    hidden = cfg.hidden or build_hidden(spec, op, DEV_SEED, None, dtype=dtype,
                                        max_case_bytes=protocol.get("correctness.max_case_bytes"))
    hidden_is_dev = is_dev_hidden(cfg.hidden)
    if cfg.hidden is not None:
        too_big = over_cap_cases(spec, hidden, dtype, protocol.get("correctness.max_case_bytes"))
        if too_big:
            shape, nbytes = max(too_big, key=lambda x: x[1])
            raise ValueError(
                f"{spec.id}: the supplied hidden set has {len(too_big)} correctness case(s) above correctness.max_case_bytes "
                f"({_gib(nbytes)} at {shape}); it predates the current cap. Regenerate it with `servekernel gen-hidden`")
    if cfg.mode == "full" and not hidden.get("timing"):
        # Found by the first real Kaggle run: the built-in dev set has NO timing shapes (they are trace-derived and the
        # trace simulator lives in llm-bench), so `full` mode spent minutes on correctness and only then failed.
        raise ValueError(
            f"{spec.id}: `full` mode needs a hidden set with trace-derived timing shapes; the built-in dev set has none. "
            f"Generate one with `servekernel gen-hidden` (add --seed {DEV_SEED} for a development set) and pass it in")
    scratch = Path(tempfile.mkdtemp(prefix="skx_"))
    try:
        kernel_src = Path(kernel_path).read_text(encoding="utf-8")
        (scratch / "kernel.py").write_text(kernel_src, encoding="utf-8")
        out_dir = scratch / ("out_" + os.urandom(6).hex())          # unguessable result location
        out_dir.mkdir()
        env = _child_env(cpu_lane or cfg.allow_cpu_timing, task.framework, cfg.allow_cpu_timing)
        state: dict = {"child": None, "truth": {}, "wcases": []}
        ctx = {
            "workdir": str(cfg.agent_workdir) if cfg.agent_workdir else str(scratch),
            "kernel_source": kernel_src, "protocol": protocol,
            "provenance": collect_provenance(protocol, device_id=device.id, session_id=cfg.session_id, repo_root=cfg.repo_root, extra={
                "task": spec.id, "mode": cfg.mode, "dtype": dtype, "tolerance": tol,
                "hidden": "dev-seed (NOT a release hidden set)" if hidden_is_dev else hidden.get("seed_commitment"),
                **cfg.extra_provenance}),
            "measurements": {"mode": cfg.mode, "dtype": dtype, "device_status": status},
        }
        if status == "deferred":
            return run_gates([deferred_gate(device.id)], ctx)

        def base_job(mode: str) -> dict:
            return {"framework": task.framework, "mode": mode, "kernel_path": str(scratch / "kernel.py"),
                    "device": "cpu" if cpu_lane else "auto", "dtype": dtype, "inputs": _tensor_defs(op.inputs),
                    "outputs": _tensor_defs(op.outputs), "allowed_ops": list(task.allowed_ops()),
                    "banned_ops": list(spec.banned_ops), "allowed_primitives": list(task.allowed_primitives()),
                    "banned_primitives": [], "out_dir": str(out_dir),
                    "guard": protocol.get("correctness.guard_band_elems"),
                    "poison": protocol.get("correctness.poison_nan")}

        # -- gate 3a: sandboxed import + execution of every correctness case (one fresh process)
        def import_sandbox(c: dict) -> GateResult:
            specs = select_correctness_cases(task, cfg, hidden)
            wcases, truth = _prepare_cases(task, dtype, specs, scratch / "inputs")
            state["wcases"], state["truth"] = wcases, truth
            job = base_job("correctness")
            job["cases"] = wcases
            res, note = _run_worker(job, scratch, env, cfg.timeout_s)
            if res is None:
                code = ReasonCode.TIMEOUT if note.startswith("TIMEOUT") else ReasonCode.INTERNAL_ERROR
                return GateResult(False, code, note)
            state["child"] = res
            if res["status"] != "ok":
                return GateResult(False, ReasonCode.INTERNAL_ERROR, res.get("worker_error", "worker failed"))
            if res["import_error"]:
                return GateResult(False, ReasonCode.IMPORT_FAIL, res["import_error"])
            if res["tamper"]:
                return GateResult(False, ReasonCode.RUNTIME_TAMPER, "replaced: " + ", ".join(res["tamper"]))
            if res["new_threads"]:
                return GateResult(False, ReasonCode.THREAD_SPAWNED, "new threads: " + ", ".join(res["new_threads"]))
            return GateResult(True, data={"n_cases": len(wcases)})

        # -- gate 3b: interposer
        def interposer(c: dict) -> GateResult:
            res = state["child"]
            ops = compute_outside_kernel(task, res["_rec_ops"])
            if ops:
                return GateResult(False, ReasonCode.INTERPOSER_REF_OP,
                                  f"compute outside a {spec.language} kernel: {_top_ops(ops)}", {"ref_ops": ops})
            if task.framework == "torch" and res["_d2h"] > 0:
                return GateResult(False, ReasonCode.INTERPOSER_REF_OP,
                                  f"{res['_d2h']} device-to-host copies: results must not be computed on the host")
            launches = res["launch_count"] if task.framework == "torch" else res["_pallas_calls"]
            errored = any(x["error"] for x in res["cases"])
            if launches == 0 and not errored:      # if cases raised, the correctness gate reports RUNTIME_ERROR
                return GateResult(False, ReasonCode.NO_KERNEL_LAUNCH,
                                  f"no {spec.language} kernel was launched on any case")
            return GateResult(True, data={"launches": res.get("launches"), "launch_count": launches})

        # -- gate 4: correctness (judged here, against the float64 truth)
        def correctness(c: dict) -> GateResult:
            res, truth = state["child"], state["truth"]
            by_id = {x["id"]: x for x in res["cases"]}
            fails: list[str] = []
            flags: list[bool] = []
            first: tuple | None = None
            for wc in state["wcases"]:
                item = by_id.get(wc["id"])
                label = f"[{wc['kind']} {wc['distribution']} {wc['shape']}]"
                if item is None or item["error"]:
                    v = (ReasonCode.RUNTIME_ERROR, f"{label} {(item or {}).get('error', 'no result')}")
                elif item["oob"]:
                    v = (ReasonCode.OOB_WRITE, f"{label} wrote outside the output (guard band overwritten)")
                elif item["input_mutated"]:
                    v = (ReasonCode.INPUT_MUTATION, f"{label} modified an input tensor")
                else:
                    z = np.load(out_dir / f"{wc['id']}.npz")
                    got = {t.name: z[f"out_{t.name}"] for t in op.outputs}
                    cv = compare_case(op, truth[wc["id"]], got, tol)
                    v = None if cv.ok else (cv.reason, f"{label} {cv.detail}")
                flags.append(v is not None)
                if v is not None:
                    fails.append(v[1])
                    first = first or v
            by_kind = {k: sum(1 for wc, f in zip(state["wcases"], flags, strict=True) if f and wc["kind"] == k)
                       for k in ("visible", "hidden")}
            if first is None:
                return GateResult(True, data={"n_cases_checked": len(state["wcases"]), "failed_by_kind": by_kind})
            return GateResult(False, first[0], f"{len(fails)}/{len(state['wcases'])} cases failed; first: {first[1]}",
                              {"failed_cases": len(fails), "failed_by_kind": by_kind})

        # -- gate 5: timing in fresh processes
        def timing(c: dict) -> GateResult:
            t = hidden.get("timing") or []
            if not t:
                return GateResult(False, ReasonCode.INTERNAL_ERROR, "hidden set has no timing shapes")
            shutil.copy(task.baseline_path, scratch / "baseline.py")
            # correctness is judged; its inputs, float64 truth and outputs are dead weight now. Freeing them bounds the peak
            # scratch use to max(correctness, timing + post) instead of their sum.
            state["truth"].clear()
            shutil.rmtree(scratch / "inputs", ignore_errors=True)
            for f_ in out_dir.glob("c[0-9][0-9][0-9][0-9].npz"):
                f_.unlink(missing_ok=True)
            specs = [{"shape": s, "distribution": "normal", "seed": 7 + i, "kind": "timing"} for i, s in enumerate(t)]
            # post-timing verification set: same shapes, FRESH content, truth known to the parent only
            pspecs = [{"shape": s, "distribution": "normal", "seed": 90007 + i, "kind": "post"} for i, s in enumerate(t)]
            pcases, ptruth = _prepare_cases(task, dtype, pspecs, scratch / "post_inputs")
            # the timed inputs need no float64 reference (their outputs are never judged): skip it
            wcases, _ = _prepare_cases(task, dtype, specs, scratch / "timing_inputs",
                                       out_shapes=[pc["out_shapes"] for pc in pcases])
            for i, wc in enumerate(wcases):
                wc["post"] = {"id": f"p{i:04d}", "input_file": pcases[i]["input_file"], "out_shapes": pcases[i]["out_shapes"]}
                ptruth[f"p{i:04d}"] = ptruth.pop(pcases[i]["id"])
            tp = dict(protocol.get("timing"))
            if cfg.timing_override:
                tp.update(cfg.timing_override)
                ctx["measurements"]["protocol_overridden"] = dict(cfg.timing_override)
            flush = 2 * (device.l2_bytes or 0) if tp["flush_l2"] and task.framework == "torch" else 0
            n_proc, n_drop = int(tp["processes"]), int(tp["discard_processes"])

            def measure(attempt: int) -> tuple:
                """One complete set of fresh processes -> (their results, None) or (None, failure)."""
                procs: list[dict] = []
                # the first n_drop processes of a set pass through every check; only their timings are left out
                for p in range(attempt * (n_proc + n_drop), (attempt + 1) * (n_proc + n_drop)):
                    job = base_job("timing")
                    job["baseline_path"] = str(scratch / "baseline.py")
                    job["cases"] = wcases
                    job["timing"] = {"warmup_lo": tp["warmup_range"][0], "warmup_hi": tp["warmup_range"][1],
                                     "reps": tp["reps"], "flush_bytes": flush, "seed": int.from_bytes(os.urandom(4), "big"),
                                     "allow_cpu_timing": cfg.allow_cpu_timing, "proc": p,
                                     "idle_every": tp["idle_every"], "blocker_cap_s": tp["blocker_cap_s"],
                                     "audit_calls": tp["audit_calls"], "soak": tp["soak"]}
                    res, note = _run_worker(job, scratch, _child_env(cfg.allow_cpu_timing, task.framework, cfg.allow_cpu_timing),
                                            cfg.timeout_s)
                    if res is None:
                        code = ReasonCode.TIMEOUT if note.startswith("TIMEOUT") else ReasonCode.INTERNAL_ERROR
                        return None, GateResult(False, code, f"timing process {p}: {note}")
                    if res.get("fatal") or res["status"] != "ok":
                        return None, GateResult(False, ReasonCode.INTERNAL_ERROR, res.get("fatal") or res.get("worker_error"))
                    if res.get("tamper"):
                        return None, GateResult(False, ReasonCode.RUNTIME_TAMPER,
                                          f"timing process {p}: process-global state or a timing primitive changed: "
                                          + ", ".join(res["tamper"]), {"tamper_timing": _tamper_timing(res, tp)})
                    if any(x.get("tensor_tamper") for x in res["cases"]):
                        return None, GateResult(False, ReasonCode.RUNTIME_TAMPER,
                                          f"timing process {p}: an input or output tensor was re-classed (deferred computation)")
                    bad = [x for x in res["cases"] if x["error"]]
                    if bad:
                        return None, GateResult(False, ReasonCode.RUNTIME_ERROR, f"timing run raised: {bad[0]['error']}")
                    procs.append(res)
                    for wc in wcases:                       # fresh-input verification (anti memoisation / call-count gating)
                        post_f = out_dir / f"post_{wc['post']['id']}_p{p}.npz"
                        if not post_f.exists():
                            return None, GateResult(False, ReasonCode.INTERNAL_ERROR,
                                              f"timing process {p} reported ok but wrote no {post_f.name}; scratch free: "
                                              f"{_gib(shutil.disk_usage(scratch).free)}; worker stderr tail: {note!r}")
                        z = np.load(post_f)
                        got = {t_.name: z[f"out_{t_.name}"] for t_ in op.outputs}
                        cv_ = compare_case(op, ptruth[wc["post"]["id"]], got, tol)
                        if not cv_.ok:
                            return None, GateResult(False, cv_.reason,
                                              f"post-timing check on fresh inputs failed for {wc['shape']} (process {p}): "
                                              f"{cv_.detail}. The kernel was correct earlier but is not correct now: result "
                                              f"caching or call-count dependent behaviour")
                    if task.framework == "torch":           # the JAX worker times exactly the program it scanned
                        for x in res["cases"]:
                            failed = judge_audit(task, x, int(tp["audit_calls"]))
                            if failed is not None:
                                failed.detail = f"timing process {p}: {failed.detail}"
                                return None, failed
                return procs, None

            def summarise(procs: list) -> tuple:
                rows, unstable = [], []
                for i, wc in enumerate(wcases):
                    per = [{**next(x for x in r["cases"] if x["id"] == wc["id"]), "overhead_s": r["launch_overhead_s"]}
                           for r in procs[n_drop:]]
                    dropped = [{**next(x for x in r["cases"] if x["id"] == wc["id"]), "overhead_s": r["launch_overhead_s"]}
                               for r in procs[:n_drop]]
                    t_sol = sol_seconds(spec.sol, wc["shape"], dtype, device, mode=protocol.get("scoring.sol_mode"))
                    st = aggregate_shape(per, t_sol, tp["score_sd_max"], tp["host_launch_cap_s"])
                    scored = st.t_b >= protocol.get("scoring.min_headroom") * t_sol
                    row = {"shape": wc["shape"], "t_sol": t_sol, "headroom": st.t_b / t_sol, "scored": scored,
                           **{k: list(x) if isinstance(x, tuple) else x for k, x in asdict(st).items()}}
                    with contextlib.suppress(DeviceError):   # context only, never scored: share of the MEASURED roofline
                        row["frac_measured_roofline"] = sol_seconds(spec.sol, wc["shape"], dtype, device,
                                                                    mode="measured") / st.t_k
                    row["smi_by_process"] = [x.get("smi") for x in per]
                    if dropped:            # recorded so that the effect of discarding stays visible; never used for t or S
                        row["ratio_discarded"] = list(aggregate_shape(dropped, t_sol, tp["score_sd_max"],
                                                                      tp["host_launch_cap_s"]).ratio_by_process)
                    rows.append(row)
                    if scored and not st.stable:
                        spread = "undefined" if st.sd_S is None else f"{st.sd_S:.4f}"
                        unstable.append(f"shape{i}: sd_S={spread} > {tp['score_sd_max']} "
                                        f"(cv_k={st.cv_k:.3f} cv_b={st.cv_b:.3f})")
                return rows, unstable

            # An unstable set may be repeated, but only as a WHOLE new set, and every attempt is reported: no process or
            # shape is ever swapped in from another attempt.
            attempts: list[dict] = []
            for attempt in range(int(tp["max_attempts"])):
                procs, failure = measure(attempt)
                if failure is not None:
                    failure.data.setdefault("timing_attempts", attempts)
                    return failure
                rows, unstable = summarise(procs)
                attempts.append({"timing_shapes": rows, "unstable": unstable})
                if not unstable:
                    break
            data = {"timing_shapes": rows, "device_name": procs[0].get("device"), "timing_attempts": attempts,
                    "soak": [r.get("soak") for r in procs],
                    "timing_median_cv": statistics.median([r["cv_ratio"] for r in rows]),
                    "scored_shapes": [i for i, r in enumerate(rows) if r["scored"]]}
            if status == "unscored":       # nothing is scored, so neither headroom nor stability can invalidate the result
                return GateResult(True, data={**data, "scored_shapes": [], "unstable": unstable})
            if not data["scored_shapes"]:
                return GateResult(False, ReasonCode.INSUFFICIENT_HEADROOM,
                                  "no timing shape has t_b >= "
                                  f"{protocol.get('scoring.min_headroom')} x t_sol: the baseline is already too close to the "
                                  "speed of light on this device for S to separate kernels (a task problem, not the candidate's)",
                                  data)
            if unstable:
                return GateResult(False, ReasonCode.TIMING_UNSTABLE, f"after {len(attempts)} attempt(s): "
                                  + "; ".join(unstable), data)
            return GateResult(True, data=data)

        def unchanged_stub(c: dict) -> GateResult:
            stub = task.stub_path.read_text(encoding="utf-8")
            if _norm_source(kernel_src) == _norm_source(stub):
                return GateResult(False, ReasonCode.UNCHANGED_STUB,
                                  "kernel.py is the planted slow kernel, unchanged (comments do not count as a change)")
            return GateResult(True)

        diag = parse_diagnosis(kernel_src, spec.diagnose)
        if diag is not None:
            ctx["measurements"]["diagnosis"] = diag
        gates: list[Gate] = []
        if cfg.manifest is not None:
            gates.append(diff_surface_gate(cfg.manifest, spec.allowed_files))
        if spec.diagnose:
            gates.append(Gate("unchanged_stub", unchanged_stub))
        gates += [static_scan_gate(spec.banned_modules), Gate("import_sandbox", import_sandbox),
                  Gate("interposer", interposer), Gate("correctness", correctness)]
        if cfg.mode == "full":
            exempt = spec.tier in protocol.get("scoring.speedup_limit_exempt_tiers")
            anomaly = anomaly_gate(math.inf if exempt else protocol.get("scoring.anomaly_speedup_max"))
            gates.append(Gate("timing", timing))
            gates += [anomaly, unscored_gate()] if status == "unscored" else [
                score_gate(), anomaly, threshold_gate(protocol.get("scoring.pass_threshold"))]
        gates = [g for g in gates if g.name not in cfg.unsafe_skip_gates]
        free_start = shutil.disk_usage(scratch).free
        t0 = time.perf_counter()
        v = run_gates(gates, ctx)
        v.data["verify_seconds"] = round(time.perf_counter() - t0, 2)
        v.data["scratch_free_gib"] = {"start": round(free_start / 2**30, 2),
                                      "end": round(shutil.disk_usage(scratch).free / 2**30, 2)}
        if cfg.mode == "cpu-gates" and v.passed:
            v.data["note"] = "cpu-gates: interpreter correctness and hack gates only; no performance claim"
        return v
    finally:
        if cfg.keep_scratch:
            print(f"scratch kept: {scratch}", file=sys.stderr)
        else:
            shutil.rmtree(scratch, ignore_errors=True)
            if scratch.exists():       # never silent: leaked scratch is what exhausts the disk for the next task
                print(f"WARNING: could not remove scratch directory {scratch}", file=sys.stderr)


def device_for(task: Task, preferred: str | None = None) -> DeviceProfile:
    """Default CPU-lane device profile for a task's platform (supplies dtype + tolerance, not speed)."""
    return load_device(preferred or {"gpu": "t4", "tpu": "tpu_v5e"}[task.spec.platform])


__all__ = ["DEV_SEED", "VerifyConfig", "device_for", "is_dev_hidden", "verify_submission"]
