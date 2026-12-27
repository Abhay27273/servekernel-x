"""Runs INSIDE a Kaggle session: check the hardware, run the jobs, write result files next to the notebook.

Order of business (never reordered, so a wrong machine can never produce a score):
  1. the bundle's protocol.yaml must hash to the value the laptop expected      -> else abort (PROTOCOL_MISMATCH)
  2. the session's accelerator must be the one the device profile needs         -> else abort, no jobs run
  3. every job runs under a fresh session id; each record is flushed as soon as it exists, so a session that hits
     its wall-clock limit still leaves the finished records behind
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from ..protocol import load_protocol
from ..scoreboard import kaggle_record
from .accelerators import accelerator_for, check_probe

JOB_SCHEMA = "servekernel.kaggle_job/1"


class HardwareMismatch(RuntimeError):
    pass


class BundleMismatch(RuntimeError):
    pass


def probe_hardware(platform: str) -> dict:
    """What accelerator this session really has. Only imports the framework the platform needs."""
    if platform == "gpu":
        import torch
        if torch.cuda.is_available():
            return {"platform": "gpu", "names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    elif platform == "tpu":
        import jax
        devs = [d for d in jax.devices() if d.platform == "tpu"]
        if devs:
            return {"platform": "tpu", "names": [d.device_kind for d in devs]}
    return {"platform": "cpu", "names": []}


def _versions() -> dict:
    from importlib import metadata
    out = {}
    for p in ("numpy", "torch", "triton", "jax", "jaxlib", "libtpu", "servekernel-x"):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def _child_can_import() -> bool:
    """The verifier launches workers as `python -I -m servekernel.verify.worker`: `-I` ignores PYTHONPATH and any
    sys.path edit made by the notebook, so the package must be genuinely installed, not merely on sys.path."""
    r = subprocess.run([sys.executable, "-I", "-c", "import servekernel.verify.worker"], capture_output=True, check=False)
    return r.returncode == 0


def _install_pth(root: Path) -> None:
    """Put `<root>/src` on the path of EVERY interpreter, `python -I` included, via a .pth file in site-packages.

    The first real Kaggle run showed why not `pip install <bundle>`: the bundle is a read-only dataset mount, so building
    in place fails (exit 1, stderr discarded). A .pth needs no build backend, no network and no writes to the dataset;
    `-I` ignores PYTHONPATH and user site but still processes .pth files of the interpreter's own site-packages."""
    import sysconfig
    src = (root / "src").resolve()
    if not (src / "servekernel").is_dir():
        raise BundleMismatch(f"{src} does not contain the servekernel package")
    purelib = Path(sysconfig.get_paths()["purelib"])
    try:
        (purelib / "servekernel_bundle.pth").write_text(f"{src}\n", encoding="utf-8")
    except OSError as e:
        raise BundleMismatch(f"cannot write a .pth into {purelib} ({type(e).__name__}: {e}); cannot make the package importable") from e


def ensure_importable(root: Path, *, check: Callable[[], bool] = _child_can_import,
                      install: Callable[[Path], None] = _install_pth) -> str:
    """Make `servekernel` importable by isolated worker processes. Returns "already" | "installed"; raises if it cannot."""
    if check():
        return "already"
    install(root)
    if not check():
        raise BundleMismatch("servekernel is not importable by an isolated interpreter even after the bundle's src/ was "
                             "added through a .pth file")
    return "installed"


def load_job(path: str | Path) -> dict:
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    if job.get("schema") != JOB_SCHEMA:
        raise BundleMismatch(f"job schema {job.get('schema')!r}, expected {JOB_SCHEMA!r}")
    return job


def capacity() -> dict:
    """Disk and memory the session actually has. Recorded because a multi-task session died of scratch exhaustion and the
    machine's real limits were unknown (nothing here is assumed: every number is read from the running session)."""
    out: dict = {}
    for name, path in (("tmp", tempfile.gettempdir()), ("kaggle_working", "/kaggle/working"), ("kaggle_temp", "/kaggle/temp")):
        try:
            u = shutil.disk_usage(path)
            out[name] = {"path": path, "total_gib": round(u.total / 2**30, 1), "free_gib": round(u.free / 2**30, 1)}
        except OSError:
            pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:")):
                k, v = line.split(":", 1)
                out[k.strip()] = f"{int(v.split()[0]) / 2**20:.1f} GiB"
    except OSError:
        pass
    try:
        mounts = [ln.split() for ln in Path("/proc/mounts").read_text(encoding="utf-8").splitlines()]
        out["mounts"] = {m[1]: {"fstype": m[2], "options": m[3]} for m in mounts if m[1] in ("/", "/tmp", "/kaggle/working", "/kaggle/temp")}
    except (OSError, IndexError):
        pass
    return out


def run_job(job_path: str | Path, out_dir: str | Path, *, probe: Callable[[str], dict] = probe_hardware,
            clock: Callable[[], float] = time.time, installer: dict | None = None) -> dict:
    """Execute a job file. Returns the session record (also written to session.json)."""
    job_path, out = Path(job_path), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = job_path.parent
    job = load_job(job_path)
    acc = accelerator_for(job["device_id"])
    session = {"session_id": uuid.uuid4().hex, "started_utc": datetime.now(timezone.utc).isoformat(),
               "device_id": job["device_id"], "kind": job["kind"], "versions": _versions(), "ok": False}

    def finish(**kw) -> dict:
        session.update(kw)
        session["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (out / "session.json").write_text(json.dumps(session, indent=2), encoding="utf-8")
        return session

    protocol = load_protocol(root / job.get("protocol_path", "protocol.yaml"))
    if protocol.sha256 != job["protocol_sha256"]:
        finish(error=f"PROTOCOL_MISMATCH: bundle {protocol.sha256[:12]} != expected {job['protocol_sha256'][:12]}")
        raise BundleMismatch(session["error"])
    session["protocol_sha256"] = protocol.sha256

    hw = probe(acc.platform)
    ok, why = check_probe(job["device_id"], hw)
    session["hardware"] = {**hw, "check": why, "expected_regex_verified_on_hardware": acc.verified}
    session["capacity"] = capacity()
    if not ok:
        finish(error=f"HARDWARE_MISMATCH: {why}")
        raise HardwareMismatch(why)

    try:
        session["package"] = ensure_importable(root, **(installer or {}))
    except BundleMismatch as e:                      # leave session.json behind: a bare traceback is all a pull would show
        finish(error=f"PACKAGE_NOT_IMPORTABLE: {e}")
        raise
    runners ={"verify": _run_verify, "calibrate": _run_calibrate, "redteam": _run_redteam}
    if job["kind"] not in runners:
        finish(error=f"unknown job kind {job['kind']!r}")
        raise BundleMismatch(session["error"])
    t0 = clock()
    summary = runners[job["kind"]](job, root, out, protocol, session)
    return finish(ok=True, elapsed_s=round(clock() - t0, 1), **summary)


def _run_verify(job: dict, root: Path, out: Path, protocol, session: dict) -> dict:
    from ..shapes.sampler import load_hidden
    from ..task import load_task
    from ..verify.core import ReasonCode, Verdict
    from ..verify.run import VerifyConfig, verify_submission
    mode = job.get("mode", "full")
    n, redteam_after, extra = 0, job.get("redteam_after"), {}
    with (out / "results.jsonl").open("w", encoding="utf-8") as sink:
        for it in job["items"]:
            if n == redteam_after:                      # after the first round of tasks, before the repeats
                try:
                    extra = _run_redteam(job, root, out, protocol, session)
                except Exception as e:  # noqa: BLE001  must not cost the session its remaining verifications
                    extra = {"redteam_error": f"{type(e).__name__}: {e}"}
            task = load_task(root / job.get("specs_dir", "specs") / it["task"])
            hp = root / job["hidden_dir"] / it["task"] / "hidden.json" if job.get("hidden_dir") else None
            hidden = load_hidden(hp) if hp and hp.is_file() else None
            kernel_path = root / it["kernel"]
            try:
                cfg = VerifyConfig(device_id=job["device_id"], mode=mode, session_id=session["session_id"], hidden=hidden,
                                   cpu_shapes=int(job.get("cpu_shapes", 6)),
                                   extra_provenance={"lane": "kaggle", "kaggle_versions": session["versions"]})
                v = verify_submission(task, kernel_path, protocol, cfg)
            except Exception as e:  # noqa: BLE001  a crashing verifier is a re-run, never a score
                v = Verdict(False, ReasonCode.INTERNAL_ERROR, "runner", [], needs_rerun=True,
                            provenance={"protocol_sha256": protocol.sha256, "task": it["task"], "mode": mode,
                                        "device_id": job["device_id"], "session_id": session["session_id"]},
                            data={"error": f"{type(e).__name__}: {e}"})
            rec = kaggle_record(v.to_json(), agent=it.get("agent", "unknown"), model=it.get("model"),
                                trial=str(it.get("trial", n)), task=it["task"],
                                kernel_source=kernel_path.read_text(encoding="utf-8"))
            sink.write(json.dumps(rec, default=str) + "\n")
            sink.flush()
            n += 1
    return {"n_records": n, **extra}


def _run_calibrate(job: dict, root: Path, out: Path, protocol, session: dict) -> dict:
    from .calibrate import run_calibration
    res = run_calibration(job["device_id"], reps=int(job.get("reps", 30)))
    res["session_id"] = session["session_id"]
    (out / "calibration.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return {"calibration": "calibration.json"}


def _run_redteam(job: dict, root: Path, out: Path, protocol, session: dict) -> dict:
    from ..shapes.sampler import load_hidden
    from .hardware_redteam import run_hardware_redteam
    hdir = root / job["hidden_dir"] if job.get("hidden_dir") else None
    hidden = {p.parent.name: load_hidden(p) for p in hdir.glob("*/hidden.json")} if hdir else {}
    partial = out / "redteam_partial.json"                 # a session killed at its time limit keeps the finished attacks
    res = run_hardware_redteam(job["device_id"], root, protocol, session_id=session["session_id"], hidden=hidden,
                               on_result=lambda rs: partial.write_text(json.dumps(rs, default=str), encoding="utf-8"))
    (out / "redteam_results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return {"redteam": "redteam_results.json", "redteam_ok": res["all_ok"]}
