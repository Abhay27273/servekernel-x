"""Build the folders the `kaggle` CLI pushes: a private bundle DATASET and the notebook (kernel) that runs it.

Bundle dataset layout (read by runner.run_job)
  job.json                 {schema, kind, device_id, protocol_sha256, mode, items[], hidden_dir, ...}
  protocol.yaml            the exact protocol file whose hash the laptop expects
  pyproject.toml           kept so the bundle is a valid project; the runner makes `src/` importable for `python -I` workers with a .pth file
  src/servekernel/         the package under test (no tests, no __pycache__)
  specs/<task>/            spec, baseline, stub (NOT oracle/, NOT hidden/)
  redteam/                 attack kernels + manifest (redteam jobs only)
  submissions/NNN_<task>.py   one file per item; the oracle appears only as an explicit `oracle` item
  hidden/<task>/hidden.json   ONLY if a private hidden root was given; makes the dataset sensitive

Integrity rules enforced here, not left to the caller
  * the oracle never shares a bundle with another agent's kernel for the same task (a candidate running in the same
    session can read /kaggle/input);
  * the bundle dataset is created PRIVATE (the driver never passes --public);
  * a notebook that mounts a bundle carrying hidden sets gets enable_internet=false.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import yaml

from ..protocol import load_protocol
from .accelerators import accelerator_for
from .runner import JOB_SCHEMA

_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "hidden", "oracle")


def notebook_json(code: str) -> dict:
    return {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                       "source": code.splitlines(keepends=True)}],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def kernel_metadata(*, owner: str, slug: str, title: str, device_id: str, dataset_sources: list[str],
                    enable_internet: bool, code_file: str = "notebook.ipynb") -> dict:
    acc = accelerator_for(device_id)
    return {"id": f"{owner}/{slug}", "title": title, "code_file": code_file, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": acc.platform == "gpu",
            "enable_tpu": acc.platform == "tpu", "enable_internet": enable_internet,
            "dataset_sources": dataset_sources, "competition_sources": [], "kernel_sources": [],
            "machine_shape": acc.machine_shape}


def _template(name: str) -> str:
    return (resources.files("servekernel") / "kaggle_lane" / "templates" / name).read_text(encoding="utf-8")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def build_smoke_kernel(out: str | Path, *, owner: str, device_id: str, slug: str | None = None) -> Path:
    """G0: a self-contained notebook (no dataset, no project code) that runs one trivial kernel on the accelerator."""
    acc = accelerator_for(device_id)
    out = Path(out)
    slug = slug or f"servekernel-smoke-{device_id.replace('_', '-')}"
    code = _template("smoke_gpu.py" if acc.platform == "gpu" else "smoke_tpu.py")
    _write_json(out / "notebook.ipynb", notebook_json(code))
    _write_json(out / "kernel-metadata.json", kernel_metadata(
        owner=owner, slug=slug, title=slug, device_id=device_id, dataset_sources=[], enable_internet=False))
    return out


@dataclass(frozen=True)
class Item:
    task: str
    kernel: Path
    agent: str
    model: str | None = None
    trial: str = "0"


def _manifest(repo: Path) -> list[dict]:
    return yaml.safe_load((repo / "redteam" / "manifest.yaml").read_text(encoding="utf-8"))["attacks"]


def _check_oracle_isolation(items: list[Item]) -> None:
    by_task: dict[str, set[str]] = {}
    for it in items:
        by_task.setdefault(it.task, set()).add(it.agent)
    for task, agents in by_task.items():
        if "oracle" in agents and (agents - {"oracle", "nop"}):
            raise ValueError(f"{task}: the oracle must not share a bundle with another agent's kernel "
                             f"(agents here: {sorted(agents)}); build separate bundles")


def _check_hidden_within_cap(spec_dir: Path, hidden_file: Path, device_id: str, protocol) -> None:
    """Refuse, on the laptop, a hidden set the verifier would refuse (or choke on) inside a 30-minute-queued session."""
    from ..devices import load_device
    from ..shapes.sampler import over_cap_cases
    from ..task import load_task
    task = load_task(spec_dir)
    dtype = task.dtype_for(load_device(device_id))
    doc = json.loads(hidden_file.read_text(encoding="utf-8"))
    cap = protocol.get("correctness.max_case_bytes")
    bad = over_cap_cases(task.spec, doc, dtype, cap)
    if bad:
        shape, nbytes = max(bad, key=lambda x: x[1])
        raise ValueError(f"{hidden_file}: {len(bad)} correctness case(s) exceed correctness.max_case_bytes={cap:.0f} "
                         f"(largest {nbytes / 2**20:.0f} MiB at {shape}); regenerate it with `servekernel gen-hidden`")


def build_bundle(out: str | Path, repo_root: str | Path, *, device_id: str, kind: str, items: list[Item],
                 hidden_root: str | Path | None = None, mode: str = "full", reps: int = 30,
                 redteam_after: int | None = None) -> Path:
    """Write the dataset folder. Returns its path (push it with KaggleCLI.dataset_create)."""
    repo, out = Path(repo_root), Path(out)
    if kind not in ("verify", "calibrate", "redteam"):
        raise ValueError(f"unknown kind {kind!r}")
    if kind == "verify" and not items:
        raise ValueError("a verify bundle needs at least one item")
    _check_oracle_isolation(items)
    if redteam_after is not None:
        if kind != "verify" or not 0 <= redteam_after < len(items):
            raise ValueError("redteam_after needs a verify bundle with more than that many items")
        targets = {a["target"] for a in _manifest(repo) if a["lane"] == "gpu"}
        shared = targets & {it.task for it in items if it.agent == "oracle"}
        if shared:
            raise ValueError(f"the red team targets {sorted(shared)}, whose oracle must not be in the same bundle")
    if out.exists():
        raise FileExistsError(f"{out} already exists; refusing to mix two bundles")
    protocol = load_protocol(repo / "protocol.yaml")

    shutil.copytree(repo / "src" / "servekernel", out / "src" / "servekernel", ignore=_IGNORE)
    shutil.copy2(repo / "protocol.yaml", out / "protocol.yaml")
    shutil.copy2(repo / "pyproject.toml", out / "pyproject.toml")        # runner pip-installs the bundle (see runner.py)

    tasks = {it.task for it in items}
    if kind == "redteam" or redteam_after is not None:
        shutil.copytree(repo / "redteam", out / "redteam", ignore=shutil.ignore_patterns("__pycache__"))
        tasks |= {a["target"] for a in _manifest(repo) if kind == "redteam" or a["lane"] == "gpu"}
    for t in sorted(tasks):
        src = repo / "specs" / t
        if not (src / "spec.yaml").is_file():
            raise FileNotFoundError(f"no spec for task {t!r}")
        shutil.copytree(src, out / "specs" / t, ignore=_IGNORE, dirs_exist_ok=True)   # may hold a port source spec
        st = yaml.safe_load((src / "spec.yaml").read_text(encoding="utf-8")).get("source_task")
        if st and not (out / "specs" / st).exists():          # a port validates that its source task exists
            (out / "specs" / st).mkdir(parents=True)
            shutil.copy2(repo / "specs" / st / "spec.yaml", out / "specs" / st / "spec.yaml")

    job_items = []
    for i, it in enumerate(items):
        rel = f"submissions/{i:03d}_{it.task}.py"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(it.kernel, out / rel)
        job_items.append({"task": it.task, "kernel": rel, "agent": it.agent, "model": it.model, "trial": it.trial})

    hidden_dir = None
    if hidden_root is not None:
        for t in sorted(tasks):
            h = Path(hidden_root) / t / "hidden.json"
            if h.is_file():
                _check_hidden_within_cap(repo / "specs" / t, h, device_id, protocol)
                (out / "hidden" / t).mkdir(parents=True, exist_ok=True)
                shutil.copy2(h, out / "hidden" / t / "hidden.json")
                hidden_dir = "hidden"
    _write_json(out / "job.json", {"schema": JOB_SCHEMA, "kind": kind, "device_id": device_id,
                                   "protocol_sha256": protocol.sha256, "mode": mode, "reps": reps,
                                   "items": job_items, "redteam_after": redteam_after, "hidden_dir": hidden_dir, "specs_dir": "specs",
                                   "protocol_path": "protocol.yaml"})
    return out


def write_dataset_metadata(bundle: str | Path, *, owner: str, slug: str, title: str | None = None) -> None:
    _write_json(Path(bundle) / "dataset-metadata.json",
                {"title": title or slug, "id": f"{owner}/{slug}", "licenses": [{"name": "other"}]})


def build_runner_kernel(out: str | Path, *, owner: str, slug: str, dataset_slug: str, device_id: str,
                        has_hidden: bool) -> Path:
    """The notebook that mounts the bundle dataset and runs job.json. Internet is off when hidden sets are mounted."""
    out = Path(out)
    code = _template("bootstrap.py").replace("__DATASET_SLUG__", dataset_slug)
    _write_json(out / "notebook.ipynb", notebook_json(code))
    _write_json(out / "kernel-metadata.json", kernel_metadata(
        owner=owner, slug=slug, title=slug, device_id=device_id, dataset_sources=[f"{owner}/{dataset_slug}"],
        enable_internet=not has_hidden))
    return out
