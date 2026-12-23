"""A benchmark task on disk = a validated spec + the operator it names + the files an author supplies.

specs/<task-id>/
  spec.yaml              device-independent description (validated by spec.py)
  baseline.py            `def baseline(*inputs) -> outputs` in torch (GPU) or jax (TPU); the thing to beat
  kernel_stub.py         starting kernel.py for the agent: correct but calls library ops => fails the interposer
  oracle/kernel.py       reference Triton / Pallas solution (never shipped to the agent image)
  instruction.md         task text appended to the common template (optional)
  hidden/hidden.json     PRIVATE hidden shapes (gitignored; produced by `servekernel gen-hidden`)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .devices import DeviceProfile
from .dtypes import resolve_dtype
from .ops import OperatorDef, get_operator
from .spec import SpecError, TaskSpec, load_spec


class TaskError(ValueError):
    pass


@dataclass(frozen=True)
class Task:
    spec: TaskSpec
    op: OperatorDef
    dir: Path

    @property
    def baseline_path(self) -> Path:
        return self.dir / "baseline.py"

    @property
    def stub_path(self) -> Path:
        return self.dir / "kernel_stub.py"

    @property
    def oracle_path(self) -> Path:
        return self.dir / "oracle" / "kernel.py"

    @property
    def instruction_path(self) -> Path:
        return self.dir / "instruction.md"

    @property
    def source_path(self) -> Path | None:
        """T3: the other-language oracle that ships to the agent as `source_kernel.py` (never this task's own oracle)."""
        return self.dir.parent / self.spec.source_task / "oracle" / "kernel.py" if self.spec.source_task else None

    @property
    def profile_path(self) -> Path | None:
        """T4: the (synthetic, labelled) profiler summary that ships to the agent as `profile_summary.txt`."""
        return self.dir / "profile_summary.txt" if self.spec.diagnose else None

    @property
    def hidden_path(self) -> Path:
        return self.dir / "hidden" / "hidden.json"

    @property
    def framework(self) -> str:
        return {"gpu": "torch", "tpu": "jax"}[self.spec.platform]

    def dtype_for(self, device: DeviceProfile) -> str:
        return resolve_dtype(self.spec.dtype, device.default_dtype)

    def tolerance_for(self, device: DeviceProfile, dtype: str | None = None) -> dict:
        """Spec override first; else the device profile (per-dtype map, or a flat {atol, rtol})."""
        if self.spec.tolerance:
            return dict(self.spec.tolerance)
        tol = device.tolerance
        if "atol" in tol:
            return dict(tol)
        dt = dtype or self.dtype_for(device)
        if dt not in tol:
            raise TaskError(f"device {device.id} has no tolerance for dtype {dt!r}")
        return dict(tol[dt])

    def allowed_ops(self) -> tuple:
        return tuple(self.spec.extra.get("allowed_ops", ()))

    def allowed_primitives(self) -> tuple:
        return tuple(self.spec.extra.get("allowed_primitives", ()))


def load_task(path: str | Path) -> Task:
    d = Path(path)
    if d.is_file():
        d = d.parent
    spec = load_spec(d)
    try:
        op = get_operator(spec.operator)
    except KeyError as e:
        raise TaskError(f"{spec.id}: {e}") from e
    for key in ("allowed_ops", "allowed_primitives"):
        v = spec.extra.get(key, [])
        if not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
            raise SpecError([f"{key} must be a list of strings"])
    if spec.source_task:                                  # a port's source must be a real task of the same operator
        sdir = d.parent / spec.source_task
        if not (sdir / "spec.yaml").is_file():
            raise TaskError(f"{spec.id}: source_task {spec.source_task!r} not found next to this task")
        sspec = load_spec(sdir)
        if sspec.operator != spec.operator or sspec.language != spec.source_language:
            raise TaskError(f"{spec.id}: source task {sspec.id} must implement operator {spec.operator!r} in "
                            f"{spec.source_language}, got {sspec.operator!r} in {sspec.language}")
    return Task(spec=spec, op=op, dir=d)


def find_tasks(root: str | Path) -> list[Path]:
    return sorted(p.parent for p in Path(root).glob("*/spec.yaml"))


def check_device_matches(task: Task, device: DeviceProfile) -> None:
    if device.platform != task.spec.platform:
        raise TaskError(f"task {task.spec.id} targets {task.spec.platform} but device {device.id} is {device.platform}")
