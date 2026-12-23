"""T3 (port) tasks: derived from sibling operator tasks, shipped with exactly one extra file, and drift-proof."""
from pathlib import Path

import pytest
import yaml

from servekernel.harbor_gen.build import build_task
from servekernel.protocol import load_protocol
from servekernel.spec import SpecError, validate_spec
from servekernel.task import TaskError, load_task

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "specs"
PORTS = [("port-rotary-triton-to-pallas", "rotary-tpu", "rotary-gpu"),
         ("port-rmsnorm-triton-to-pallas", "rmsnorm-residual-tpu", "rmsnorm-residual-gpu"),
         ("port-swiglu-pallas-to-triton", "silu-and-mul-gpu", "silu-and-mul-tpu"),
         ("port-int8gemm-triton-to-pallas", "quant-gemm-epilogue-tpu", "quant-gemm-epilogue-gpu")]


def _y(p: Path) -> dict:
    return yaml.safe_load((p / "spec.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("port,target,source", PORTS)
def test_port_is_its_target_sibling_plus_the_source(port, target, source):
    a, b = _y(SPECS / port), _y(SPECS / target)
    for k in ("operator", "platform", "language", "shape_params", "shape_class", "sol", "baseline", "distributions",
              "allowed_primitives"):
        assert a.get(k) == b.get(k), f"{port}: {k} drifted from {target}"
    assert a["tier"] == "T3" and a["source_task"] == source
    assert a["source_language"] != a["language"]
    assert set(b["banned_modules"]) <= set(a["banned_modules"])
    assert set(a["banned_modules"]) - set(b["banned_modules"]) <= {"triton", "jax", "jaxlib"}
    for f in ("baseline.py", "kernel_stub.py", "oracle/kernel.py"):
        assert (SPECS / port / f).read_bytes() == (SPECS / target / f).read_bytes(), f"{port}/{f} drifted"
    assert load_task(SPECS / port).source_path == SPECS / source / "oracle" / "kernel.py"


@pytest.mark.parametrize("port,target,source", PORTS)
def test_generated_agent_image_has_the_source_but_not_the_ports_own_oracle(port, target, source, tmp_path):
    out = build_task(SPECS / port, tmp_path, load_protocol(), repo_root=ROOT)
    env = {p.name for p in (out / "environment").iterdir()}
    assert env == {"Dockerfile", "kernel.py", "baseline.py", "bench_visible.py", "visible_cases.npz",
                   "source_kernel.py"}
    own_oracle = (SPECS / port / "oracle" / "kernel.py").read_text(encoding="utf-8")
    shipped = (out / "environment" / "source_kernel.py").read_text(encoding="utf-8")
    assert own_oracle not in shipped                                  # the source is the OTHER language's oracle
    assert own_oracle not in (out / "environment" / "kernel.py").read_text(encoding="utf-8")
    assert "source_kernel.py" in (out / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert "source_kernel.py" in (out / "instruction.md").read_text(encoding="utf-8")


def _base() -> dict:
    return yaml.safe_load((SPECS / "rotary-tpu" / "spec.yaml").read_text(encoding="utf-8"))


def test_t3_requires_a_different_source_language_and_a_source_task():
    d = _base() | {"tier": "T3"}
    with pytest.raises(SpecError, match="T3"):
        validate_spec(d)
    with pytest.raises(SpecError, match="different from language"):
        validate_spec(d | {"source_language": "pallas", "source_task": "rotary-gpu"})
    validate_spec(d | {"source_language": "triton", "source_task": "rotary-gpu"})


def test_source_fields_are_rejected_outside_t3():
    with pytest.raises(SpecError, match="only valid for tier T3"):
        validate_spec(_base() | {"source_language": "triton", "source_task": "rotary-gpu"})


def test_a_missing_or_wrong_source_task_is_a_task_error(tmp_path):
    import shutil
    d = tmp_path / "p"
    shutil.copytree(SPECS / "port-rotary-triton-to-pallas", d)
    with pytest.raises(TaskError, match="not found"):
        load_task(d)
    shutil.copytree(SPECS / "rmsnorm-residual-gpu", tmp_path / "rotary-gpu")        # wrong operator under the right id
    (tmp_path / "rotary-gpu" / "spec.yaml").write_text(
        (SPECS / "rmsnorm-residual-gpu" / "spec.yaml").read_text(encoding="utf-8").replace("id: rmsnorm-residual-gpu", "id: rotary-gpu"),
        encoding="utf-8")
    with pytest.raises(TaskError, match="must implement operator"):
        load_task(d)
