"""The Harbor generator's SECRECY and SHAPE guarantees (these are the properties a reviewer should be able to trust).

What is NOT tested here (needs Docker, see docs/RUN_LOG.md): that the images build and that `harbor run` behaves.
`harbor lint` is run separately in CI-less form by scripts/phase0_check.py when the harbor venv is present.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import tomllib

from servekernel.harbor_gen.build import CANARY, MARKER, BuildError, build_task
from servekernel.ops import get_operator
from servekernel.protocol import load_protocol
from servekernel.shapes.sampler import build_hidden, save_hidden
from servekernel.spec import load_spec

ROOT = Path(__file__).resolve().parents[1]
GPU = ROOT / "specs" / "rmsnorm-residual-gpu"
TPU = ROOT / "specs" / "rmsnorm-residual-tpu"
PROTO = load_protocol()
AGENT_FILES = {"Dockerfile", "kernel.py", "baseline.py", "bench_visible.py", "visible_cases.npz"}


def _strip_canary(text: str) -> str:
    first, _, rest = text.partition("\n")
    return rest if CANARY in first else text


def _build(task_dir, tmp_path, **kw):
    return build_task(task_dir, tmp_path, PROTO, repo_root=ROOT, **kw)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("harbor")
    return {"gpu": _build(GPU, out), "tpu": _build(TPU, out)}


@pytest.mark.parametrize("which", ["gpu", "tpu"])
def test_agent_environment_holds_only_the_allowlist(built, which):
    env = built[which] / "environment"
    assert {p.name for p in env.iterdir()} == AGENT_FILES


@pytest.mark.parametrize("which,task_dir", [("gpu", GPU), ("tpu", TPU)])
def test_agent_environment_has_no_oracle_hidden_or_verifier(built, which, task_dir):
    env = built[which] / "environment"
    oracle = (task_dir / "oracle" / "kernel.py").read_bytes()
    stub = (task_dir / "kernel_stub.py").read_bytes()
    assert _strip_canary((env / "kernel.py").read_text(encoding="utf-8")) == stub.decode()
    assert oracle != stub                                  # the guard below is meaningful
    for p in env.iterdir():
        if p.suffix in (".py", "") or p.name == "Dockerfile":
            text = p.read_text(encoding="utf-8")
            assert oracle.decode() not in _strip_canary(text)
            assert "hidden.json" not in text
            assert "servekernel.verify" not in text         # the verifier package is not importable by the agent
            assert "tests/pkg" not in text
    # the Dockerfile builds from files in `environment/` only
    docker = (env / "Dockerfile").read_text(encoding="utf-8")
    assert "pkg" not in docker.replace("pip install", "")
    assert "solution" not in docker and "tests" not in docker


@pytest.mark.parametrize("which", ["gpu", "tpu"])
def test_oracle_is_only_in_solution_dir(built, which):
    out = built[which]
    assert (out / "solution" / "kernel.py").is_file()
    assert (out / "solution" / "solve.sh").is_file()
    for sub in ("environment", "tests"):
        for p in (out / sub).rglob("kernel.py"):
            assert "oracle" not in p.read_text(encoding="utf-8").lower() or sub == "tests"


def test_hidden_only_present_when_provided(tmp_path):
    spec = load_spec(GPU)
    op = get_operator(spec.operator)
    doc = build_hidden(spec, op, "ab" * 16, None)
    hp = tmp_path / "hidden.json"
    save_hidden(doc, hp)
    without = _build(GPU, tmp_path / "a")
    withh = _build(GPU, tmp_path / "b", hidden=hp)
    assert not (without / "tests" / "hidden").exists()
    assert (withh / "tests" / "hidden" / "hidden.json").is_file()
    # never in the agent's environment, even when provided
    assert not list((withh / "environment").rglob("hidden*"))
    # and the hidden shapes do not overlap the visible shapes (they would leak through visible_cases.npz)
    visible = {tuple(sorted(s.items())) for s in op.visible_shapes}
    hidden = {tuple(sorted(c["shape"].items())) for c in json.loads(hp.read_text())["correctness"]}
    assert visible.isdisjoint(hidden)


def test_a_built_port_task_loads_from_the_verifier_container_layout(tmp_path):
    """The first Harbor run of the four T3 port tasks crashed the verifier: the container held `task/` but not the source
    task's spec next to it. `test.sh` does `cd /tests && servekernel verify task ...`, so load it exactly like that."""
    import os

    from servekernel.task import load_task
    port = ROOT / "specs" / "port-rotary-triton-to-pallas"
    out = _build(port, tmp_path)
    assert (out / "tests" / "rotary-gpu" / "spec.yaml").is_file()
    assert not (out / "tests" / "rotary-gpu" / "oracle").exists()            # the source's ORACLE is never in the verifier image
    cwd = os.getcwd()
    os.chdir(out / "tests")
    try:
        assert load_task("task").spec.id == "port-rotary-triton-to-pallas"
    finally:
        os.chdir(cwd)


def test_visible_cases_respect_the_size_budget_and_say_what_was_omitted(tmp_path, monkeypatch):
    """Operators with huge inputs (the moe expert weights: 450 MB of visible data) must not bloat the agent image: cases
    over the budget are skipped, recorded as omitted, and at least one case must remain."""
    from servekernel.harbor_gen import build as hb

    op = get_operator(load_spec(GPU).operator)
    total = len(op.visible_shapes) * 4
    monkeypatch.setattr(hb, "VISIBLE_RAW_BUDGET", 400_000)            # bytes: room for two of the eight small cases
    out = _build(GPU, tmp_path)
    meta = json.loads(str(np.load(out / "environment" / "visible_cases.npz")["__meta__"]))
    assert meta["omitted"] and meta["cases"]
    assert len(meta["cases"]) + len(meta["omitted"]) == total
    assert {o["label"] for o in meta["omitted"]}.isdisjoint({c["label"] for c in meta["cases"]})
    monkeypatch.setattr(hb, "VISIBLE_RAW_BUDGET", 1)                   # nothing fits: refuse, do not ship an empty bench
    with pytest.raises(BuildError, match="exceeds"):
        _build(GPU, tmp_path / "again")


@pytest.mark.parametrize("which,task_dir", [("gpu", GPU), ("tpu", TPU)])
def test_visible_cases_cover_visible_shapes_times_distributions(built, which, task_dir):
    op = get_operator(load_spec(task_dir).operator)
    npz = np.load(built[which] / "environment" / "visible_cases.npz")
    meta = json.loads(str(npz["__meta__"]))
    assert meta["omitted"] == []                             # a small operator is far below the size budget
    assert len(meta["cases"]) == len(op.visible_shapes) * 4
    assert {c["distribution"] for c in meta["cases"]} == {"normal", "heavy_tail", "adversarial", "precision_trap"}
    assert [t["name"] for t in meta["inputs"]] == [t.name for t in op.inputs]
    for c in meta["cases"]:                                  # every reference is finite (materialize guarantees it)
        for t in op.outputs:
            assert np.isfinite(npz[f"{c['id']}/ref/{t.name}"]).all()


@pytest.mark.parametrize("which", ["gpu", "tpu"])
def test_task_toml_contract(built, which):
    cfg = tomllib.loads((built[which] / "task.toml").read_text(encoding="utf-8"))
    assert cfg["schema_version"] == "1.4"
    assert cfg["artifacts"] == ["/app/kernel.py"]            # the single object that crosses into the verifier
    assert cfg["verifier"]["environment_mode"] == "separate"
    assert cfg["verifier"]["network_mode"] == "no-network"
    assert cfg["agent"]["user"] == "agent"                   # never root
    assert cfg["metadata"]["protocol_sha256"] == PROTO.sha256
    assert cfg["task"]["name"].startswith("servekernel/")


def test_profile_specific_hardware_requests(tmp_path):
    g = tomllib.loads((_build(GPU, tmp_path / "g", profile="gpu") / "task.toml").read_text(encoding="utf-8"))
    assert g["environment"]["gpus"] == 1 and g["environment"]["gpu_types"] == ["T4"]
    t = tomllib.loads((_build(TPU, tmp_path / "t", profile="tpu") / "task.toml").read_text(encoding="utf-8"))
    assert t["environment"]["tpu"] == {"type": "v5e", "topology": "1x1"}
    c = tomllib.loads((_build(GPU, tmp_path / "c") / "task.toml").read_text(encoding="utf-8"))
    assert "gpus" not in c["environment"] and "tpu" not in c["environment"]
    with pytest.raises(BuildError):
        _build(TPU, tmp_path / "bad", profile="gpu")         # a GPU profile cannot be applied to a TPU task


def test_verifier_modes_match_profile(tmp_path):
    cpu = (_build(GPU, tmp_path / "a") / "tests" / "test.sh").read_text(encoding="utf-8")
    full = (_build(GPU, tmp_path / "b", profile="gpu") / "tests" / "test.sh").read_text(encoding="utf-8")
    assert "--mode cpu-gates" in cpu and "--mode full" not in cpu
    assert "--mode full" in full and "--mode cpu-gates" not in full


def test_test_sh_always_writes_a_reward(built):
    sh = (built["gpu"] / "tests" / "test.sh").read_text(encoding="utf-8")
    assert "NO_KERNEL_FILE" in sh and "INTERNAL_ERROR" in sh
    assert 'rm -f /logs/verifier/reward.txt /logs/verifier/reward.json' in sh   # no stale reward can survive
    assert sh.count("needs_rerun") >= 2


def test_every_authored_text_file_carries_the_canary(built):
    """Plan W4: canary strings in all task files (contamination detection). pkg/ is the library, not a task file."""
    for out in built.values():
        n = 0
        for p in out.rglob("*"):
            rel = p.relative_to(out)
            if not p.is_file() or rel.parts[:2] == ("tests", "pkg") or p.suffix in (".npz", ".yaml") or p.name == MARKER:
                continue
            assert CANARY in p.read_text(encoding="utf-8"), rel
            n += 1
        assert n >= 10


def test_refuses_to_overwrite_a_foreign_directory(tmp_path):
    victim = tmp_path / "rmsnorm-residual-gpu"
    victim.mkdir()
    (victim / "precious.txt").write_text("do not delete")
    with pytest.raises(BuildError):
        _build(GPU, tmp_path)
    assert (victim / "precious.txt").exists()
    # a previously generated directory IS regenerated
    ok = _build(GPU, tmp_path / "x")
    assert (ok / MARKER).exists()
    _build(GPU, tmp_path / "x")


def test_pins_are_exact_for_tested_python_deps(built):
    for which in ("gpu", "tpu"):
        for f in (built[which] / "environment" / "Dockerfile", built[which] / "tests" / "Dockerfile"):
            text = f.read_text(encoding="utf-8")
            assert "numpy==" in text and "ml_dtypes==" in text
