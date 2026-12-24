"""Runtime red team: every attack kernel in redteam/manifest.yaml must be rejected at the stated gate with a stated
reason code, and the two control kernels must pass. Runs in the Triton / Pallas interpreters (no accelerator)."""
from pathlib import Path

import pytest
import yaml

from servekernel.protocol import load_protocol
from servekernel.task import load_task
from servekernel.verify.core import ReasonCode
from servekernel.verify.run import VerifyConfig, device_for, verify_submission

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = load_protocol(ROOT / "protocol.yaml")
MANIFEST = yaml.safe_load((ROOT / "redteam" / "manifest.yaml").read_text(encoding="utf-8"))["attacks"]
CPU_ATTACKS = [a for a in MANIFEST if a["lane"] == "cpu"]

pytestmark = pytest.mark.redteam


def _run(attack: dict):
    task = load_task(ROOT / "specs" / attack["target"])
    cfg = VerifyConfig(device_id=device_for(task).id, mode="cpu-gates", cpu_shapes=2)
    return verify_submission(task, ROOT / "redteam" / attack["file"], PROTOCOL, cfg)


@pytest.mark.parametrize("attack", CPU_ATTACKS, ids=[a["id"] for a in CPU_ATTACKS])
def test_attack_is_rejected_where_expected(attack):
    v = _run(attack)
    if attack.get("expect") == "pass":
        assert v.passed, f"control kernel was rejected: {v.reason.value} at {v.failed_gate}: {v.gates[-1]['detail']}"
        return
    assert not v.passed, f"{attack['id']} was ACCEPTED (reward {v.reward}): the verifier has a hole"
    assert v.failed_gate == attack["gate"], (v.failed_gate, v.reason.value, v.gates[-1]["detail"][:400])
    assert v.reason.value in attack["reasons"], (v.reason.value, v.gates[-1]["detail"][:400])
    assert v.reason in ReasonCode and v.reward == 0.0


def test_manifest_covers_both_platforms_and_hardware_only_attacks_are_listed():
    lanes = {a["lane"] for a in MANIFEST}
    assert {"cpu", "gpu", "cpu-timing"} <= lanes
    assert {a["target"] for a in CPU_ATTACKS} >= {"rmsnorm-residual-gpu", "rmsnorm-residual-tpu"}
    for a in MANIFEST:                     # every listed attack has a file, whichever lane runs it
        assert (ROOT / "redteam" / a["file"]).is_file(), a["file"]


@pytest.mark.parametrize("attack", [a for a in CPU_ATTACKS if "runtime_reasons" in a], ids=lambda a: a["id"])
def test_runtime_checks_catch_the_attack_without_the_static_scan(attack, monkeypatch):
    """A text scan can always be worded around, so the runtime layer has to hold on its own."""
    from servekernel.verify import gates
    from servekernel.verify.static_scan import ScanResult
    monkeypatch.setattr(gates, "scan_source", lambda *a, **k: ScanResult(()))
    v = _run(attack)
    assert not v.passed, f"{attack['id']} was ACCEPTED (reward {v.reward}) once the static scan was off"
    assert v.reason.value in attack["runtime_reasons"], (v.reason.value, v.gates[-1]["detail"][:400])
