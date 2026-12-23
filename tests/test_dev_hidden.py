"""Found by the first real Kaggle T4 run: `full` mode with the built-in dev hidden set has no timing shapes (they are
trace-derived), so it spent minutes on correctness and then failed. These tests pin the three consequences:
fail at once, generate a dev set with timing shapes on the trusted side, and keep calling it a dev set."""
import json
from pathlib import Path

import pytest

from servekernel.cli import main as cli_main
from servekernel.protocol import load_protocol
from servekernel.task import load_task
from servekernel.verify.run import DEV_SEED, VerifyConfig, is_dev_hidden, verify_submission

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "specs" / "rmsnorm-residual-gpu"
PROTO = load_protocol(ROOT / "protocol.yaml")


def test_is_dev_hidden_distinguishes_private_sets_from_the_public_seed():
    assert is_dev_hidden(None)
    assert is_dev_hidden({"seed_commitment": "x", "dev": True})
    assert not is_dev_hidden({"seed_commitment": "x"})
    assert not is_dev_hidden({"seed_commitment": "x", "dev": False})


def test_full_mode_without_timing_shapes_fails_before_any_work(tmp_path):
    kernel = tmp_path / "kernel.py"
    kernel.write_text("def kernel(*a):\n    raise AssertionError('must never be reached')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="trace-derived timing shapes"):
        verify_submission(load_task(TASK), kernel, PROTO, VerifyConfig(device_id="t4", mode="full"))
    # a supplied set that has correctness cases but no timing shapes is refused the same way
    hidden = {"task": "rmsnorm-residual-gpu", "seed_commitment": "c", "correctness": [], "timing": []}
    with pytest.raises(ValueError, match="gen-hidden"):
        verify_submission(load_task(TASK), kernel, PROTO, VerifyConfig(device_id="t4", mode="full", hidden=hidden))


def test_gen_hidden_with_the_dev_seed_is_flagged_dev_and_has_timing_shapes(tmp_path, capsys):
    out_dev, out_private = tmp_path / "dev.json", tmp_path / "private.json"
    assert cli_main(["gen-hidden", str(TASK), "--seed", DEV_SEED, "--out", str(out_dev)]) == 0
    assert cli_main(["gen-hidden", str(TASK), "--seed", "some-private-seed", "--out", str(out_private)]) == 0
    dev, private = (json.loads(p.read_text(encoding="utf-8")) for p in (out_dev, out_private))
    assert dev["dev"] is True and "dev" not in private
    assert dev["timing"] and private["timing"]
    assert is_dev_hidden(dev) and not is_dev_hidden(private)
    capsys.readouterr()
