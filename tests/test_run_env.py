"""The candidate's process must not inherit the parent's secrets (tokens, keys) - only an allow-list."""
import os

from servekernel.verify.run import _child_env


def test_secrets_are_not_forwarded(monkeypatch):
    for k in ("KAGGLE_KEY", "HF_TOKEN", "ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY", "SERVEKERNEL_HIDDEN_SEED"):
        monkeypatch.setenv(k, "s3cret")
    env = _child_env(False, "torch")
    assert not any("s3cret" in v for v in env.values())
    assert "PATH" in env or os.name == "nt"           # the interpreter must still be launchable


def test_cpu_lane_selects_the_interpreters_and_hides_accelerators():
    t = _child_env(True, "torch")
    assert t["TRITON_INTERPRET"] == "1" and t["CUDA_VISIBLE_DEVICES"] == ""
    j = _child_env(True, "jax")
    assert j["JAX_PLATFORMS"] == "cpu"


def test_eager_baseline_switch_is_off_by_default(monkeypatch):
    monkeypatch.setenv("SERVEKERNEL_NO_COMPILE", "1")  # a stray variable in the parent must not weaken a real run
    assert "SERVEKERNEL_NO_COMPILE" not in _child_env(False, "torch")
    assert _child_env(True, "torch", True)["SERVEKERNEL_NO_COMPILE"] == "1"
