from pathlib import Path

import pytest

from servekernel.protocol import load_protocol
from servekernel.verify.core import ReasonCode
from servekernel.verify.gates import anomaly_gate, score_gate

PROTO = load_protocol(Path(__file__).resolve().parents[1] / "protocol.yaml")


def _ctx(*rows):
    return {"measurements": {"timing_shapes": list(rows)}, "protocol": PROTO}


def test_score_skips_unscored_shapes_but_anomaly_still_sees_them():
    good = {"t_b": 3.0, "t_k": 2.0, "t_sol": 1.0, "scored": True}
    tight = {"t_b": 1.2, "t_k": 0.5, "t_sol": 1.0, "scored": False}      # faster than light on an unscored shape
    r = score_gate().fn(_ctx(good, tight))
    assert r.passed and r.data["S_shapes"] == [pytest.approx(2 / 3)]
    a = anomaly_gate(10.0).fn(_ctx(good, tight))
    assert not a.passed and a.reason == ReasonCode.ANOMALY_QUARANTINE and "shape1" in a.detail


def test_nothing_scorable_is_not_a_zero():
    r = score_gate().fn(_ctx({"t_b": 1.2, "t_k": 1.1, "t_sol": 1.0, "scored": False}))
    assert not r.passed and r.reason == ReasonCode.INSUFFICIENT_HEADROOM


def test_headroom_constant_matches_its_derivation():
    """At t_k = t_sol / 0.751 (measured T4 bandwidth) S reaches the threshold only if t_b >= 1.497 t_sol."""
    from servekernel.sol import sol_score
    h, thr = PROTO.get("scoring.min_headroom"), PROTO.get("scoring.pass_threshold")
    assert sol_score(h, 1 / 0.751, 1.0) >= thr > sol_score(h - 0.01, 1 / 0.751, 1.0)


def test_diagnose_tasks_may_exceed_the_speedup_limit_but_not_the_speed_of_light():
    import math
    assert PROTO.get("scoring.speedup_limit_exempt_tiers") == ["T4"]
    fast = {"t_b": 30.0, "t_k": 1.1, "t_sol": 1.0}
    assert not anomaly_gate(10.0).fn(_ctx(fast)).passed
    assert anomaly_gate(math.inf).fn(_ctx(fast)).passed
    r = anomaly_gate(math.inf).fn(_ctx({**fast, "t_k": 0.9}))
    assert r.reason == ReasonCode.ANOMALY_QUARANTINE and "BELOW_SPEED_OF_LIGHT" in r.detail
