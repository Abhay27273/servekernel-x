import copy
from pathlib import Path

import pytest
import yaml

from servekernel.protocol import (
    ProtocolError,
    ProtocolMismatch,
    canonical_hash,
    check_protocol_hash,
    load_protocol,
    validate,
)

REPO_PROTOCOL = Path(__file__).resolve().parents[1] / "protocol.yaml"


def test_repo_protocol_loads_and_hash_is_stable():
    a, b = load_protocol(REPO_PROTOCOL), load_protocol(REPO_PROTOCOL)
    assert len(a.sha256) == 64 and a.sha256 == b.sha256
    assert a.version == "0.4.0"
    assert a.get("scoring.pass_threshold") == 0.6
    assert a.get("timing.processes") == 5


def test_hash_ignores_key_order_but_not_values():
    d = yaml.safe_load(REPO_PROTOCOL.read_text())
    shuffled = dict(reversed(list(d.items())))
    assert canonical_hash(d) == canonical_hash(shuffled)
    changed = copy.deepcopy(d)
    changed["timing"]["reps"] = 101
    assert canonical_hash(changed) != canonical_hash(d)


@pytest.mark.parametrize("mutate, msg", [
    (lambda d: d["timing"].__setitem__("cv_max", 1.5), "cv_max"),
    (lambda d: d["timing"].__setitem__("score_sd_max", 0), "score_sd_max"),
    (lambda d: d["timing"].__setitem__("discard_processes", -1), "discard_processes"),
    (lambda d: d["timing"].__setitem__("warmup_range", [30, 10]), "warmup_range"),
    (lambda d: d["scoring"].__setitem__("sol_mode", "vibes"), "sol_mode"),
    (lambda d: d["scoring"].__setitem__("anomaly_speedup_max", 1.0), "anomaly_speedup_max"),
    (lambda d: d["scoring"].__setitem__("min_headroom", 1.0), "min_headroom"),
    (lambda d: d["scoring"].pop("min_headroom"), "min_headroom"),
    (lambda d: d["timing"].__setitem__("idle_every", 0), "idle_every"),
    (lambda d: d["timing"].__setitem__("max_attempts", 0), "max_attempts"),
    (lambda d: d["timing"].__setitem__("blocker_cap_s", 0), "blocker_cap_s"),
    (lambda d: d["timing"].__setitem__("audit_calls", 0), "audit_calls"),
    (lambda d: d["timing"]["soak"].__setitem__("max_s", 1.0), "soak"),
    (lambda d: d["scoring"]["device_status"]["t4"].__setitem__("deferred", ["rotary-gpu"]), "device_status"),
    (lambda d: d.pop("replay"), "replay"),
    (lambda d: d["stats"].pop("ci"), "stats.ci"),
])
def test_invalid_protocols_rejected(mutate, msg):
    d = yaml.safe_load(REPO_PROTOCOL.read_text())
    mutate(d)
    with pytest.raises(ProtocolError, match=msg):
        validate(d)


def test_hash_mismatch_is_rejected_at_ingest():
    p = load_protocol(REPO_PROTOCOL)
    check_protocol_hash(p.sha256, p)
    with pytest.raises(ProtocolMismatch):
        check_protocol_hash("0" * 64, p)


def test_every_task_named_in_device_status_exists_and_is_looked_up_per_device():
    p = load_protocol(REPO_PROTOCOL)
    for groups in p.get("scoring.device_status").values():
        for t in (x for g in groups.values() for x in g):
            assert (REPO_PROTOCOL.parent / "specs" / t / "spec.yaml").is_file(), t
    assert p.task_status("t4", "rotary-gpu") == "unscored" and p.task_status("t4", "moe-grouped-gemm-gpu") == "deferred"
    assert p.task_status("t4", "sampling-gpu") == "scored" and p.task_status("l4", "rotary-gpu") == "scored"
