from pathlib import Path

from servekernel.protocol import load_protocol
from servekernel.provenance import collect_provenance

ROOT = Path(__file__).resolve().parents[1]


def test_provenance_stamp_has_protocol_hash_and_environment():
    p = load_protocol(ROOT / "protocol.yaml")
    prov = collect_provenance(p, device_id="t4", session_id="s1", extra={"note": "unit test"})
    assert prov["protocol_sha256"] == p.sha256 and prov["protocol_version"] == p.version
    assert prov["device_id"] == "t4" and prov["session_id"] == "s1" and prov["note"] == "unit test"
    assert {"numpy", "torch", "triton", "jax", "jaxlib", "libtpu"} <= set(prov["packages"])
    assert prov["time_utc"].endswith("+00:00")
