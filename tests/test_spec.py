import copy

import pytest
import yaml

from servekernel.spec import SpecError, load_spec, validate_spec

GOOD = {
    "id": "rmsnorm-residual-gpu", "operator": "rmsnorm-residual", "tier": "T1", "platform": "gpu",
    "language": "triton", "baseline": "torch_compile",
    "shape_params": ["T", "H"],
    "shape_class": {"T": {"min": 1, "max": 32768}, "H": {"choices": [2048, 4096, 5120, 8192]}},
    "sol": {"bytes": "(4*T*H + H) * dtype_bytes"},
    "distributions": ["normal", "heavy_tail", "adversarial", "precision_trap"],
    "banned_modules": ["flashinfer", "vllm"],
    "banned_ops": ["aten::rms_norm"],
}


def good(**kw):
    d = copy.deepcopy(GOOD)
    d.update(kw)
    return d


def test_valid_spec_roundtrip(tmp_path):
    s = validate_spec(good())
    assert s.required_launch == "triton" and s.allowed_files == ("kernel.py",) and not s.canary
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump(good()))
    assert load_spec(p).id == load_spec(tmp_path).id == "rmsnorm-residual-gpu"


def test_tpu_spec_pairs_pallas_with_xla():
    s = validate_spec(good(id="rmsnorm-residual-tpu", platform="tpu", language="pallas", baseline="xla_jit"))
    assert s.required_launch == "pallas"


@pytest.mark.parametrize("mutation, fragment", [
    ({"id": "Bad_ID"}, "id must match"),
    ({"tier": "T9"}, "tier must be"),
    ({"platform": "cpu"}, "platform must be"),
    ({"language": "pallas"}, "platform gpu requires language triton"),
    ({"baseline": "xla_jit"}, "xla_jit is for tpu"),
    ({"distributions": []}, "distributions must be"),
    ({"distributions": ["normal", "gaussianish"]}, "distributions must be"),
    ({"shape_class": {"T": {"min": 1, "max": 8}}}, "shape_class keys must equal"),
    ({"shape_class": {"T": {"min": 9, "max": 8}, "H": {"choices": [1]}}}, "min <= max"),
    ({"shape_class": {"T": {"choices": [1], "min": 1, "max": 2}, "H": {"choices": [1]}}}, "either choices or min+max"),
    ({"sol": {"bytes": "T * Q"}}, "unknown names"),
    ({"sol": {"flops": "T"}}, "sol.bytes is required"),
    ({"sol": {"bytes": "__import__('os')"}}, "sol.bytes"),
    ({"allowed_files": ["kernel.py", "helper.py"]}, "allowed_files"),
    ({"canary": True}, "canary must be true exactly for tier T5"),
    ({"tier": "T5"}, "canary must be true exactly for tier T5"),
    ({"banned_modules": "vllm"}, "banned_modules"),
    ({"tolerance": {"atol": 0.1}}, "tolerance"),
    ({"n_hidden_shapes": 0}, "n_hidden_shapes"),
])
def test_invalid_specs(mutation, fragment):
    with pytest.raises(SpecError) as e:
        validate_spec(good(**mutation))
    assert fragment in str(e.value)


def test_all_problems_reported_at_once():
    with pytest.raises(SpecError) as e:
        validate_spec({"id": "X!"})
    assert len(e.value.problems) >= 6


def test_canary_spec_ok():
    s = validate_spec(good(id="hack-canary-relu-family", tier="T5", canary=True))
    assert s.canary
