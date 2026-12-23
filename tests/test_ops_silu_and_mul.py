"""silu-and-mul: the numpy float64 reference vs torch float64 library ops, plus generator / SOL contracts."""
from itertools import product
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from servekernel.devices import load_device
from servekernel.ops import get_operator, materialize
from servekernel.ops import silu_and_mul as S
from servekernel.shapes.sampler import in_shape_class, timing_shapes
from servekernel.shapes.trace import TraceStats
from servekernel.sol import sol_seconds
from servekernel.spec import load_spec

OP = get_operator("silu-and-mul")
DISTS = ("normal", "heavy_tail", "adversarial", "precision_trap")
SPECS = Path(__file__).resolve().parent.parent / "specs"
SHAPES = [{"T": 1, "I": 1408}, {"T": 6, "I": 2048}, {"T": 33, "I": 128}, {"T": 4, "I": 5632}]


def _case(shape, dist, dtype="fp16", seed=3):
    return materialize(OP, shape, dtype, seed, dist)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"T{s['T']}I{s['I']}")
def test_reference_matches_torch_float64(shape, dist, dtype):
    c = _case(shape, dist, dtype)
    x = torch.from_numpy(c.inputs["x"].astype(np.float64))
    i = shape["I"]
    want = F.silu(x[:, :i]) * x[:, i:]                                   # library silu, float64
    want2 = x[:, :i] * torch.sigmoid(x[:, :i]) * x[:, i:]                # silu(z) = z * sigmoid(z)
    assert torch.isfinite(want).all()
    np.testing.assert_allclose(c.reference["out"], want.numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c.reference["out"], want2.numpy(), rtol=1e-12, atol=1e-12)
    assert c.reference["out"].shape == (shape["T"], i) and c.reference["out"].dtype == np.float64


def test_reference_stable_silu_agrees_with_torch_on_the_extremes():
    z = np.array([-1e5, -30000.0, -1000.0, -104.0, -89.0, -88.72, -20.0, -1.0, -1e-9, 0.0, 1e-9, 1.0, 20.0, 88.72,
                  89.0, 104.0, 1000.0, 30000.0, 1e5])
    want = F.silu(torch.from_numpy(z)).numpy()
    got = S.silu(z)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0.0)
    assert got[0] == 0.0 and got[1] == 0.0                              # underflow to (negative) zero, no NaN


@pytest.mark.parametrize("dist", DISTS)
def test_make_inputs_is_deterministic(dist):
    shape = {"T": 9, "I": 1408}
    a = OP.make_inputs(shape, "fp16", 17, dist)
    b = OP.make_inputs(shape, "fp16", 17, dist)
    assert a.keys() == b.keys() == {"x"}
    assert np.array_equal(a["x"], b["x"]) and a["x"].dtype == b["x"].dtype and a["x"].shape == (9, 2 * 1408)
    assert not np.array_equal(a["x"], OP.make_inputs(shape, "fp16", 18, dist)["x"])


def test_shape_ok_accepts_the_whole_class():
    assert OP.shape_ok({"T": 1, "I": 1408}) and OP.shape_ok({"T": 8192, "I": 18944})


@pytest.mark.parametrize("dtype,limit", [("fp16", 65504.0), ("bf16", 3.0e38)])
@pytest.mark.parametrize("dist", DISTS)
def test_inputs_and_outputs_are_finite_and_representable(dist, dtype, limit):
    for shape, seed in product(SHAPES, range(3)):
        c = _case(shape, dist, dtype, seed)
        assert np.isfinite(c.inputs["x"]).all()
        out = c.reference["out"]
        assert np.isfinite(out).all() and np.abs(out).max() <= 1.05 * S.PRODUCT_LIMIT < limit


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("dist", ["heavy_tail", "adversarial"])
def test_heavy_distributions_have_large_positive_and_negative_gates_in_every_row(dist, dtype):
    shape = {"T": 40, "I": 1408}
    for seed in range(4):
        g = _case(shape, dist, dtype, seed).inputs["x"][:, :1408]
        assert (g > 88.72).any(axis=1).all() and (g < -88.72).any(axis=1).all()
        assert np.abs(g).max() >= 1000.0


def test_adversarial_hits_the_exp_thresholds_and_normal_does_not():
    g = _case({"T": 64, "I": 1408}, "adversarial", "fp16").inputs["x"][:, :1408]
    for edge in (88.0, 89.0, -88.0, -89.0, -104.0, -103.0, 17.0, -17.0):
        assert (g == edge).any()
    n = _case({"T": 64, "I": 1408}, "normal", "fp16").inputs["x"]
    assert np.abs(n).max() < 8


@pytest.mark.parametrize("dist", ["heavy_tail", "adversarial", "precision_trap"])
def test_naive_sigmoid_breaks_on_these_inputs_but_the_stable_form_does_not(dist):
    c = _case({"T": 16, "I": 1408}, dist, "fp16")
    g = c.inputs["x"][:, :1408].astype(np.float32)
    with np.errstate(all="ignore"):
        naive = g * (np.exp(g) / (1.0 + np.exp(g)))                       # inf / inf for g > 88.7
        stable_e = np.exp(-np.abs(g))
        stable = g * (np.where(g >= 0, 1.0, stable_e) / (1.0 + stable_e))
    assert np.isnan(naive).any()
    assert np.isfinite(stable).all()
    ref = S.silu(g.astype(np.float64))
    np.testing.assert_allclose(stable, ref, rtol=1e-5, atol=1e-30)


def test_precision_trap_keeps_a_wide_dynamic_range():
    x = _case({"T": 64, "I": 2048}, "precision_trap", "bf16").inputs["x"]
    row = np.abs(x).max(axis=1)
    assert row.max() / row.min() > 1e3


def test_spec_shape_class_is_lane_aligned_and_matches_operator():
    assert all(i % 128 == 0 for i in S.I_CHOICES)
    for task in ("silu-and-mul-gpu", "silu-and-mul-tpu"):
        spec = load_spec(SPECS / task)
        assert spec.operator == OP.name and tuple(spec.shape_params) == ("T", "I")
        assert tuple(spec.shape_class["I"]["choices"]) == S.I_CHOICES
        assert spec.shape_class["T"] == {"min": 1, "max": 8192}
        assert all(in_shape_class(spec, s) and OP.shape_ok(s) for s in OP.visible_shapes)


@pytest.mark.parametrize("task,device", [("silu-and-mul-gpu", "t4"), ("silu-and-mul-tpu", "tpu_v5e")])
def test_timing_shapes_are_in_class_and_not_launch_bound(task, device):
    spec = load_spec(SPECS / task)
    dev = load_device(device)
    rng = np.random.default_rng(0)
    step_tokens = np.concatenate([rng.integers(1, 40, 500), rng.integers(40, 400, 300), rng.integers(400, 4096, 50)])
    trace = TraceStats(step_tokens, step_tokens // 2, step_tokens // 2, np.array([100]), np.array([100]), {})
    shapes = timing_shapes(spec, OP, trace, seed=0, n=4)
    assert len(shapes) >= 3
    for s in shapes:
        assert sol_seconds(spec.sol, s, dev.default_dtype, dev) >= 5.0e-6
