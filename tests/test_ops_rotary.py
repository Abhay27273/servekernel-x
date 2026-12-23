"""rotary: the numpy float64 reference vs independent torch implementations, plus generator / SOL contracts."""
from itertools import product
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from servekernel.devices import load_device
from servekernel.ops import get_operator, materialize
from servekernel.ops import rotary as R
from servekernel.shapes.sampler import in_shape_class, timing_shapes
from servekernel.shapes.trace import TraceStats
from servekernel.sol import sol_seconds
from servekernel.spec import load_spec

OP = get_operator("rotary")
DISTS = ("normal", "heavy_tail", "adversarial", "precision_trap")
SPECS = Path(__file__).resolve().parent.parent / "specs"
SHAPES = [
    {"T": 1, "Hq": 8, "Hk": 1, "D": 64},
    {"T": 7, "Hq": 8, "Hk": 2, "D": 64},
    {"T": 5, "Hq": 16, "Hk": 4, "D": 128},
    {"T": 12, "Hq": 40, "Hk": 8, "D": 128},
]


def _vllm_neox(x, cos_sin, positions):
    """vLLM `RotaryEmbedding.forward_native` / `_apply_rotary_emb` (is_neox_style=True): chunk, mul, cat."""
    cos, sin = cos_sin[positions.long()].chunk(2, dim=-1)               # [T, half] each
    cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)                      # broadcast over heads
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def _complex(x, cos_sin, positions):
    """Same rotation as a complex multiplication (x1 + i x2) * (cos + i sin): shares no code with the above."""
    half = x.shape[-1] // 2
    rows = cos_sin[positions.long()]
    rot = torch.complex(rows[:, None, :half], rows[:, None, half:])
    z = torch.complex(x[..., :half], x[..., half:]) * rot
    return torch.cat((z.real, z.imag), dim=-1)


def _interleaved(x, cos_sin, positions):
    """GPT-J style (pairs 2j, 2j+1): the layout the operator must NOT use."""
    half = x.shape[-1] // 2
    rows = cos_sin[positions.long()]
    cos, sin = rows[:, None, :half], rows[:, None, half:]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2], out[..., 1::2] = x1 * cos - x2 * sin, x2 * cos + x1 * sin
    return out


def _case(shape, dist, dtype="fp16", seed=3):
    return materialize(OP, shape, dtype, seed, dist)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"T{s['T']}Hq{s['Hq']}Hk{s['Hk']}D{s['D']}")
def test_reference_matches_torch_float64(shape, dist, dtype):
    c = _case(shape, dist, dtype)
    pos = torch.from_numpy(c.inputs["positions"])
    cs = torch.from_numpy(c.inputs["cos_sin_cache"].astype(np.float64))
    for name, out in (("q", "q_out"), ("k", "k_out")):
        x = torch.from_numpy(c.inputs[name].astype(np.float64))
        want_a, want_b = _vllm_neox(x, cs, pos), _complex(x, cs, pos)
        np.testing.assert_allclose(want_a.numpy(), want_b.numpy(), rtol=1e-12, atol=1e-9)   # torch impls agree
        np.testing.assert_allclose(c.reference[out], want_a.numpy(), rtol=1e-12, atol=1e-9)
        assert c.reference[out].shape == c.inputs[name].shape and c.reference[out].dtype == np.float64


def test_reference_is_not_the_interleaved_layout():
    c = _case(SHAPES[2], "normal")
    pos = torch.from_numpy(c.inputs["positions"])
    cs = torch.from_numpy(c.inputs["cos_sin_cache"].astype(np.float64))
    x = torch.from_numpy(c.inputs["q"].astype(np.float64))
    assert np.abs(c.reference["q_out"] - _interleaved(x, cs, pos).numpy()).max() > 0.1


@pytest.mark.parametrize("d", [64, 128])
def test_cos_sin_cache_matches_vllm_formula(d):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2, dtype=torch.float64) / d))            # vLLM _compute_inv_freq
    freqs = torch.einsum("i,j->ij", torch.arange(R.MAX_POS, dtype=torch.float64), inv_freq)   # _compute_cos_sin_cache
    want = torch.cat((freqs.cos(), freqs.sin()), dim=-1).numpy()
    np.testing.assert_allclose(R.cos_sin_cache(d), want, rtol=0, atol=1e-12)
    for dist in DISTS:                                       # the table does not depend on the distribution or seed
        a = OP.make_inputs({"T": 3, "Hq": 8, "Hk": 2, "D": d}, "fp16", 1, dist)["cos_sin_cache"]
        b = OP.make_inputs({"T": 9, "Hq": 16, "Hk": 4, "D": d}, "fp16", 99, "normal")["cos_sin_cache"]
        assert np.array_equal(a, b) and a.shape == (R.MAX_POS, d)


@pytest.mark.parametrize("dist", DISTS)
def test_make_inputs_is_deterministic(dist):
    shape = {"T": 21, "Hq": 16, "Hk": 4, "D": 128}
    a = OP.make_inputs(shape, "fp16", 17, dist)
    b = OP.make_inputs(shape, "fp16", 17, dist)
    assert a.keys() == b.keys() == {"positions", "q", "k", "cos_sin_cache"}
    for key in a:
        assert np.array_equal(a[key], b[key]) and a[key].dtype == b[key].dtype
    c = OP.make_inputs(shape, "fp16", 18, dist)
    assert not np.array_equal(a["q"], c["q"]) and not np.array_equal(a["positions"], c["positions"])


def test_shape_ok_is_the_gqa_constraint():
    assert all(OP.shape_ok({"Hq": hq, "Hk": hk}) for hq, hk in product(R.HQ_CHOICES, R.HK_CHOICES))
    assert not OP.shape_ok({"Hq": 4, "Hk": 8})          # more kv heads than query heads
    assert not OP.shape_ok({"Hq": 12, "Hk": 8})         # group size is not an integer
    assert OP.shape_ok({"Hq": 12, "Hk": 4}) and OP.shape_ok({"Hq": 8, "Hk": 8})
    with pytest.raises(ValueError):
        materialize(OP, {"T": 2, "Hq": 12, "Hk": 8, "D": 64}, "fp16", 0, "normal")


@pytest.mark.parametrize("t", [1, 2, 3, 4, 5, 6, 7, 50, 1000, 8191, 8192])
def test_positions_valid_with_repeats_and_boundaries(t):
    for seed in range(12):
        pos = R.make_positions(t, seed)
        assert pos.dtype == np.int32 and pos.shape == (t,)
        assert pos.min() >= 0 and pos.max() < R.MAX_POS
        distinct = len(np.unique(pos))
        assert t - 2 <= distinct <= t                      # the SOL formula relies on >= T-2 distinct rows
        if t >= 4:
            assert distinct < t                            # repeated positions are always present
        if t >= 2:
            assert pos.min() == 0 and pos.max() == R.MAX_POS - 1
        assert np.array_equal(pos, R.make_positions(t, seed))
    assert len({tuple(R.make_positions(t, s)) for s in range(12)}) > (1 if t > 3 else 0)


def test_positions_are_not_trivially_ordered():
    pos = R.make_positions(300, 5)
    assert not np.array_equal(pos, np.sort(pos)) and not np.array_equal(pos, np.arange(300))


@pytest.mark.parametrize("dtype,limit", [("fp16", 65504.0), ("bf16", 3.0e38)])
@pytest.mark.parametrize("dist", DISTS)
def test_inputs_and_outputs_are_finite_and_representable(dist, dtype, limit):
    for shape in SHAPES:
        c = _case(shape, dist, dtype)
        for name in ("q", "k", "cos_sin_cache"):
            assert np.isfinite(c.inputs[name]).all()
        for name in ("q_out", "k_out"):
            assert np.isfinite(c.reference[name]).all() and np.abs(c.reference[name]).max() < limit


def _emulated(c, dt):
    """The rotation with every multiply / add rounded to `dt` (what a kernel doing low-precision math computes)."""
    pos = torch.from_numpy(c.inputs["positions"])
    rows = torch.from_numpy(c.inputs["cos_sin_cache"])[pos.long()].to(dt)
    half = rows.shape[-1] // 2
    cos, sin = rows[:, None, :half], rows[:, None, half:]
    out = {}
    for name, o in (("q", "q_out"), ("k", "k_out")):
        x = torch.from_numpy(c.inputs[name]).to(dt)
        x1, x2 = x[..., :half], x[..., half:]
        out[o] = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).float().numpy()
    return out


def _mismatch(c, got, tol):
    n = 0
    for name in ("q_out", "k_out"):
        ref = c.reference[name]
        n += int((np.abs(got[name].astype(np.float64) - ref) > tol["atol"] + tol["rtol"] * np.abs(ref)).sum())
    return n


@pytest.mark.parametrize("dtype,dt", [("fp16", torch.float16), ("bf16", torch.bfloat16)])
def test_precision_trap_catches_low_precision_arithmetic_but_not_fp32(dtype, dt):
    tol = load_device({"fp16": "t4", "bf16": "tpu_v5e"}[dtype]).tolerance[dtype]
    shape = {"T": 64, "Hq": 16, "Hk": 4, "D": 128}
    c = _case(shape, "precision_trap", dtype, seed=2)
    assert _mismatch(c, _emulated(c, dt), tol) > 0                       # math in the 16-bit dtype fails the gate
    assert _mismatch(c, _emulated(c, torch.float32), tol) == 0           # fp32 math (one final rounding) passes
    normal = _case(shape, "normal", dtype, seed=2)
    assert _mismatch(normal, _emulated(normal, torch.float32), tol) == 0


def _bytes_needed(shape, positions, dtype_bytes):
    """Exact minimal HBM traffic: q, k read once, q_out, k_out written once, DISTINCT cos/sin rows, positions."""
    t, hq, hk, d = shape["T"], shape["Hq"], shape["Hk"], shape["D"]
    return 2 * t * (hq + hk) * d * dtype_bytes + len(np.unique(positions)) * d * dtype_bytes + 4 * t


@pytest.mark.parametrize("task", ["rotary-gpu", "rotary-tpu"])
def test_sol_bytes_is_a_lower_bound_for_every_generated_input(task):
    spec = load_spec(SPECS / task)
    from servekernel.safe_expr import eval_expr
    for t, (hq, hk, d), seed in product([1, 2, 3, 4, 5, 6, 9, 130, 1000], [(8, 1, 64), (40, 8, 128), (16, 4, 64)],
                                        range(6)):
        shape = {"T": t, "Hq": hq, "Hk": hk, "D": d}
        got = eval_expr(spec.sol["bytes"], {**shape, "dtype_bytes": 2})
        assert 0 < got <= _bytes_needed(shape, R.make_positions(t, seed), 2)


@pytest.mark.parametrize("task", ["rotary-gpu", "rotary-tpu"])
def test_spec_shape_class_matches_operator_and_visible_shapes(task):
    spec = load_spec(SPECS / task)
    assert spec.operator == OP.name and tuple(spec.shape_params) == ("T", "Hq", "Hk", "D")
    assert tuple(spec.shape_class["Hq"]["choices"]) == R.HQ_CHOICES
    assert tuple(spec.shape_class["Hk"]["choices"]) == R.HK_CHOICES
    assert tuple(spec.shape_class["D"]["choices"]) == R.D_CHOICES
    assert spec.shape_class["T"] == {"min": 1, "max": R.MAX_POS}
    assert all(in_shape_class(spec, s) and OP.shape_ok(s) for s in OP.visible_shapes)


@pytest.mark.parametrize("task,device", [("rotary-gpu", "t4"), ("rotary-tpu", "tpu_v5e")])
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
