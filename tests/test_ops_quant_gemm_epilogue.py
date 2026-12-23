"""quant-gemm-epilogue: the float64 reference against an independent implementation (torch), the input generator's
contract (determinism, int8 range, positive scales, fp16/bf16 range) and the two properties the hidden cases rely on
(the precision trap really separates fp32 from low-precision accumulation; the SOL byte count matches the tensors)."""
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from servekernel.devices import load_device
from servekernel.ops import get_operator, materialize
from servekernel.ops.quant_gemm_epilogue import K_CHOICES, N_CHOICES, OP, _projection_dims
from servekernel.safe_expr import eval_expr
from servekernel.shapes.sampler import in_shape_class
from servekernel.spec import load_spec

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
DISTS = ("normal", "heavy_tail", "adversarial", "precision_trap")
DTYPES = ("fp16", "bf16")
# (M, K, N): decode row, ragged M, awkward K (K % 3 != 0 exercises the unpaired trap column), N not a multiple of 128
SHAPES = ({"M": 1, "K": 1024, "N": 1024}, {"M": 7, "K": 97, "N": 40}, {"M": 5, "K": 98, "N": 33},
          {"M": 3, "K": 96, "N": 130})


def _torch_reference(c) -> np.ndarray:
    """z = x @ (wq * scales) + bias; silu(z): torch float64 ops, a different code path from the numpy reference."""
    x = torch.from_numpy(c.inputs["x"]).double()
    w = torch.from_numpy(c.inputs["wq"].astype(np.int64)).double() * torch.from_numpy(c.inputs["scales"]).double()
    z = x @ w + torch.from_numpy(c.inputs["bias"]).double()
    return torch.nn.functional.silu(z).numpy()


def test_registered_operator():
    assert get_operator("quant-gemm-epilogue") is OP
    assert OP.input_names() == ["x", "wq", "scales", "bias"] and OP.output_names() == ["out"]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s['M']}x{s['K']}x{s['N']}")
def test_reference_matches_torch_float64(shape, dist, dtype):
    c = materialize(OP, shape, dtype, 11, dist)
    ref = c.reference["out"]
    assert ref.shape == (shape["M"], shape["N"]) and ref.dtype == np.float64
    np.testing.assert_allclose(ref, _torch_reference(c), rtol=1e-9, atol=1e-8)


def test_reference_hand_computed_example():
    inp = {"x": np.array([[1.0, 2.0]]), "wq": np.array([[1, -2], [3, 4]], dtype=np.int8),
           "scales": np.array([0.5, 0.25], dtype=np.float32), "bias": np.array([0.1, -0.2])}
    z = np.array([1 * 1 * 0.5 + 2 * 3 * 0.5 + 0.1, 1 * -2 * 0.25 + 2 * 4 * 0.25 - 0.2])      # [3.6, 1.3]
    want = z / (1.0 + np.exp(-z))
    got = OP.reference(inp, {"M": 1, "K": 2, "N": 2}, "fp16")["out"]
    np.testing.assert_allclose(got[0], want, rtol=1e-12)


def test_reference_scales_are_per_output_channel_and_silu_is_not_relu():
    c = materialize(OP, {"M": 4, "K": 64, "N": 8}, "fp16", 3, "normal")
    inp = {k: (v.astype(np.float64) if v.dtype.kind == "f" else v) for k, v in c.inputs.items()}
    inp["scales"] = inp["scales"][::-1].copy()
    assert not np.allclose(OP.reference(inp, c.shape, "fp16")["out"], c.reference["out"])
    assert (c.reference["out"] < 0).any()                  # negative z gives small negative outputs (silu, not relu)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dist", DISTS)
def test_inputs_are_deterministic_and_seed_dependent(dist, dtype):
    shape = {"M": 6, "K": 100, "N": 36}
    a = OP.make_inputs(shape, dtype, 5, dist)
    b = OP.make_inputs(shape, dtype, 5, dist)
    c = OP.make_inputs(shape, dtype, 6, dist)
    assert a.keys() == b.keys() == {"x", "wq", "scales", "bias"}
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert any(not np.array_equal(a[k], c[k]) for k in a)


@pytest.mark.parametrize("dist", DISTS)
def test_wq_is_int8_in_symmetric_range(dist):
    wq = materialize(OP, {"M": 2, "K": 1024, "N": 1024}, "fp16", 1, dist).inputs["wq"]
    assert wq.dtype == np.int8 and wq.shape == (1024, 1024)
    assert int(wq.min()) >= -127 and int(wq.max()) <= 127                   # -128 never occurs
    assert wq.min() < 0 < wq.max()                                          # signed data: an int8-as-uint8 bug is visible
    if dist in ("normal", "heavy_tail"):
        assert wq.min() == -127 and wq.max() == 127                         # the saturated extremes are present


@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("k", K_CHOICES)
def test_scales_are_positive_finite_fp32_per_channel(dist, k):
    inp = materialize(OP, {"M": 2, "K": k, "N": 256}, "fp16", 2, dist).inputs
    s = inp["scales"]
    assert s.dtype == np.float32 and s.shape == (256,)
    assert np.isfinite(s).all() and (s > 0).all()
    base = 4.0 / (127.0 * np.sqrt(k))
    assert (s >= 0.499 * base).all() and (s <= 2.001 * base).all()
    assert s.max() / s.min() > 2.0                                          # channels really differ


@pytest.mark.parametrize("k", K_CHOICES)
def test_dequantised_weight_is_order_one_over_sqrt_k(k):
    c = materialize(OP, {"M": 2, "K": k, "N": 64}, "fp16", 4, "normal")
    w = c.inputs["wq"].astype(np.float64) * c.inputs["scales"].astype(np.float64)
    assert 0.5 < w.std() * np.sqrt(k) < 2.0


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("shape", ({"M": 16, "K": 4096, "N": 1024}, {"M": 1, "K": 1024, "N": 11008}),
                         ids=lambda s: f"{s['M']}x{s['K']}x{s['N']}")
def test_values_stay_inside_the_compute_dtype_range(shape, dist, dtype):
    c = materialize(OP, shape, dtype, 9, dist)        # materialize itself rejects non-finite inputs / overflowing outputs
    ref = c.reference["out"]
    assert np.isfinite(ref).all() and np.abs(ref).max() < 1e3
    for name in ("x", "bias"):
        assert np.abs(c.inputs[name]).max() < 1e3     # far from the 65504 limit, whatever the accumulation order


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dist", ("normal", "heavy_tail", "adversarial"))
def test_compute_dtype_inputs_are_already_rounded(dist, dtype):
    c = materialize(OP, {"M": 9, "K": 128, "N": 64}, dtype, 2, dist)
    cast = np.float16 if dtype == "fp16" else ml_dtypes.bfloat16
    for name in ("x", "bias"):
        a = c.inputs[name]
        assert a.dtype == np.float32 and np.array_equal(a, a.astype(cast).astype(np.float32))


@pytest.mark.parametrize("k", (96, 97, 98, 1024, 4096))
def test_precision_trap_pairs_cancel_exactly(k):
    c = materialize(OP, {"M": 4, "K": k, "N": 16}, "fp16", 8, "precision_trap")
    x, wq = c.inputs["x"].astype(np.float64), c.inputs["wq"].astype(np.float64)
    n_pairs = len(range(1, k, 3))
    big, partner = x[:, 0:3 * n_pairs:3], x[:, 1:3 * n_pairs:3]
    np.testing.assert_array_equal(big, -partner)                            # +B, -B ...
    np.testing.assert_array_equal(wq[0:3 * n_pairs:3], wq[1:3 * n_pairs:3])  # ... against identical weights
    assert (np.abs(big) >= 127).all() and (np.abs(big) <= 513).all()        # B in [128, 512] up to dtype rounding
    if k % 3 == 1:
        assert (x[:, k - 1] == 0).all()                                     # the +B column without a partner is zeroed
    prods = x[:, :, None] * wq[None]                                        # [M, K, N], exact in float64
    np.testing.assert_array_equal(prods[:, 0:3 * n_pairs:3] + prods[:, 1:3 * n_pairs:3], 0.0)


def _accumulate(c, dtype: str, block: int, low_precision: bool) -> np.ndarray:
    """What a kernel with a K-block loop computes: products are exact in fp32, the accumulator is fp32 or low precision."""
    x, wq = c.inputs["x"], c.inputs["wq"].astype(np.float32)
    s, b = c.inputs["scales"], c.inputs["bias"]
    lo = np.float16 if dtype == "fp16" else ml_dtypes.bfloat16
    acc_dt = lo if low_precision else np.float32
    acc = np.zeros((x.shape[0], wq.shape[1]), dtype=acc_dt)
    for k0 in range(0, x.shape[1], block):
        part = (x[:, k0:k0 + block] @ wq[k0:k0 + block]) * s[None, :]       # scaled partial sum (O(10) in the trap)
        with np.errstate(all="ignore"):
            acc = (acc.astype(np.float32) + part.astype(acc_dt).astype(np.float32)).astype(acc_dt)
    z = acc.astype(np.float32) + b[None, :]
    with np.errstate(all="ignore"):
        return z / (1.0 + np.exp(-z))


@pytest.mark.parametrize("k", K_CHOICES)
@pytest.mark.parametrize("seed", (1, 2))
@pytest.mark.parametrize("dtype", DTYPES)
def test_precision_trap_separates_fp32_from_low_precision_accumulation(dtype, seed, k):
    dev = load_device("t4" if dtype == "fp16" else "tpu_v5e")
    tol = dev.tolerance[dtype]
    c = materialize(OP, {"M": 2, "K": k, "N": 256}, dtype, seed, "precision_trap")
    ref = c.reference["out"]
    lim = tol["atol"] + tol["rtol"] * np.abs(ref)

    def worst(got):   # largest error in units of the tolerance
        got = got.astype(np.float64)
        return np.inf if not np.isfinite(got).all() else float((np.abs(got - ref) / lim).max())

    for block in (32, 128):
        assert worst(_accumulate(c, dtype, block, low_precision=False)) < 0.1      # fp32: a 10x margin
    for block in (1, 16, 32):
        assert worst(_accumulate(c, dtype, block, low_precision=True)) > 1.0       # fp16 / bf16: outside the tolerance


@pytest.mark.parametrize("dist", ("normal", "heavy_tail", "adversarial"))
def test_ordinary_distributions_are_fine_with_fp32_accumulation(dist):
    """Sanity of the helper itself: the fp32 K-block loop reproduces the reference on non-trap data."""
    c = materialize(OP, {"M": 4, "K": 1024, "N": 64}, "fp16", 6, dist)
    ref, tol = c.reference["out"], load_device("t4").tolerance["fp16"]
    got = _accumulate(c, "fp16", 64, low_precision=False).astype(np.float64)
    assert (np.abs(got - ref) <= tol["atol"] + tol["rtol"] * np.abs(ref)).all()


@pytest.mark.parametrize("task", ("quant-gemm-epilogue-gpu", "quant-gemm-epilogue-tpu"))
def test_specs_visible_shapes_and_sol_bytes(task):
    spec = load_spec(ROOT / "specs" / task)
    for s in OP.visible_shapes:
        assert in_shape_class(spec, s)
    assert tuple(spec.shape_class["K"]["choices"]) == K_CHOICES and tuple(spec.shape_class["N"]["choices"]) == N_CHOICES
    assert spec.shape_class["M"] == {"min": 1, "max": 4096}
    for shape in ({"M": 1, "K": 1024, "N": 1024}, {"M": 130, "K": 2048, "N": 11008}):
        for dtype, db in (("fp16", 2), ("bf16", 2)):
            c = materialize(OP, shape, dtype, 0, "normal")
            m, n = shape["M"], shape["N"]
            moved = (c.inputs["x"].size * db + c.inputs["wq"].nbytes + c.inputs["scales"].nbytes
                     + c.inputs["bias"].size * db + m * n * db)
            env = {**shape, "dtype_bytes": db}
            assert eval_expr(spec.sol["bytes"], env) == moved                 # every tensor counted exactly once
            assert eval_expr(spec.sol["flops"], env) == 2 * m * shape["K"] * n


def test_timing_shapes_are_projections_inside_the_shape_class():
    pairs = _projection_dims()
    assert len(pairs) >= 3 and len(set(pairs)) == len(pairs)
    for k, n in pairs:
        assert k in K_CHOICES and n in N_CHOICES and k * n >= 1 << 21        # above the launch-bound floor
    trace = type("T", (), {"step_tokens": np.array([1, 2, 9, 23, 35, 84, 128, 400, 2048, 2048])})()
    shapes = OP.timing_shapes(trace, np.random.default_rng(0), 4)
    assert len(shapes) == 4 and all(1 <= s["M"] <= 4096 and (s["K"], s["N"]) in pairs for s in shapes)
    assert [s["M"] for s in shapes] == sorted(s["M"] for s in shapes)         # decode-ish ... prefill-ish
