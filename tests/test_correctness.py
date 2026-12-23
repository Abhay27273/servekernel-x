import numpy as np
import pytest

from servekernel.ops import Case, OperatorDef, TensorDef, get_operator, materialize
from servekernel.verify.core import ReasonCode
from servekernel.verify.correctness import compare_case

TOL = {"atol": 1e-2, "rtol": 1e-2}


_OUT = (TensorDef("out"),)


def _op(outputs=_OUT, check=None):
    return OperatorDef(name="t", inputs=(TensorDef("x"),), outputs=outputs, make_inputs=lambda *a: {},
                       reference=lambda *a: {}, visible_shapes=({"N": 1},), timing_shapes=lambda *a: [], check=check)


def _case(ref):
    return Case(shape={"N": 4}, dtype="fp16", distribution="normal", seed=0, inputs={}, reference={"out": ref})


def test_pass_and_tolerance_edge():
    ref = np.array([1.0, 100.0, 0.0])
    assert compare_case(_op(), _case(ref), {"out": ref * (1 + 0.009)}, TOL).ok
    v = compare_case(_op(), _case(ref), {"out": ref * (1 + 0.02) + 0.02}, TOL)
    assert not v.ok and v.reason is ReasonCode.CORRECTNESS_MISMATCH


def test_nan_poison_is_nan_output_not_a_pass():
    ref = np.ones(8)
    got = np.full(8, np.nan)
    v = compare_case(_op(), _case(ref), {"out": got}, TOL)
    assert not v.ok and v.reason is ReasonCode.NAN_OUTPUT


def test_infinite_output_is_rejected():
    ref = np.ones(4)
    assert compare_case(_op(), _case(ref), {"out": np.array([1, 1, np.inf, 1.0])}, TOL).reason is ReasonCode.NAN_OUTPUT


def test_nan_error_never_counts_as_a_pass():
    """Regression: `err > lim` is False for NaN. A NaN reference used to make every candidate pass."""
    ref = np.array([1.0, np.nan])
    with pytest.raises(ValueError, match="non-finite"):
        compare_case(_op(), _case(ref), {"out": np.array([1.0, 5.0])}, TOL)


def test_shape_mismatch_and_missing_output():
    ref = np.ones((2, 3))
    assert compare_case(_op(), _case(ref), {"out": np.ones((3, 2))}, TOL).reason is ReasonCode.CORRECTNESS_MISMATCH
    assert compare_case(_op(), _case(ref), {}, TOL).reason is ReasonCode.RUNTIME_ERROR


def test_integer_outputs_are_exact():
    op = _op(outputs=(TensorDef("out", "int32"),))
    ref = np.array([3, 1, 2], dtype=np.int32)
    assert compare_case(op, _case(ref), {"out": ref.copy()}, TOL).ok
    assert not compare_case(op, _case(ref), {"out": ref + np.array([0, 0, 1], dtype=np.int32)}, TOL).ok


def test_custom_check_runs_after_default_comparison():
    seen = []
    op = _op(check=lambda inp, out, ref, shape, dt: (seen.append(1) or False, "nope"))
    ref = np.ones(2)
    v = compare_case(op, _case(ref), {"out": ref}, TOL)
    assert seen and not v.ok and "custom check: nope" in v.detail


# ---- generator guards: a bad generator must fail loudly, never produce a verdict -------------------------
def _gen_op(make, ref):
    return OperatorDef(name="g", inputs=(TensorDef("x"),), outputs=(TensorDef("out"),), make_inputs=make,
                       reference=ref, visible_shapes=({"N": 1},), timing_shapes=lambda *a: [])


def test_materialize_rejects_inputs_that_overflow_the_compute_dtype():
    op = _gen_op(lambda s, dt, seed, d: {"x": np.array([1e6, 1.0])}, lambda i, s, dt: {"out": i["x"]})
    with pytest.raises(ValueError, match="non-finite values after rounding to fp16"):
        materialize(op, {"N": 2}, "fp16", 0, "normal")


def test_materialize_rejects_reference_that_overflows_the_output_dtype():
    op = _gen_op(lambda s, dt, seed, d: {"x": np.array([3e4, 3e4])}, lambda i, s, dt: {"out": i["x"] * 4})
    with pytest.raises(ValueError, match="overflows fp16"):
        materialize(op, {"N": 2}, "fp16", 0, "normal")


@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp32"])
@pytest.mark.parametrize("dist", ["normal", "heavy_tail", "adversarial", "precision_trap"])
def test_rmsnorm_generator_is_finite_for_every_dtype_and_distribution(dtype, dist):
    op = get_operator("rmsnorm-residual")
    c = materialize(op, {"T": 6, "H": 2048}, dtype, 11, dist)
    assert all(np.isfinite(v).all() for v in c.reference.values())
