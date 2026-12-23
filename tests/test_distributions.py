import numpy as np
import pytest

from servekernel.distributions import make_values, names


def test_four_named_distributions():
    assert names() == ("normal", "heavy_tail", "adversarial", "precision_trap")


@pytest.mark.parametrize("name", names())
def test_deterministic_and_seed_sensitive(name):
    a = make_values(name, (64, 96), seed=5)
    assert np.array_equal(a, make_values(name, (64, 96), seed=5), equal_nan=True)
    assert not np.array_equal(a, make_values(name, (64, 96), seed=6), equal_nan=True)
    assert a.shape == (64, 96) and a.dtype == np.float32


def test_distributions_differ_for_same_seed():
    arrs = [make_values(n, (32, 32), seed=1) for n in names()]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.array_equal(arrs[i], arrs[j])


def test_adversarial_has_negatives_zeros_ties_and_denormals_but_no_nonfinite_by_default():
    x = make_values("adversarial", (128, 128), seed=0)
    assert np.isfinite(x).all()
    assert (x < 0).mean() > 0.3                       # kills "ReLU is the identity" on visible all-positive inputs
    assert (x == 0).mean() > 0.05
    assert np.mean(x == 1.0) > 0.02 and np.mean(x == -1.0) > 0.02   # ties
    assert np.mean((np.abs(x) > 0) & (np.abs(x) < 1e-4)) > 0.05     # near-denormal magnitudes


def test_nonfinite_only_when_requested():
    x = make_values("adversarial", (128, 128), seed=0, allow_nonfinite=True)
    assert np.isnan(x).any() and np.isinf(x).any()


def test_heavy_tail_is_heavier_than_normal():
    n = make_values("normal", (200_000,), seed=0)
    h = make_values("heavy_tail", (200_000,), seed=0)
    assert np.abs(h).max() > 2 * np.abs(n).max()


def test_precision_trap_has_wide_dynamic_range_and_exact_cancellation():
    x = make_values("precision_trap", (64, 96), seed=0)
    row_scale = np.abs(x).max(axis=1)
    assert row_scale.max() / row_scale.min() > 1e3
    assert np.array_equal(x[:, 0] + x[:, 1], np.zeros(64, dtype=np.float32))   # +a, -a pairs cancel


def _rows_failing_allclose(name, accumulate, atol=1e-2, rtol=1e-2):
    """Rows whose sum, accumulated by `accumulate`, misses the float64 sum at the protocol tolerance."""
    x = make_values(name, (64, 96), seed=0, dtype="fp16")
    exact = x.astype(np.float64).sum(axis=1)
    got = accumulate(x).astype(np.float64)
    return int((np.abs(got - exact) > atol + rtol * np.abs(exact)).sum())


def _sum_fp32(x):
    return x.astype(np.float32).sum(axis=1, dtype=np.float32)


def _sum_fp16_sequential(x):
    # NOT np.add.reduce(dtype=float16): numpy accumulates float16 reductions in float32 internally.
    out = np.empty(len(x), dtype=np.float32)
    for i, row in enumerate(x):
        acc = np.float16(0)
        for v in row:
            acc = np.float16(acc + v)
        out[i] = acc
    return out


def test_precision_trap_exposes_half_precision_accumulation():
    """Why the distribution exists: at the protocol tolerance (1e-2) ordinary inputs let a kernel that silently
    accumulates in fp16 through, while the trap catches it. A correct fp32-accumulating kernel passes both."""
    assert _rows_failing_allclose("normal", _sum_fp32) == 0
    assert _rows_failing_allclose("precision_trap", _sum_fp32) == 0
    assert _rows_failing_allclose("normal", _sum_fp16_sequential) == 0            # the downgrade hides here...
    assert _rows_failing_allclose("precision_trap", _sum_fp16_sequential) >= 10   # ...and is caught here


def test_dtype_handling():
    h = make_values("heavy_tail", (4096,), seed=0, dtype="fp16")
    assert h.dtype == np.float16 and np.isfinite(h).all()
    i8 = make_values("normal", (4096,), seed=0, dtype="int8")
    assert i8.dtype == np.int8 and i8.min() >= -127 and i8.max() <= 127 and len(np.unique(i8)) > 20
    assert make_values("normal", (8,), seed=0, dtype="bf16").dtype == np.float32   # caller casts to bf16
    with pytest.raises(ValueError):
        make_values("normal", (8,), seed=0, dtype="fp64")
    with pytest.raises(ValueError):
        make_values("bogus", (8,), seed=0)
