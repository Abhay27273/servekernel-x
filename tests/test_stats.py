import numpy as np
import pytest

from servekernel.stats import (
    cluster_bootstrap,
    mean_score,
    paired_bootstrap,
    pass_at_1,
    pass_hat_k,
    summarise,
)

S = np.array([
    [1.0, 1.0, 1.0],     # always passes
    [0.7, 0.0, 0.7],     # flaky
    [0.0, 0.0, 0.0],     # never passes
    [0.9, 0.5, np.nan],  # one trial missing
])


def test_point_metrics_handle_missing_trials():
    assert mean_score(S) == pytest.approx((1.0 + (1.4 / 3) + 0.0 + 0.7) / 4)
    assert pass_at_1(S, 0.6) == pytest.approx((1.0 + 2 / 3 + 0.0 + 0.5) / 4)
    assert pass_hat_k(S, 0.6) == pytest.approx(1 / 4)            # only task 0 passes every valid trial


def test_all_missing_task_is_dropped_not_counted_as_zero():
    a = np.array([[1.0, 1.0], [np.nan, np.nan]])
    assert mean_score(a) == 1.0 and pass_at_1(a, 0.6) == 1.0 and pass_hat_k(a, 0.6) == 1.0


def test_bad_shapes_rejected():
    with pytest.raises(ValueError):
        mean_score([1.0, 2.0])
    with pytest.raises(ValueError):
        mean_score(np.empty((0, 3)))


def test_bootstrap_degenerate_and_reproducible():
    ones = np.ones((6, 4))
    est = cluster_bootstrap(ones, mean_score, n_resamples=500)
    assert (est.point, est.lo, est.hi) == (1.0, 1.0, 1.0)
    rng = np.random.default_rng(0)
    data = rng.uniform(0, 1, size=(24, 5))
    a = cluster_bootstrap(data, mean_score, n_resamples=2000, seed=7)
    b = cluster_bootstrap(data, mean_score, n_resamples=2000, seed=7)
    assert a == b
    assert a.lo < a.point < a.hi
    assert a.hi - a.lo < 0.2                                     # 24 tasks of U(0,1): CI is a few hundredths wide


def test_ci_width_shrinks_with_more_tasks():
    rng = np.random.default_rng(1)
    small = cluster_bootstrap(rng.uniform(0, 1, (12, 3)), mean_score, n_resamples=2000)
    large = cluster_bootstrap(rng.uniform(0, 1, (120, 3)), mean_score, n_resamples=2000)
    assert (large.hi - large.lo) < (small.hi - small.lo)


def test_paired_bootstrap_detects_a_consistent_gap():
    rng = np.random.default_rng(2)
    base = rng.uniform(0.2, 0.6, size=(24, 3))
    better = np.clip(base + 0.2, 0, 1)
    r = paired_bootstrap(better, base, n_resamples=4000)
    assert r["diff"] == pytest.approx(0.2, abs=0.05)
    assert r["lo"] > 0 and r["p_two_sided"] < 0.01 and r["n_tasks"] == 24


def test_paired_bootstrap_identical_models():
    d = np.random.default_rng(3).uniform(0, 1, (10, 3))
    r = paired_bootstrap(d, d.copy(), n_resamples=1000)
    assert r["diff"] == 0 and r["p_two_sided"] == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap(d, d[:5])


def test_summarise_has_three_metrics():
    out = summarise(S, 0.6, n_resamples=300)
    assert set(out) == {"mean_S", "pass@1", "pass^k"}
    assert all(0 <= e.lo <= e.hi <= 1 for e in out.values())
