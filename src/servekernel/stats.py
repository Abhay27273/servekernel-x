"""Leaderboard statistics over a score matrix S[task, trial].

Conventions: a trial that failed a gate is S = 0.0 (it counts against the model); NaN means the trial is
MISSING (never ran / infrastructure error) and is ignored. Tasks with no valid trial are dropped.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimate:
    point: float
    lo: float
    hi: float

    def __str__(self) -> str:
        return f"{self.point:.3f} [{self.lo:.3f}, {self.hi:.3f}]"


def _as_matrix(S) -> np.ndarray:
    a = np.asarray(S, dtype=float)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError("S must be a non-empty 2-D array [tasks, trials]")
    return a


def _task_means(a: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows are expected, handled below
        return np.nanmean(a, axis=1)


def mean_score(S) -> float:
    """Mean over tasks of the per-task mean S."""
    tm = _task_means(_as_matrix(S))
    return float(np.nanmean(tm)) if np.any(~np.isnan(tm)) else float("nan")


def pass_at_1(S, thr: float) -> float:
    """Mean over tasks of the fraction of valid trials with S >= thr."""
    a = _as_matrix(S)
    ok = np.where(np.isnan(a), np.nan, (a >= thr).astype(float))
    tm = _task_means(ok)
    return float(np.nanmean(tm)) if np.any(~np.isnan(tm)) else float("nan")


def pass_hat_k(S, thr: float) -> float:
    """pass^k: fraction of tasks where EVERY valid trial passes (reliability, not luck)."""
    a = _as_matrix(S)
    valid = ~np.isnan(a)
    has = valid.any(axis=1)
    if not has.any():
        return float("nan")
    allpass = np.all(np.where(valid, a >= thr, True), axis=1)
    return float(allpass[has].mean())


def cluster_bootstrap(S, stat: Callable[[np.ndarray], float], *, n_resamples: int = 10000, ci: float = 0.95,
                      seed: int = 0) -> Estimate:
    """Two-level bootstrap: resample tasks, then trials within each resampled task."""
    a = _as_matrix(S)
    n_tasks, k = a.shape
    rng = np.random.default_rng(seed)
    task_idx = rng.integers(0, n_tasks, size=(n_resamples, n_tasks))
    trial_idx = rng.integers(0, k, size=(n_resamples, n_tasks, k))
    res = a[task_idx[:, :, None], trial_idx]
    vals = np.array([stat(r) for r in res])
    vals = vals[~np.isnan(vals)]
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(vals, [alpha, 1 - alpha]) if vals.size else (float("nan"), float("nan"))
    return Estimate(float(stat(a)), float(lo), float(hi))


def paired_bootstrap(S_a, S_b, *, n_resamples: int = 10000, ci: float = 0.95, seed: int = 0) -> dict:
    """Paired comparison on per-task means (resamples tasks). diff = mean(A) - mean(B)."""
    a, b = _as_matrix(S_a), _as_matrix(S_b)
    if a.shape[0] != b.shape[0]:
        raise ValueError("S_a and S_b must cover the same tasks (same row order)")
    d = _task_means(a) - _task_means(b)
    d = d[~np.isnan(d)]
    if d.size == 0:
        raise ValueError("no task has valid trials in both models")
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, d.size, size=(n_resamples, d.size))].mean(axis=1)
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(boots, [alpha, 1 - alpha])
    p = min(1.0, 2 * min(float((boots <= 0).mean()), float((boots >= 0).mean())))
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "p_two_sided": p, "n_tasks": int(d.size)}


def summarise(S, thr: float, *, n_resamples: int = 10000, ci: float = 0.95, seed: int = 0) -> dict:
    kw = {"n_resamples": n_resamples, "ci": ci, "seed": seed}
    return {
        "mean_S": cluster_bootstrap(S, mean_score, **kw),
        "pass@1": cluster_bootstrap(S, lambda m: pass_at_1(m, thr), **kw),
        "pass^k": cluster_bootstrap(S, lambda m: pass_hat_k(m, thr), **kw),
    }
