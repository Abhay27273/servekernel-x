"""Gate 5 (parent side): turn raw per-rep timings from fresh worker processes into t_k, t_b and a stability verdict.

Per process, per timing shape:
    t = max(median(gpu_time), median(wall) - overhead - min(median(host), host_cap))
  gpu_time is the CUDA-event window of a call that was already queued behind a filler kernel, so it holds no host launch
  latency. The second term is the stream-escape cross-check, from separate reps on an idle GPU: work pushed onto another
  stream is invisible to events on the default stream but not to a device-wide synchronize inside a wall-clock window.
  `host` is the time spent inside the call on the host (launch latency for an honest kernel). The candidate controls it,
  so at most host_cap of it is forgiven: that is the most work a side stream could hide from this check.
Across processes:  t = median over processes. Stability is judged on what is reported: S is computed per process from the
  interleaved pair (t_b,p, t_k,p) and its standard deviation must be <= protocol timing.score_sd_max, otherwise
  TIMING_UNSTABLE. The CVs of t_k, t_b and of the ratio t_b/t_k are diagnostics; they do not gate.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from servekernel.sol import sol_score


@dataclass(frozen=True)
class ShapeTiming:
    t_k: float
    t_b: float
    cv_k: float
    cv_b: float
    cv_ratio: float
    n_processes: int
    wall_excess_k: float      # idle-GPU cross-check / median gpu time for the kernel: >> 1 means hidden work
    stable: bool
    sd_S: float | None        # spread of the per-process scores; None if a process has no defined score
    # per-process estimates behind the medians / CVs: a CV of 0.65 means nothing until you can see the numbers
    t_k_by_process: tuple = ()
    t_b_by_process: tuple = ()
    ratio_by_process: tuple = ()
    # idle-GPU event window minus queued event window: the host launch latency the filler removes (None off CUDA)
    launch_gap_k: float | None = None
    launch_gap_b: float | None = None
    queued_frac_k: float | None = None     # share of reps where the call was fully queued before it started
    queued_frac_b: float | None = None


def _med(xs):
    return statistics.median(xs)


def process_estimate(events: list, walls: list, overhead_s: float, hosts: list | None = None,
                     host_cap_s: float = 0.0) -> tuple[float, float]:
    """(estimate, wall_excess) for one process and one side (kernel or baseline)."""
    ev = _med(events)
    host = min(_med(hosts), host_cap_s) if hosts else 0.0
    adj = max(_med(walls) - overhead_s - host, 0.0)
    return max(ev, adj), (adj / ev if ev > 0 else float("inf"))


def cv(xs: list) -> float:
    if len(xs) < 2:
        return 0.0
    m = statistics.fmean(xs)
    return statistics.stdev(xs) / m if m > 0 else float("inf")


def _launch_gap(per_process: list[dict], tag: str) -> float | None:
    gaps = [_med(p[f"idle_event_{tag}"]) - _med(p[f"event_{tag}"]) for p in per_process if p.get(f"idle_event_{tag}")]
    return _med(gaps) if gaps else None


def _queued(per_process: list[dict], tag: str) -> float | None:
    q = [x for p in per_process for x in p.get(f"queued_{tag}") or []]
    return sum(q) / len(q) if q else None


def aggregate_shape(per_process: list[dict], t_sol: float, sd_max: float, host_cap_s: float = 0.0) -> ShapeTiming:
    """per_process: [{event_k, wall_k, event_b, wall_b, overhead_s, [host_*, idle_event_*, queued_*]}, ...], one entry
    per fresh process."""
    ks, bs, excess = [], [], []
    for p in per_process:
        tk, ex = process_estimate(p["event_k"], p["wall_k"], p["overhead_s"], p.get("host_k"), host_cap_s)
        tb, _ = process_estimate(p["event_b"], p["wall_b"], p["overhead_s"], p.get("host_b"), host_cap_s)
        ks.append(tk)
        bs.append(tb)
        excess.append(ex)
    ratios = [b / k if k > 0 else float("inf") for k, b in zip(ks, bs, strict=True)]
    sd = None
    if all(b > t_sol and k > 0 for k, b in zip(ks, bs, strict=True)):
        scores = [sol_score(b, k, t_sol) for k, b in zip(ks, bs, strict=True)]
        sd = statistics.stdev(scores) if len(scores) > 1 else 0.0
    return ShapeTiming(t_k=_med(ks), t_b=_med(bs), cv_k=cv(ks), cv_b=cv(bs), cv_ratio=cv(ratios), n_processes=len(per_process),
                       wall_excess_k=_med(excess), stable=sd is not None and sd <= sd_max, sd_S=sd, t_k_by_process=tuple(ks),
                       t_b_by_process=tuple(bs), ratio_by_process=tuple(ratios),
                       launch_gap_k=_launch_gap(per_process, "k"), launch_gap_b=_launch_gap(per_process, "b"),
                       queued_frac_k=_queued(per_process, "k"), queued_frac_b=_queued(per_process, "b"))
