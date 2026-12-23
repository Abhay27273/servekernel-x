"""Serving-trace statistics that drive TIMING shapes (tokens per step, running sequences, context lengths).

Two sources, always labelled in `provenance`:

* `simulate_trace`  - a continuous-batching step simulator driven by llm-bench's own seeded workloads
  (`bench.workloads.make_workload`) and Poisson arrivals (`bench.runner.poisson_arrivals`). PROVENANCE = "simulated".
  llm-bench's presets are themselves synthetic lognormals, not measurements of real traffic, and the per-step cost
  model below is a coarse linear model: the simulator fixes *shape distributions*, it makes no latency claim.
* `from_metrics`   - histogram snapshots scraped from a real vLLM `/metrics` endpoint (llm-bench writes
  `metrics_start.txt` / `metrics_after_<tag>.txt`). PROVENANCE = "measured" (histogram-reconstructed: only bucket
  counts are observable, so samples are drawn uniformly inside each bucket).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class TraceStats:
    step_tokens: np.ndarray            # total tokens scheduled in each engine step (prefill chunk + decode)
    step_decode: np.ndarray            # decode sequences in each step
    step_prefill_tokens: np.ndarray    # prefill tokens in each step
    ctx_lens: np.ndarray               # context length of running decode sequences (sampled across steps)
    prompt_lens: np.ndarray            # prompt length of each request
    provenance: dict = field(default_factory=dict)

    def summary(self) -> dict:
        def q(a):
            a = np.asarray(a)
            return {k: float(np.percentile(a, p)) for k, p in (("p10", 10), ("p50", 50), ("p90", 90), ("p99", 99))} \
                if a.size else {}
        return {"provenance": self.provenance, "steps": int(self.step_tokens.size),
                "step_tokens": q(self.step_tokens), "step_decode": q(self.step_decode),
                "ctx_lens": q(self.ctx_lens), "prompt_lens": q(self.prompt_lens)}


def _import_bench():
    try:
        from bench.runner import poisson_arrivals
        from bench.workloads import make_workload
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("shape simulation reuses llm-bench: pip install -e ../llm-bench/llm-bench") from e
    return make_workload, poisson_arrivals


def simulate_trace(preset: str = "chat", *, rate: float = 4.0, duration: float = 120.0, seed: int = 0,
                   max_num_batched_tokens: int = 2048, max_num_seqs: int = 128,
                   step_ms_fixed: float = 8.0, step_ms_per_token: float = 0.02,
                   ctx_samples_per_step: int = 16, max_steps: int = 200_000) -> TraceStats:
    """Replay a seeded open-loop workload through a toy chunked-prefill continuous-batching scheduler."""
    make_workload, poisson_arrivals = _import_bench()
    arrivals = poisson_arrivals(rate, duration, seed)
    if arrivals.size == 0:
        raise ValueError("no arrivals; raise rate or duration")
    reqs = make_workload(len(arrivals), preset, seed)
    rng = np.random.default_rng([seed, 99])

    pending = [(float(t), len(r.prompt_ids), int(r.max_tokens)) for t, r in zip(arrivals, reqs, strict=True)]
    pending.reverse()                                   # pop() gives the earliest arrival
    waiting: list[list] = []                            # [prompt_len, prefilled, max_tokens]
    running: list[list] = []                            # [ctx_len, remaining_output]
    now = 0.0
    tok, dec, pre, ctx = [], [], [], []

    for _ in range(max_steps):
        while pending and pending[-1][0] <= now:
            _, plen, mt = pending.pop()
            waiting.append([plen, 0, mt])
        if not running and not waiting:
            if not pending:
                break
            now = pending[-1][0]
            continue
        budget = max_num_batched_tokens
        n_dec = min(len(running), budget, max_num_seqs)
        budget -= n_dec
        pf = 0
        n_pf_seqs = 0
        for w in waiting:
            if budget <= 0 or n_dec + n_pf_seqs >= max_num_seqs:
                break
            take = min(w[0] - w[1], budget)
            w[1] += take
            budget -= take
            pf += take
            n_pf_seqs += 1                                # noqa: SIM113 (counted conditionally inside a while loop)
        tok.append(n_dec + pf)
        dec.append(n_dec)
        pre.append(pf)
        if running:
            sel = running if len(running) <= ctx_samples_per_step else \
                [running[i] for i in rng.choice(len(running), ctx_samples_per_step, replace=False)]
            ctx.extend(s[0] for s in sel)
        now += (step_ms_fixed + step_ms_per_token * (n_dec + pf)) / 1000.0
        for s in running[:n_dec]:
            s[0] += 1
            s[1] -= 1
        running = [s for s in running if s[1] > 0]
        done = [w for w in waiting if w[1] >= w[0]]
        waiting = [w for w in waiting if w[1] < w[0]]
        running.extend([w[0], max(1, w[2])] for w in done)
    else:
        raise RuntimeError("simulation hit max_steps; the offered load never drains")

    prov = {"source": "simulated", "preset": preset, "rate": rate, "duration": duration, "seed": seed,
            "max_num_batched_tokens": max_num_batched_tokens, "max_num_seqs": max_num_seqs,
            "step_ms_fixed": step_ms_fixed, "step_ms_per_token": step_ms_per_token,
            "note": "llm-bench synthetic lognormal workload + toy linear step-cost scheduler; shape source only"}
    return TraceStats(np.asarray(tok), np.asarray(dec), np.asarray(pre), np.asarray(ctx, dtype=np.int64),
                      np.asarray([len(r.prompt_ids) for r in reqs]), prov)


def simulate_mixed_trace(presets=("chat", "rag", "decode_heavy"), *, rate: float = 12.0, duration: float = 90.0,
                         seed: int = 0, **kw) -> TraceStats:
    """Concatenate simulated traces of several llm-bench presets so shapes cover decode-only, mixed and prefill-heavy
    steps. Used as the default timing-shape source: one preset alone (e.g. light `chat`) is dominated by tiny,
    launch-bound steps whose roofline bound says nothing about kernel quality."""
    parts = [simulate_trace(pr, rate=rate, duration=duration, seed=seed + 17 * i, **kw) for i, pr in enumerate(presets)]
    cat = np.concatenate
    prov = {"source": "simulated", "presets": list(presets), "rate": rate, "duration": duration, "seed": seed,
            "note": "concatenation of per-preset llm-bench simulations; shape source only"}
    return TraceStats(cat([x.step_tokens for x in parts]), cat([x.step_decode for x in parts]),
                      cat([x.step_prefill_tokens for x in parts]), cat([x.ctx_lens for x in parts]),
                      cat([x.prompt_lens for x in parts]), prov)


_HIST_RE = re.compile(r'^(?P<name>[\w:]+)_bucket\{(?P<labels>[^}]*)\}\s+(?P<val>[-+0-9.eE]+|NaN|\+Inf)\s*$')


def _parse_hist(text: str, metric: str) -> list[tuple[float, float]]:
    """[(upper_bound, cumulative_count)] for the first label set of a Prometheus histogram."""
    out: dict[float, float] = {}
    for line in text.splitlines():
        m = _HIST_RE.match(line)
        if not m or m["name"] != metric:
            continue
        le = re.search(r'le="([^"]+)"', m["labels"])
        if le is None:
            continue
        ub = float("inf") if le[1] in ("+Inf", "inf") else float(le[1])
        out[ub] = out.get(ub, 0.0) + float(m["val"])        # sum across label sets (engines / models)
    return sorted(out.items())


def _hist_samples(buckets: list[tuple[float, float]], n: int, rng: np.random.Generator) -> np.ndarray:
    if not buckets or buckets[-1][1] <= 0:
        return np.array([])
    counts = np.diff([0.0] + [c for _, c in buckets])
    counts = np.clip(counts, 0, None)
    probs = counts / counts.sum()
    idx = rng.choice(len(buckets), size=n, p=probs)
    lows = np.array([0.0] + [ub for ub, _ in buckets[:-1]])
    highs = np.array([ub if np.isfinite(ub) else lows[i] * 1.5 + 1 for i, (ub, _) in enumerate(buckets)])
    return rng.uniform(lows[idx], highs[idx])


def from_metrics(start: str | Path, after: str | Path, *, seed: int = 0, n_samples: int = 20_000) -> TraceStats:
    """Build trace statistics from two llm-bench `/metrics` snapshots (the delta covers the measured window)."""
    t0 = Path(start).read_text(encoding="utf-8", errors="replace")
    t1 = Path(after).read_text(encoding="utf-8", errors="replace")
    rng = np.random.default_rng([seed, 7])

    def delta(metric: str):
        a, b = dict(_parse_hist(t0, metric)), _parse_hist(t1, metric)
        return [(ub, max(0.0, c - a.get(ub, 0.0))) for ub, c in b]

    it = delta("vllm:iteration_tokens_total")
    if not it or it[-1][1] <= 0:
        raise ValueError("no vllm:iteration_tokens_total histogram delta in these snapshots")
    prompt = delta("vllm:request_prompt_tokens")
    gen = delta("vllm:request_generation_tokens")
    step_tokens = np.maximum(1, np.rint(_hist_samples(it, n_samples, rng))).astype(np.int64)
    prompt_lens = np.maximum(1, np.rint(_hist_samples(prompt, n_samples, rng))).astype(np.int64)
    gen_lens = np.maximum(1, np.rint(_hist_samples(gen, n_samples, rng))).astype(np.int64)
    # context of a running decode sequence ~ prompt + uniform position inside its generation
    ctx = prompt_lens + (rng.uniform(0, 1, n_samples) * gen_lens).astype(np.int64)
    running = re.findall(r"^vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9.eE+-]+)", t1, re.MULTILINE)
    n_run = float(running[-1]) if running else float("nan")
    step_decode = np.minimum(step_tokens, max(1, int(n_run) if np.isfinite(n_run) else 1))
    prov = {"source": "measured", "method": "histogram-reconstructed", "start": str(start), "after": str(after),
            "num_requests_running_last": n_run, "seed": seed}
    return TraceStats(step_tokens, step_decode, np.maximum(0, step_tokens - step_decode), ctx, prompt_lens, prov)


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (used to compare simulated vs measured step-token distributions)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    if a.size == 0 or b.size == 0:
        raise ValueError("empty sample")
    allv = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, allv, side="right") / a.size
    cdf_b = np.searchsorted(b, allv, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))
