"""Shape sampling: hidden correctness shapes, trace-driven timing shapes, and the hidden-set commitment.

Hidden shapes are drawn from the spec's `shape_class` with a PRIVATE seed. The seed is never published with the
repository; only its SHA-256 commitment is, so a later reveal can be checked (commit-reveal, see docs/PROTOCOL.md).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ..ops import OperatorDef
from ..safe_expr import eval_expr
from ..sol import dtype_bytes
from ..spec import TaskSpec
from .trace import TraceStats

DEFAULT_MAX_CASE_BYTES = 256 * 2**20     # protocol.yaml correctness.max_case_bytes; see docs/PROTOCOL.md


def _draw(rule: dict, rng: np.random.Generator) -> int:
    if "choices" in rule:
        return int(rule["choices"][int(rng.integers(len(rule["choices"])))])
    lo, hi = rule["min"], rule["max"]
    if hi / lo > 8:                                     # wide ranges: log-uniform so small shapes are represented
        return int(np.clip(round(math.exp(rng.uniform(math.log(lo), math.log(hi + 1)))), lo, hi))
    return int(rng.integers(lo, hi + 1))


def in_shape_class(spec: TaskSpec, shape: dict) -> bool:
    if set(shape) != set(spec.shape_params):
        return False
    for name, rule in spec.shape_class.items():
        v = shape[name]
        if "choices" in rule:
            if v not in rule["choices"]:
                return False
        elif not rule["min"] <= v <= rule["max"]:
            return False
    return True


def case_bytes(spec: TaskSpec, shape: dict, dtype: str) -> float:
    """A proxy for the memory one case needs: the larger of the SOL bytes and the optional `sol.resident_bytes`.

    SOL bytes are what the operator MUST move, which can be far below what the parent has to materialise: for the MoE
    task the SOL counts K experts' weights but every one of the E experts' weights is generated, spilled and loaded
    (2.1 GiB for E=64, H=2048, I=1408 against 134 MiB of SOL bytes). A spec whose inputs are larger than its SOL bytes
    declares `sol.resident_bytes` (same units: compute-dtype bytes) so the `max_case_bytes` cap bites on the real size.
    """
    env = {**shape, "dtype_bytes": dtype_bytes(dtype)}
    nbytes = float(eval_expr(spec.sol["bytes"], env))
    resident = spec.sol.get("resident_bytes")
    if resident not in (None, "", 0, "0"):
        nbytes = max(nbytes, float(eval_expr(str(resident), env)))
    return nbytes


def over_cap_cases(spec: TaskSpec, hidden: dict, dtype: str, max_case_bytes: float) -> list[tuple[dict, float]]:
    """Correctness cases of an already generated hidden set whose size exceeds the cap (empty list = fine).

    A hidden set made before a cap was tightened keeps its old shapes; running it anyway is how a Kaggle session spilled
    tens of GiB. Callers refuse such a set instead of running it."""
    return [(c["shape"], case_bytes(spec, c["shape"], dtype)) for c in hidden.get("correctness", [])
            if case_bytes(spec, c["shape"], dtype) > max_case_bytes]


def _shrink_to_cap(spec: TaskSpec, op: OperatorDef, shape: dict, cap: float, dtype: str) -> dict | None:
    """Walk a too-large shape down (largest range / choice param first) until it fits the cap; None if it cannot."""
    s = dict(shape)
    for _ in range(400):
        if case_bytes(spec, s, dtype) <= cap:
            return s if (in_shape_class(spec, s) and op.shape_ok(s)) else None
        best = None
        for n, r in spec.shape_class.items():
            if "choices" in r:
                smaller = [c for c in r["choices"] if c < s[n]]
                cand = max(smaller) if smaller else None
            else:
                cand = max(r["min"], int(s[n] * 0.85)) if s[n] > r["min"] else None
            if cand is not None and (best is None or s[n] > s[best[0]]):
                best = (n, cand)
        if best is None:
            return None
        s[best[0]] = best[1]
    return None


def _edge_shapes(spec: TaskSpec, op: OperatorDef, rng: np.random.Generator) -> list[dict]:
    """Boundary and awkward-size shapes: all-min, all-max, and one odd (non power of two) value per range param."""
    out = []
    for pick in ("min", "max"):
        s = {n: (r["choices"][0 if pick == "min" else -1] if "choices" in r else r[pick])
             for n, r in spec.shape_class.items()}
        out.append(s)
    for n, r in spec.shape_class.items():
        if "choices" in r or r["max"] - r["min"] < 3:
            continue
        s = {m: _draw(rr, rng) for m, rr in spec.shape_class.items()}
        v = int(rng.integers(r["min"], r["max"] + 1)) | 1          # force odd
        s[n] = int(min(max(v, r["min"]), r["max"]))
        out.append(s)
    return [s for s in out if op.shape_ok(s)]


def sample_shapes(spec: TaskSpec, op: OperatorDef, seed: int, n: int, *, max_case_bytes: float | None = None,
                  dtype: str = "fp16") -> list[dict]:
    """n distinct shapes inside the spec's shape class that satisfy the operator's joint constraints.

    `max_case_bytes` caps the memory a single hidden case may need (parent materialises float32 inputs plus a float64
    truth, several times the SOL bytes). An over-cap edge shape is shrunk to the largest shape that fits.
    """
    rng = np.random.default_rng([seed, 0x5A9E])
    shapes: list[dict] = []
    seen: set[str] = set()

    def add(s: dict) -> None:
        if max_case_bytes is not None and case_bytes(spec, s, dtype) > max_case_bytes:
            return
        key = json.dumps(s, sort_keys=True)
        if key not in seen and in_shape_class(spec, s) and op.shape_ok(s):
            seen.add(key)
            shapes.append(s)

    for s in _edge_shapes(spec, op, rng):
        if max_case_bytes is not None and case_bytes(spec, s, dtype) > max_case_bytes:
            s = _shrink_to_cap(spec, op, s, max_case_bytes, dtype)
            if s is None:
                continue
        if len(shapes) < n:
            add(s)
    attempts = 0
    while len(shapes) < n:
        attempts += 1
        if attempts > 200 * n:
            raise RuntimeError(f"{spec.id}: could not find {n} distinct valid shapes (class too small / constraints)")
        add({name: _draw(rule, rng) for name, rule in spec.shape_class.items()})
    return shapes


def timing_shapes(spec: TaskSpec, op: OperatorDef, trace: TraceStats, seed: int, n: int = 4) -> list[dict]:
    """Trace-driven timing shapes, clipped into the shape class. Deduplicated, at most n."""
    rng = np.random.default_rng([seed, 0x7143])
    raw = op.timing_shapes(trace, rng, n)
    out: list[dict] = []
    seen: set[str] = set()
    for s in raw:
        key = json.dumps(s, sort_keys=True)
        if key in seen:
            continue
        if not in_shape_class(spec, s):
            raise ValueError(f"{spec.id}: trace-derived timing shape {s} outside the shape class")
        if not op.shape_ok(s):
            raise ValueError(f"{spec.id}: trace-derived timing shape {s} violates joint constraints")
        seen.add(key)
        out.append(s)
    if not out:
        raise ValueError(f"{spec.id}: operator produced no timing shapes")
    return out[:n]


def clip_int(x: float, lo: int, hi: int) -> int:
    return min(max(round(x), lo), hi)


def quantile_values(values: np.ndarray, qs: tuple, lo: int, hi: int) -> list[int]:
    """Integer quantiles of a trace statistic, clipped to [lo, hi] (building block for op.timing_shapes)."""
    v = np.asarray(values, float)
    return [clip_int(float(np.percentile(v, q)), lo, hi) for q in qs]


def commit(seed_hex: str) -> str:
    return hashlib.sha256(seed_hex.encode("utf-8")).hexdigest()


def build_hidden(spec: TaskSpec, op: OperatorDef, seed_hex: str, trace: TraceStats | None, *,
                 n_timing: int = 4, distributions: tuple | None = None, max_case_bytes: float | None = None,
                 dtype: str = "fp16") -> dict:
    """The private hidden-set document: correctness cases (shape x distribution) and timing shapes.

    `seed_hex` is a secret; derived integers come from SHA-256 so they are independent per task and per purpose.
    """
    def sub(tag: str) -> int:
        return int.from_bytes(hashlib.sha256(f"{seed_hex}|{spec.id}|{tag}".encode()).digest()[:8], "big")

    dists = tuple(distributions or spec.distributions)
    shapes = sample_shapes(spec, op, sub("shapes") % (2**32), spec.n_hidden_shapes,
                           max_case_bytes=max_case_bytes, dtype=dtype)
    cases = []
    for i, s in enumerate(shapes):
        for d in dists:
            cases.append({"shape": s, "distribution": d, "seed": sub(f"case|{i}|{d}") % (2**31)})
    tshapes = timing_shapes(spec, op, trace, sub("timing") % (2**32), n_timing) if trace is not None else []
    return {"task": spec.id, "seed_commitment": commit(seed_hex), "correctness": cases, "timing": tshapes,
            "trace_provenance": trace.provenance if trace is not None else None}


def save_hidden(doc: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")


def load_hidden(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
