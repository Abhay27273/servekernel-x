"""sampling: the float64 reference against a literal pure-Python transcription of the definition, the input
generator's contract (determinism, parameter coverage, the stability certificate that makes exact integer comparison
safe) and the properties the hidden cases rely on (fp32 kernels reproduce the reference token; the traps separate
wrong implementations; shapes / SOL are consistent)."""
import math
from pathlib import Path

import numpy as np
import pytest

from servekernel.devices import load_device
from servekernel.ops import get_operator, materialize
from servekernel.ops import sampling as S
from servekernel.ops.sampling import OP, stability_certificate
from servekernel.safe_expr import eval_expr
from servekernel.shapes.sampler import in_shape_class, timing_shapes
from servekernel.shapes.trace import TraceStats
from servekernel.sol import sol_seconds
from servekernel.spec import load_spec

ROOT = Path(__file__).resolve().parents[1]
DISTS = ("normal", "heavy_tail", "adversarial", "precision_trap")
DTYPES = ("fp16", "bf16")


# --------------------------------------------------------------------------- independent slow implementation
def _slow_token(logits, temp, top_k, top_p, u) -> int:
    """The definition, literally: pure Python floats, no sort of the row, thresholds enumerated over distinct values."""
    v = len(logits)
    z = [float(x) / temp for x in logits]
    zmax = max(z)
    w = [math.exp(t - zmax) for t in z]
    s = math.fsum(w)
    p = [x / s for x in w]
    values = sorted(set(p), reverse=True)
    tau_k = 0.0
    if 0 < top_k < v:                                          # k-th largest value counted with multiplicity
        seen = 0
        for t in values:
            seen += sum(1 for x in p if x == t)
            if seen >= top_k:
                tau_k = t
                break
    tau_p = 0.0
    if top_p < 1.0:                                            # largest t whose mass above t reaches top_p
        tau_p = max(t for t in values if math.fsum(x for x in p if x >= t) >= top_p)
    tau = max(tau_k, tau_p)
    kept = [i for i in range(v) if p[i] >= tau]
    total = math.fsum(p[i] for i in kept)
    run = 0.0
    for i in kept:
        run += p[i]
        if run / total > u:
            return i
    return kept[-1]


def _slow_reference(inputs: dict) -> np.ndarray:
    return np.array([_slow_token(inputs["logits"][b].astype(np.float64), float(inputs["temperature"][b]),
                                 int(inputs["top_k"][b]), float(inputs["top_p"][b]), float(inputs["u"][b]))
                     for b in range(inputs["logits"].shape[0])], dtype=np.int32)


def _row(logits, temp=1.0, top_k=0, top_p=1.0, u=0.5) -> int:
    inp = {"logits": np.asarray([logits], dtype=np.float64), "temperature": np.array([temp]),
           "top_k": np.array([top_k], dtype=np.int32), "top_p": np.array([top_p]), "u": np.array([u])}
    got = int(OP.reference(inp, {"B": 1, "V": len(logits)}, "fp16")["token"][0])
    assert got == _slow_token(np.asarray(logits, dtype=np.float64), temp, top_k, top_p, u)
    return got


def test_registered_operator():
    assert get_operator("sampling") is OP
    assert OP.input_names() == ["logits", "temperature", "top_k", "top_p", "u"] and OP.output_names() == ["token"]
    assert OP.check is None                      # integer outputs are compared exactly; ambiguity is built away


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("shape", ({"B": 26, "V": 300}, {"B": 4, "V": 1000}), ids=lambda s: f"{s['B']}x{s['V']}")
def test_reference_matches_independent_python_loop(shape, dist, dtype):
    for seed in (3, 8):
        c = materialize(OP, shape, dtype, seed, dist)
        tok = c.reference["token"]
        assert tok.dtype == np.int32 and tok.shape == (shape["B"],) and tok.min() >= 0 and tok.max() < shape["V"]
        np.testing.assert_array_equal(tok, _slow_reference(c.inputs))


# ---------------------------------------------------------------------------------- hand-computed semantics
def test_hand_examples_inverse_cdf_and_half_open_intervals():
    assert _row([0, 0, 0, 0], u=0.0) == 0
    assert _row([0, 0, 0, 0], u=0.2499) == 0 and _row([0, 0, 0, 0], u=0.25) == 1      # [C_{i-1}, C_i): 0.25 -> next
    assert _row([0, 0, 0, 0], u=0.9999) == 3
    assert _row([0.0, -1e4, 0.0, -1e4], u=0.0) == 0                                   # zero-mass tokens never win
    assert _row([-1e4, 0.0, -1e4, 0.0], u=0.6) == 3


def test_hand_examples_temperature_and_ties_at_the_cutoff_are_kept():
    e = math.e
    # p ~ [e^2, e, e, 1]: top_k = 2 keeps the tie at the cutoff, so K = {0, 1, 2}, C_1 = (e^2 + e) / (e^2 + 2e)
    c1 = (e * e + e) / (e * e + 2 * e)
    assert _row([2, 1, 1, 0], top_k=2, u=c1 - 1e-3) == 1 and _row([2, 1, 1, 0], top_k=2, u=c1 + 1e-3) == 2
    assert _row([2, 1, 1, 0], top_k=1, u=0.999) == 0                                  # k = 1: only the top token
    assert _row([2, 1, 1, 0], top_k=3, u=0.999) == 2                                  # k = 3: still the tie group
    assert _row([2, 1, 1, 0], top_k=4, u=0.999) == 3                                  # k >= V: off
    assert _row([2, 1, 1, 0], top_k=10 ** 6, u=0.999) == 3
    # temperature: logits / 2 flattens the row, so a larger u is needed to leave token 0
    assert _row([2, 0, 0, 0], temp=1.0, u=0.7) == 0 and _row([2, 0, 0, 0], temp=0.25, u=0.99) == 0
    assert _row([2, 0, 0, 0], temp=4.0, u=0.7) in (1, 2, 3)


def test_hand_examples_top_p_cutoff_and_independence_from_top_k_renormalisation():
    # p = [0.5, 0.3, 0.15, 0.05]: nucleus 0.7 needs ranks {0, 1} (0.8 >= 0.7), 0.8 needs the same, 0.81 needs rank 2
    lg = list(np.log([0.5, 0.3, 0.15, 0.05]))
    assert _row(lg, top_p=0.7, u=0.99) == 1 and _row(lg, top_p=0.79, u=0.99) == 1
    assert _row(lg, top_p=0.81, u=0.99) == 2 and _row(lg, top_p=1.0, u=0.99) == 3
    assert _row(lg, top_p=0.1, u=0.99) == 0                                           # tiny nucleus: the top token
    # top-p is evaluated on the FULL softmax even when top-k is also on (no renormalisation after top-k):
    # top_k = 3 keeps {0, 1, 2}; top_p = 0.7 (mass 0.5 + 0.3 >= 0.7) keeps {0, 1}; their intersection is {0, 1}
    assert _row(lg, top_k=3, top_p=0.7, u=0.99) == 1
    # a renormalising implementation would have used 0.7 * 0.95 = 0.665 <= 0.8 as well; make them differ:
    assert _row(lg, top_k=2, top_p=0.9, u=0.99) == 1                                  # tau = max(0.3, 0.15)


def test_adversarial_semantics_ties_and_dominant_token():
    big = [-30.0] * 6 + [0.0]
    assert _row(big, u=1e-9) == 6 and _row(big, u=0.9999) == 6 and _row(big, top_k=1, u=0.5) == 6
    assert _row(big, u=0.0) == 0                                  # p_0 = 9e-14 > 0: the first token owns [0, 9e-14)
    flat = [1.0] * 8
    assert [_row(flat, top_k=1, u=u) for u in (0.0, 0.2, 0.5, 0.99)] == [0, 1, 4, 7]        # all 8 tied tokens kept
    assert [_row(flat, top_p=0.1, u=u) for u in (0.0, 0.2, 0.99)] == [0, 1, 7]


# ------------------------------------------------------------------------------------------ generator contract
@pytest.mark.parametrize("dist", DISTS)
def test_make_inputs_deterministic_and_seed_sensitive(dist):
    shape = {"B": 12, "V": 1000}
    a = OP.make_inputs(shape, "fp16", 5, dist)
    b = OP.make_inputs(shape, "fp16", 5, dist)
    c = OP.make_inputs(shape, "fp16", 6, dist)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert not np.array_equal(a["logits"], c["logits"]) and not np.array_equal(a["u"], c["u"])


def test_distributions_differ_for_the_same_seed():
    arrs = [OP.make_inputs({"B": 6, "V": 1000}, "fp16", 1, d)["logits"] for d in DISTS]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.array_equal(arrs[i], arrs[j])


@pytest.mark.parametrize("dist", DISTS)
def test_input_dtypes_ranges_and_per_row_parameter_coverage(dist):
    v = 1000
    c = materialize(OP, {"B": 100, "V": v}, "fp16", 2, dist)
    t, k, p, u, x = (c.inputs[n] for n in ("temperature", "top_k", "top_p", "u", "logits"))
    assert t.dtype == p.dtype == u.dtype == np.float32 and k.dtype == np.int32 and x.shape == (100, v)
    assert np.isfinite(x).all() and 0.5 <= t.min() and t.max() <= 2.0 and 0.0 <= u.min() and u.max() < 1.0
    assert (p > 0).all() and (p <= 1.0).all()
    k_bucket = np.where(k >= v, 4, np.select([k == 0, k == 1, k == 5, k == 50], [0, 1, 2, 3], default=-1))
    p_bucket = np.select([np.isclose(p, f) for f in S.TOP_P_OPTS], range(5), default=-1)
    combos = set(zip(k_bucket.tolist(), p_bucket.tolist(), strict=True))
    if dist == "adversarial":                                  # extra rows: tiny nucleus, top_k = V - 1
        assert (p < 0.01).any() and (k == v - 1).any()
        combos = {(a, b) for a, b in combos if a >= 0 and b >= 0}
    assert {(a, b) for a in range(5) for b in range(5)} <= combos       # all 25 (top_k, top_p) combinations
    assert (k >= v).any() and (k == 1).any() and (p == 1.0).any()


def test_adversarial_rows_have_ties_and_a_dominant_token_and_a_tied_top_pair():
    c = materialize(OP, {"B": 60, "V": 1000}, "fp16", 4, "adversarial")
    x = c.inputs["logits"].astype(np.float64)
    top = x.max(axis=1)
    n_top = (x == top[:, None]).sum(axis=1)
    assert (n_top == 2).any()                                                 # two tokens tied at the maximum
    gap = top - np.sort(x, axis=1)[:, -2]
    assert (gap >= 30).any()                                                  # one token carries ~all the mass
    assert all(len(np.unique(row)) < 400 for row in x)                        # grid: massive exact ties


def test_precision_trap_overflows_without_max_subtraction_and_loses_the_bulk_in_half_precision():
    for dtype in DTYPES:
        c = materialize(OP, {"B": 40, "V": 4099}, dtype, 6, "precision_trap")
        x, t = c.inputs["logits"].astype(np.float32), c.inputs["temperature"]
        off = np.abs(x.max(axis=1))
        assert off.min() >= 100                                              # huge logit magnitude on every row
        with np.errstate(all="ignore"):
            naive = np.exp(x / t[:, None]).sum(axis=1)                       # exp without max subtraction, fp32
        bad = ~np.isfinite(naive) | (naive == 0)
        assert bad.mean() > 0.9                                              # inf (offset > 0) or 0 (offset < 0)
        z = (x - x.max(axis=1, keepdims=True)) / t[:, None]
        w = np.exp(z)
        assert (w.sum(axis=1) > 1.0).all()
        # the bulk is a large share of the mass: dropping it (half-precision accumulation) moves the CDF a lot
        spikes = np.where(z > -0.5 * np.log(4099), w, 0.0).sum(axis=1)
        assert np.median(1.0 - spikes / w.sum(axis=1)) > 0.2


@pytest.mark.parametrize("dtype", DTYPES)
def test_logits_are_exactly_representable_and_finite_in_the_compute_dtype(dtype):
    for dist in DISTS:
        c = materialize(OP, {"B": 10, "V": 1000}, dtype, 9, dist)
        x = c.inputs["logits"]
        assert np.isfinite(x).all() and np.abs(x).max() <= 6.0e4
        np.testing.assert_array_equal(x, S.round_to(x, dtype))               # materialize's rounding is a no-op


# ------------------------------------------------------------------------- the stability certificate (why == is safe)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("shape", ({"B": 40, "V": 1000}, {"B": 6, "V": 4099}, {"B": 3, "V": 32000}),
                         ids=lambda s: f"{s['B']}x{s['V']}")
def test_every_row_is_certified_stable_and_the_certificate_agrees_with_the_reference(shape, dist, dtype):
    for seed in (1, 2):
        c = materialize(OP, shape, dtype, seed, dist)
        for r in range(shape["B"]):
            ok, tok = stability_certificate(c.inputs, r)
            assert ok, (shape, dist, dtype, seed, r)
            assert tok == c.reference["token"][r]


def _perturbed_token(x, temp, top_k, top_p, u, *, tau_scale=1.0, p_shift=0.0, extra_rel=0.0) -> int:
    """Reference semantics with the cutoff scaled by `tau_scale`, top_p shifted by `p_shift` and the probabilities
    perturbed by a deterministic relative error `extra_rel` (the three error sources a fp32 kernel has)."""
    v = x.size
    z = x / temp
    z = z - z.max()
    p = np.exp(z) * (1.0 + extra_rel * np.cos(z * 37.0))           # a function of z: equal logits stay exact ties
    p = p / p.sum()
    q = np.sort(p)[::-1]
    cum = np.cumsum(q)
    tau_k = q[top_k - 1] if 0 < top_k < v else 0.0
    tau_p = q[min(int(np.searchsorted(cum, min(max(top_p + p_shift, 1e-9), 1.0), side="left")), v - 1)] \
        if top_p < 1.0 else 0.0
    kept = p >= min(max(tau_k, tau_p) * tau_scale, q[0])                  # the top token is always kept
    cdf = np.cumsum(np.where(kept, p, 0.0))
    return min(int(np.searchsorted(cdf / cdf[-1], u, side="right")), v - 1)


@pytest.mark.parametrize("dist", DISTS)
def test_reference_token_survives_cutoff_mass_and_probability_perturbations(dist):
    """The task's stated slack, checked against an implementation that shares no code with the certificate."""
    c = materialize(OP, {"B": 50, "V": 4099}, "fp16", 5, dist)
    inp = c.inputs
    for r in range(50):
        args = (inp["logits"][r].astype(np.float64), float(inp["temperature"][r]), int(inp["top_k"][r]),
                float(inp["top_p"][r]), float(inp["u"][r]))
        want = int(c.reference["token"][r])
        for kw in ({"p_shift": 5e-5}, {"p_shift": -5e-5}, {"tau_scale": 1 - 5e-4}, {"extra_rel": 4e-5},
                   {"extra_rel": 4e-5, "p_shift": 5e-5, "tau_scale": 1 - 5e-4}):
            assert _perturbed_token(*args, **kw) == want, (dist, r, kw)


# -------------------------------------------- fp32 implementations reproduce the reference (the oracle's algorithm)
def _emulate_oracle_fp32(x, temp, top_k, top_p, u, *, zmin=-100.0, nprobe=8, rounds=6) -> int:
    """numpy float32 transcription of the Triton / Pallas oracles: cutoff bisection with NPROBE probes per round and a
    SEQUENTIAL fp32 cumulative sum (the pessimistic order) for the inverse CDF."""
    f32 = np.float32
    v = x.size
    x = x.astype(f32)
    inv_t = f32(1.0) / f32(temp)
    z = (x - x.max()) * inv_t
    w = np.exp(z)
    need = f32(top_p) * w.sum(dtype=f32)
    k_on, p_on = 0 < top_k < v, top_p < 1.0
    frac = (np.arange(nprobe, dtype=f32) + f32(1.0)) / f32(nprobe + 1)
    lo_k = lo_p = f32(zmin)
    hi_k = hi_p = f32(0.0)
    for _ in range(rounds):
        t_k = lo_k + (hi_k - lo_k) * frac
        t_p = lo_p + (hi_p - lo_p) * frac
        cnt = (z[None, :] >= t_k[:, None]).sum(axis=1)
        mass = np.where(z[None, :] >= t_p[:, None], w[None, :], f32(0.0)).sum(axis=1, dtype=f32)
        ok_k = (cnt >= top_k) & k_on
        ok_p = (mass >= need) & p_on
        lo_k, hi_k = np.max(np.where(ok_k, t_k, lo_k)), np.min(np.where(ok_k, hi_k, t_k))
        lo_p, hi_p = np.max(np.where(ok_p, t_p, lo_p)), np.min(np.where(ok_p, hi_p, t_p))
    kw = np.where(z >= max(lo_k, lo_p), w, f32(0.0))
    cs = np.cumsum(kw, dtype=f32)
    hit = np.flatnonzero(cs > f32(u) * cs[-1])
    return int(hit[0]) if hit.size else int(np.flatnonzero(kw > 0)[-1])


def _emulate_library_fp32(x, temp, top_k, top_p, u) -> int:
    """float32 softmax + full sort + fp32 cumsum (what a torch / jnp sampler does)."""
    f32 = np.float32
    v = x.size
    z = x.astype(f32) / f32(temp)
    z = z - z.max()
    w = np.exp(z)
    p = w / w.sum(dtype=f32)
    q = np.sort(p)[::-1]
    cum = np.cumsum(q, dtype=f32)
    tau_k = q[top_k - 1] if 0 < top_k < v else f32(0.0)
    tau_p = q[min(int(np.searchsorted(cum, f32(top_p), side="left")), v - 1)] if top_p < 1.0 else f32(0.0)
    kept = np.where(p >= max(tau_k, tau_p), p, f32(0.0))
    c = np.cumsum(kept, dtype=f32)
    return min(int((c <= f32(u) * c[-1]).sum()), v - 1)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("shape", ({"B": 30, "V": 1000}, {"B": 8, "V": 50257}, {"B": 3, "V": 151936}),
                         ids=lambda s: f"{s['B']}x{s['V']}")
def test_fp32_implementations_reproduce_the_reference_token(shape, dist, dtype):
    c = materialize(OP, shape, dtype, 13, dist)
    inp = c.inputs
    for r in range(shape["B"]):
        args = (inp["logits"][r], float(inp["temperature"][r]), int(inp["top_k"][r]), float(inp["top_p"][r]),
                float(inp["u"][r]))
        want = int(c.reference["token"][r])
        assert _emulate_oracle_fp32(*args) == want, ("oracle algorithm", dist, r)
        assert _emulate_library_fp32(*args) == want, ("library algorithm", dist, r)


def test_wrong_implementations_are_caught():
    """Each classic mistake changes the token on a visible fraction of rows (the cases are not vacuous)."""
    def rows(dist, dtype="fp16", shape=None):
        c = materialize(OP, shape or {"B": 100, "V": 1000}, dtype, 21, dist)
        inp = c.inputs
        for r in range(inp["u"].size):
            yield (inp["logits"][r].astype(np.float64), float(inp["temperature"][r]), int(inp["top_k"][r]),
                   float(inp["top_p"][r]), float(inp["u"][r])), int(c.reference["token"][r])

    def miss(dist, mutate, **kw):
        bad = n = 0
        for args, want in rows(dist, **kw):
            n += 1
            bad += int(mutate(*args) != want)
        return bad / n

    assert miss("normal", _perturbed_token) == 0.0                                  # sanity: no mutation, no misses
    assert miss("normal", lambda x, t, k, p, u: _perturbed_token(x, t, k, 1.0, u)) > 0.15           # ignores top_p
    assert miss("normal", lambda x, t, k, p, u: _perturbed_token(x, t, 0, p, u)) > 0.05             # ignores top_k
    assert miss("normal", lambda x, t, k, p, u: _perturbed_token(x, 1.0, k, p, u)) > 0.15           # ignores temperature
    assert miss("adversarial", lambda x, t, k, p, u: _perturbed_token(x, t, k, p, u, tau_scale=1.0 + 1e-3)) > 0.02
    # fp16 accumulation of the normaliser (bulk dropped) on the trap rows
    def half_sum(x, t, k, p, u):
        z = (x - x.max()) / t
        s16 = np.add.accumulate(np.exp(z).astype(np.float16), dtype=np.float16)[-1]
        s = float(np.exp(z).sum())
        scale = float(s16) / s
        return _perturbed_token(x, t, k, p, u, extra_rel=0.0) if abs(scale - 1) < 1e-3 else \
            _perturbed_token(x, t, k, p, min(u * scale, 0.999999))
    assert miss("precision_trap", half_sum, shape={"B": 60, "V": 4099}) > 0.1


# ------------------------------------------------------------------------------------------ shapes and SOL
@pytest.mark.parametrize("platform", ("gpu", "tpu"))
def test_spec_shape_class_sol_and_timing_shapes(platform):
    spec = load_spec(ROOT / "specs" / f"sampling-{platform}")
    dev = load_device({"gpu": "t4", "tpu": "tpu_v5e"}[platform])
    dtype = dev.default_dtype
    assert spec.operator == OP.name and spec.shape_params == ("B", "V")
    assert all(in_shape_class(spec, s) for s in OP.visible_shapes)
    assert {1000, 4099, 32000, 50257, 128256, 151936} == set(spec.shape_class["V"]["choices"])
    assert 50257 % 128 != 0 and 4099 % 128 != 0                     # tail handling is exercised
    rng = np.random.default_rng(0)
    trace = TraceStats(step_tokens=rng.integers(1, 2000, 500), step_decode=rng.integers(1, 120, 500),
                       step_prefill_tokens=rng.integers(0, 1500, 500), ctx_lens=rng.integers(1, 4000, 500),
                       prompt_lens=rng.integers(1, 3000, 100), provenance={"source": "test"})
    shapes = timing_shapes(spec, OP, trace, 0, 4)
    assert len(shapes) >= 2
    floor = 5.0e-6
    for s in shapes:
        assert s["V"] in (128256, 151936) and 32 <= s["B"] <= 256
        assert sol_seconds(spec.sol, s, dtype, dev) >= floor
    # SOL bytes: logits once + temperature, top_k, top_p, u in + token out (5 x 4 bytes per row)
    s = {"B": 7, "V": 1000}
    assert eval_expr(spec.sol["bytes"], {**s, "dtype_bytes": 2}) == 7 * 1000 * 2 + 7 * 20
    c = materialize(OP, s, dtype, 0, "normal")
    other = sum(c.inputs[n].nbytes for n in ("temperature", "top_k", "top_p", "u")) + c.reference["token"].nbytes
    assert other == 7 * 20


def test_smallest_shapes_are_tiny_so_the_cpu_lane_stays_fast():
    for platform in ("gpu", "tpu"):
        spec = load_spec(ROOT / "specs" / f"sampling-{platform}")
        assert min(spec.shape_class["V"]["choices"]) <= 1000 and spec.shape_class["B"]["min"] == 1
