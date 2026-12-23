"""ragged-prefill-attn: the float64 reference is checked against an independent implementation (torch SDPA per
sequence, float64) for every distribution, plus the ragged-batch invariants (`cu_seqlens`), causality / sequence
isolation / GQA mapping, determinism, the SOL lower bound and the strength of the precision trap."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from servekernel.devices import load_device
from servekernel.distributions import names
from servekernel.ops import get_operator, materialize
from servekernel.ops.ragged_prefill_attn import MAX_SEQS, MAX_TOKENS, sequence_lengths
from servekernel.safe_expr import eval_expr
from servekernel.shapes.sampler import in_shape_class
from servekernel.sol import sol_seconds
from servekernel.spec import load_spec

torch = pytest.importorskip("torch")
F = torch.nn.functional

OP = get_operator("ragged-prefill-attn")
SPECS = Path(__file__).resolve().parents[1] / "specs"
GPU_SPEC = load_spec(SPECS / "ragged-prefill-attn-gpu")
TPU_SPEC = load_spec(SPECS / "ragged-prefill-attn-tpu")

SMALL_SHAPES = [
    {"N": 1, "B": 1, "Hkv": 1, "G": 1, "D": 64},                # a single token
    {"N": 7, "B": 7, "Hkv": 2, "G": 4, "D": 64},                # only length-1 sequences
    {"N": 33, "B": 4, "Hkv": 2, "G": 4, "D": 64},
    {"N": 130, "B": 5, "Hkv": 1, "G": 8, "D": 128},
    {"N": 700, "B": 1, "Hkv": 1, "G": 4, "D": 64},              # one sequence longer than the reference's row block
    {"N": 640, "B": 2, "Hkv": 1, "G": 1, "D": 128},
]
DTYPES = ["fp16", "bf16"]


def _torch_sdpa(q, k, v, cu):
    """Independent implementation: PyTorch scaled_dot_product_attention per sequence, float64, GQA by repeat."""
    hq, hkv = q.shape[1], k.shape[1]
    out = np.empty(q.shape, dtype=np.float64)
    for a, b in itertools.pairwise(cu):
        a, b = int(a), int(b)
        qs = torch.from_numpy(np.ascontiguousarray(q[a:b])).permute(1, 0, 2)
        ks = torch.from_numpy(np.ascontiguousarray(k[a:b])).permute(1, 0, 2).repeat_interleave(hq // hkv, dim=0)
        vs = torch.from_numpy(np.ascontiguousarray(v[a:b])).permute(1, 0, 2).repeat_interleave(hq // hkv, dim=0)
        out[a:b] = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True).permute(1, 0, 2).numpy()
    return out


def _case(shape, dist, dtype="fp16", seed=5):
    return materialize(OP, shape, dtype, seed, dist)


# ------------------------------------------------------------------------------------------ reference vs torch
@pytest.mark.parametrize("dist", names())
@pytest.mark.parametrize("shape", SMALL_SHAPES, ids=lambda s: "N{N}B{B}H{Hkv}G{G}D{D}".format(**s))
def test_reference_matches_torch_sdpa_float64(shape, dist):
    case = _case(shape, dist, "fp16" if shape["D"] == 64 else "bf16")
    q, k, v, cu = (case.inputs[n].astype(np.float64) if n != "cu_seqlens" else case.inputs[n]
                   for n in ("q", "k", "v", "cu_seqlens"))
    want = _torch_sdpa(q, k, v, cu)
    got = case.reference["out"]
    assert got.shape == q.shape and got.dtype == np.float64
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("dist", names())
def test_reference_is_deterministic(dist):
    shape = SMALL_SHAPES[3]
    a, b = _case(shape, dist), _case(shape, dist)
    for name in ("q", "k", "v", "cu_seqlens"):
        assert np.array_equal(a.inputs[name], b.inputs[name])
    assert np.array_equal(a.reference["out"], b.reference["out"])
    assert not np.array_equal(a.inputs["q"], _case(shape, dist, seed=6).inputs["q"])


# ------------------------------------------------------------------------------------------ cu_seqlens invariants
@pytest.mark.parametrize("dist", names())
@pytest.mark.parametrize("n,b", [(1, 1), (5, 5), (6, 5), (40, 3), (257, 32), (8192, 32), (8192, 1), (64, 32)])
def test_cu_seqlens_invariants(n, b, dist):
    shape = {"N": n, "B": b, "Hkv": 1, "G": 1, "D": 64}
    assert OP.shape_ok(shape)
    lens = sequence_lengths(n, b, dist, seed=3)
    assert lens.shape == (b,) and lens.min() >= 1 and int(lens.sum()) == n
    assert np.array_equal(lens, sequence_lengths(n, b, dist, seed=3))
    cu = OP.make_inputs(shape, "fp16", 3, dist)["cu_seqlens"]
    assert cu.dtype == np.int32 and cu.shape == (b + 1,)
    assert cu[0] == 0 and cu[-1] == n and (np.diff(cu) >= 1).all()
    assert np.array_equal(np.diff(cu), lens)


def test_partition_depends_on_seed_and_distribution_shapes_the_split():
    assert not np.array_equal(sequence_lengths(500, 8, "normal", 1), sequence_lengths(500, 8, "normal", 2))
    adv = sequence_lengths(500, 8, "adversarial", 1)
    assert sorted(adv.tolist()) == [1] * 7 + [493]                         # one huge sequence + many length-1
    ht = sequence_lengths(2000, 16, "heavy_tail", 1)
    assert ht.max() > 4 * ht.mean() and ht.min() >= 1 and int(ht.sum()) == 2000
    with pytest.raises(ValueError):
        sequence_lengths(3, 4, "normal", 0)
    assert not OP.shape_ok({"N": 3, "B": 4, "Hkv": 1, "G": 1, "D": 64})


# ------------------------------------------------------------------------------------------ semantics
def test_tokens_never_attend_across_sequences_and_never_to_the_future():
    shape = {"N": 90, "B": 3, "Hkv": 2, "G": 4, "D": 64}
    case = _case(shape, "normal")
    inp = {k: v.astype(np.float64) if k != "cu_seqlens" else v for k, v in case.inputs.items()}
    cu = inp["cu_seqlens"]
    base = OP.reference(inp, shape, "fp16")["out"]
    rng = np.random.default_rng(0)
    s = 1                                                                  # perturb the middle sequence's k and v
    a, e = int(cu[s]), int(cu[s + 1])
    pert = {**inp, "k": inp["k"].copy(), "v": inp["v"].copy()}
    pert["k"][a:e] = rng.standard_normal(pert["k"][a:e].shape) * 3
    pert["v"][a:e] = rng.standard_normal(pert["v"][a:e].shape) * 3
    out = OP.reference(pert, shape, "fp16")["out"]
    assert np.array_equal(out[:a], base[:a]) and np.array_equal(out[e:], base[e:])      # other sequences untouched
    assert not np.allclose(out[a:e], base[a:e])
    j = a + (e - a) // 2                                                   # perturb key/value j only
    pert = {**inp, "k": inp["k"].copy(), "v": inp["v"].copy()}
    pert["k"][j] += 5.0
    pert["v"][j] -= 5.0
    out = OP.reference(pert, shape, "fp16")["out"]
    assert np.array_equal(out[:j], base[:j]) and np.array_equal(out[e:], base[e:])      # earlier tokens do not see it
    assert not np.allclose(out[j:e], base[j:e])


def test_gqa_head_mapping():
    shape = {"N": 50, "B": 3, "Hkv": 2, "G": 4, "D": 64}
    case = _case(shape, "heavy_tail")
    inp = {k: v.astype(np.float64) if k != "cu_seqlens" else v for k, v in case.inputs.items()}
    got = OP.reference(inp, shape, "fp16")["out"]
    # query head h reads kv head h // G: expand k and v by hand and run the same operator with G = 1
    rep = {**inp, "k": np.repeat(inp["k"], 4, axis=1), "v": np.repeat(inp["v"], 4, axis=1)}
    flat = OP.reference(rep, {**shape, "Hkv": 8, "G": 1}, "fp16")["out"]
    assert np.array_equal(got, flat)


def test_scale_and_causal_pairs_by_hand():
    rng = np.random.default_rng(1)
    d = 64
    q, k, v = (rng.standard_normal((2, 1, d)) for _ in range(3))
    out = OP.reference({"q": q, "k": k, "v": v, "cu_seqlens": np.array([0, 2], np.int32)},
                       {"N": 2, "B": 1, "Hkv": 1, "G": 1, "D": d}, "fp16")["out"]
    s = np.array([q[1, 0] @ k[0, 0], q[1, 0] @ k[1, 0]]) * d ** -0.5               # token 1 sees tokens 0 and 1
    w = np.exp(s - s.max())
    w /= w.sum()
    np.testing.assert_allclose(out[0, 0], v[0, 0], rtol=1e-12)                     # token 0 sees only itself
    np.testing.assert_allclose(out[1, 0], w[0] * v[0, 0] + w[1] * v[1, 0], rtol=1e-12)


@pytest.mark.parametrize("dist", names())
def test_length_one_sequences_return_v(dist):
    shape = {"N": 12, "B": 12, "Hkv": 2, "G": 4, "D": 64}
    case = _case(shape, dist)
    v = case.inputs["v"].astype(np.float64)
    want = np.repeat(v, 4, axis=1)                                         # softmax over one key is exactly 1
    np.testing.assert_allclose(case.reference["out"], want, rtol=1e-12, atol=1e-12)


# ------------------------------------------------------------------------------------------ distributions
def test_precision_trap_is_finite_in_the_compute_dtype_and_stays_in_range():
    for dtype in DTYPES:
        c = _case({"N": 200, "B": 4, "Hkv": 2, "G": 4, "D": 128}, "precision_trap", dtype)
        for name in ("q", "k", "v"):
            assert np.isfinite(c.inputs[name]).all() and np.abs(c.inputs[name]).max() < 100
        assert np.isfinite(c.reference["out"]).all()
    c = _case({"N": 200, "B": 4, "Hkv": 2, "G": 4, "D": 128}, "heavy_tail", "fp16")
    assert np.abs(c.inputs["v"]).max() <= 8.0 and np.abs(c.inputs["q"]).max() > 8.0     # tail kept on q and k


def _scores(q, kk, dtype):
    """[Hq, N, N] raw q.k scores (batched BLAS matmul, no einsum)."""
    return q.transpose(1, 0, 2).astype(dtype) @ kk.transpose(1, 2, 0).astype(dtype)


def _dense_attention(q, k, v, cu, *, stable=True, score_dtype=None):
    """Dense [Hq, N, N] block-diagonal-causal attention in float32 (independent of the reference), with the two
    classic mistakes switchable: no max subtraction, and scores rounded to a half-precision dtype."""
    n, hq, d = q.shape
    g = hq // k.shape[1]
    kk, vv = np.repeat(k, g, axis=1), np.repeat(v, g, axis=1)
    seq = np.searchsorted(cu, np.arange(n), side="right")
    mask = (seq[:, None] == seq[None, :]) & (np.arange(n)[None, :] <= np.arange(n)[:, None])
    with np.errstate(over="ignore", invalid="ignore"):
        s = _scores(q, kk, np.float32) * np.float32(d ** -0.5)
        if score_dtype is not None:
            s = s.astype(score_dtype).astype(np.float32)
        s = np.where(mask[None], s, np.float32(-np.inf))
        if stable:
            s = s - s.max(axis=-1, keepdims=True)
        p = np.exp(s)
        p = p / p.sum(axis=-1, keepdims=True)
        return (p @ vv.transpose(1, 0, 2).astype(np.float32)).transpose(1, 0, 2).astype(np.float64)


@pytest.mark.parametrize("dtype,half", [("fp16", np.float16), ("bf16", None)])
def test_precision_trap_defeats_naive_softmax_and_half_precision_scores(dtype, half):
    if half is None:
        ml_dtypes = pytest.importorskip("ml_dtypes")
        half = ml_dtypes.bfloat16
    shape = {"N": 512, "B": 2, "Hkv": 2, "G": 4, "D": 128}
    c = _case(shape, "precision_trap", dtype, seed=2)
    q, k, v, cu = c.inputs["q"], c.inputs["k"], c.inputs["v"], c.inputs["cu_seqlens"]
    ref = c.reference["out"]
    tol = {"fp16": (1e-2, 1e-2), "bf16": (3e-2, 3e-2)}[dtype]

    def n_bad(out):
        out = np.nan_to_num(out, nan=1e9, posinf=1e9, neginf=-1e9)
        return int((np.abs(out - ref) > tol[0] + tol[1] * np.abs(ref)).sum())

    assert n_bad(_dense_attention(q, k, v, cu)) == 0                        # fp32 + max subtraction is fine
    assert not np.isfinite(_dense_attention(q, k, v, cu, stable=False)).all()   # exp overflows / underflows to 0/0
    assert n_bad(_dense_attention(q, k, v, cu, score_dtype=half)) > 0       # rounded scores are off by O(0.1..1)
    assert np.abs(_scores(q, np.repeat(k, 4, axis=1), np.float64)).max() * shape["D"] ** -0.5 > 100


# ------------------------------------------------------------------------------------------ SOL + shapes
def test_both_specs_share_class_and_sol_and_visible_shapes_are_valid():
    assert GPU_SPEC.sol == TPU_SPEC.sol and GPU_SPEC.shape_class == TPU_SPEC.shape_class
    assert GPU_SPEC.shape_class["N"]["max"] == MAX_TOKENS and GPU_SPEC.shape_class["B"]["max"] == MAX_SEQS
    assert len(OP.visible_shapes) >= 2
    for spec in (GPU_SPEC, TPU_SPEC):
        for s in OP.visible_shapes:
            assert in_shape_class(spec, s) and OP.shape_ok(s)


@pytest.mark.parametrize("dist", names())
def test_sol_flops_is_a_lower_bound_and_bytes_are_exact(dist):
    sol = GPU_SPEC.sol
    for n, b in [(1, 1), (9, 3), (100, 7), (1000, 1), (1000, 32), (4096, 5), (8192, 32), (8192, 2)]:
        for seed in range(3):
            lens = sequence_lengths(n, b, dist, seed).astype(np.float64)
            hkv, g, d = 4, 8, 128
            exact = 4.0 * (hkv * g) * d * float(np.sum(lens * (lens + 1) / 2))     # QK^T + PV, causal pairs
            bound = eval_expr(sol["flops"], {"N": n, "B": b, "Hkv": hkv, "G": g, "D": d})
            assert 0 < bound <= exact * (1 + 1e-12)
    shape = {"N": 90, "B": 3, "Hkv": 2, "G": 4, "D": 64}
    case = _case(shape, dist)
    nbytes = sum(a.size for n_, a in case.inputs.items() if n_ in ("q", "k", "v")) * 2 \
        + case.reference["out"].size * 2 + case.inputs["cu_seqlens"].nbytes
    assert eval_expr(sol["bytes"], {**shape, "dtype_bytes": 2}) == nbytes


def test_timing_shapes_are_in_class_and_above_the_launch_bound_floor():
    pytest.importorskip("bench")
    from servekernel.shapes.sampler import timing_shapes
    from servekernel.shapes.trace import simulate_mixed_trace
    trace = simulate_mixed_trace(seed=0)
    for spec, dev_id, dtype in ((GPU_SPEC, "t4", "fp16"), (TPU_SPEC, "tpu_v5e", "bf16")):
        dev = load_device(dev_id)
        shapes = timing_shapes(spec, OP, trace, seed=1, n=4)
        assert len(shapes) == 4
        for s in shapes:
            assert in_shape_class(spec, s) and OP.shape_ok(s)
            assert sol_seconds(spec.sol, s, dtype, dev) >= 5.0e-6
    assert any(s["B"] == 1 for s in shapes) and any(s["B"] > 1 for s in shapes)
