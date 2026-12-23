"""paged-decode-gqa: the numpy float64 reference vs an independent torch implementation, plus the generator contracts
(block-table adversity, determinism), the SOL lower bound, and "bug models" proving that the inputs punish the mistakes
the instruction warns about (and do not punish a correct fp32-accumulating kernel)."""
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from servekernel.devices import load_device
from servekernel.dtypes import round_to
from servekernel.ops import get_operator, materialize
from servekernel.ops import paged_decode_gqa as M
from servekernel.safe_expr import eval_expr
from servekernel.shapes.sampler import in_shape_class, sample_shapes, timing_shapes
from servekernel.shapes.trace import TraceStats
from servekernel.sol import sol_seconds
from servekernel.spec import load_spec

OP = get_operator("paged-decode-gqa")
DISTS = ("normal", "heavy_tail", "adversarial", "precision_trap")
SPECS = Path(__file__).resolve().parent.parent / "specs"
TASKS = (("paged-decode-gqa-gpu", "t4", "fp16"), ("paged-decode-gqa-tpu", "tpu_v5e", "bf16"))
SHAPES = [
    {"B": 1, "L": 1, "Hkv": 1, "G": 1, "D": 64, "PS": 16},
    {"B": 2, "L": 2, "Hkv": 2, "G": 1, "D": 64, "PS": 16},
    {"B": 3, "L": 300, "Hkv": 2, "G": 4, "D": 64, "PS": 16},
    {"B": 6, "L": 1000, "Hkv": 2, "G": 4, "D": 128, "PS": 32},
    {"B": 5, "L": 600, "Hkv": 4, "G": 8, "D": 128, "PS": 32},
    {"B": 9, "L": 700, "Hkv": 1, "G": 8, "D": 64, "PS": 16},
]
MID = {"B": 6, "L": 1500, "Hkv": 2, "G": 4, "D": 128, "PS": 16}      # shape used by the bug-model tests


def ID(s):
    return f"B{s['B']}L{s['L']}H{s['Hkv']}G{s['G']}D{s['D']}P{s['PS']}"


def _case(shape, dist, dtype="fp16", seed=3):
    return materialize(OP, shape, dtype, seed, dist)


# ------------------------------------------------------------------------------------------- reference vs torch
def _torch_sdpa(inputs):
    """float64 torch SDPA over explicitly gathered K/V; GQA expressed by viewing Hq as [Hkv, G] query rows."""
    q = torch.from_numpy(inputs["q"].astype(np.float64))
    kc, vc = (torch.from_numpy(inputs[n].astype(np.float64)) for n in ("k_cache", "v_cache"))
    bt, lens = torch.from_numpy(inputs["block_table"]).long(), inputs["seq_lens"]
    n_seq, hq, d = q.shape
    ps, hkv = kc.shape[1], kc.shape[2]
    out = []
    for b in range(n_seq):
        n = int(lens[b])
        pages = bt[b, : -(-n // ps)]
        k = kc.index_select(0, pages).reshape(-1, hkv, d)[:n].permute(1, 0, 2)       # [Hkv, n, D]
        v = vc.index_select(0, pages).reshape(-1, hkv, d)[:n].permute(1, 0, 2)
        o = torch.nn.functional.scaled_dot_product_attention(q[b].reshape(hkv, hq // hkv, d), k, v)
        out.append(o.reshape(hq, d))
    return torch.stack(out).numpy()


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("shape", SHAPES, ids=ID)
def test_reference_matches_torch_sdpa_float64(shape, dist, dtype):
    c = _case(shape, dist, dtype)
    want = _torch_sdpa(c.inputs)
    got = c.reference["out"]
    assert got.shape == (shape["B"], shape["Hkv"] * shape["G"], shape["D"]) and got.dtype == np.float64
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9 * max(1.0, float(np.abs(want).max())))


# ------------------------------------------------------------------------------------------------- generator
def _unpack(shape, dist, dtype="fp16", seed=3, with_reference=False):
    """(case or None, inputs, seq_lens, block_table, pool size, pages per sequence). Cheap unless `with_reference`."""
    c = _case(shape, dist, dtype, seed) if with_reference else None
    i = c.inputs if c is not None else OP.make_inputs(shape, dtype, seed, dist)
    lens, bt = i["seq_lens"].astype(np.int64), i["block_table"]
    return c, i, lens, bt, i["k_cache"].shape[0], -(-lens // shape["PS"])


@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("shape", SHAPES, ids=ID)
def test_table_and_length_invariants(shape, dist):
    _, i, lens, bt, pool, npg = _unpack(shape, dist)
    n_seq, ps = shape["B"], shape["PS"]
    assert i["block_table"].dtype == np.int32 and i["seq_lens"].dtype == np.int32
    assert bt.shape == (n_seq, int(npg.max())) and lens.shape == (n_seq,)
    assert int(lens.sum()) == shape["L"] and lens.min() >= 1 and lens.max() <= M.S_CAP
    assert i["k_cache"].shape == i["v_cache"].shape == (pool, ps, shape["Hkv"], shape["D"])
    assert i["q"].shape == (n_seq, shape["Hkv"] * shape["G"], shape["D"])
    if n_seq > 1:
        assert lens.min() == 1                                       # a length-1 sequence is always present
    used = np.arange(bt.shape[1])[None, :] < npg[:, None]
    assert ((bt[used] >= 0) & (bt[used] < pool)).all()                # live entries are real pages
    assert ((bt[~used] < 0) | (bt[~used] >= pool)).all()              # everything else is INVALID
    assert len(np.unique(bt[used])) < pool                            # spare pages nobody references exist
    for k in ("q", "k_cache", "v_cache"):
        assert np.isfinite(i[k]).all()


@pytest.mark.parametrize("dist", DISTS)
def test_invalid_entries_use_both_negative_and_out_of_range_ids(dist):
    _, _, _, bt, pool, _ = _unpack({"B": 8, "L": 400, "Hkv": 1, "G": 1, "D": 64, "PS": 16}, dist)
    assert (bt == -1).any() and (bt >= pool).any()


@pytest.mark.parametrize("dist", DISTS)
def test_pages_are_scattered_and_exclusive_except_in_adversarial(dist):
    shape = {"B": 6, "L": 1500, "Hkv": 1, "G": 1, "D": 64, "PS": 16}
    for seed in range(4):
        _, _, lens, bt, _, npg = _unpack(shape, dist, seed=seed)
        used_ids = np.concatenate([bt[b, : npg[b]] for b in range(shape["B"])])
        longest = bt[int(np.argmax(npg)), : int(npg.max())]
        assert len(longest) > 8 and (np.diff(longest) != 1).any()    # not a contiguous run of pages
        assert not np.array_equal(np.sort(used_ids), np.arange(len(used_ids)))   # nor a prefix of the pool
        shared = len(used_ids) != len(np.unique(used_ids))
        if dist != "adversarial":
            assert not shared
        else:
            assert shared                                             # prefix sharing between rows
            ids, counts = np.unique(used_ids, return_counts=True)
            for pid in ids[counts > 1]:                               # shared pages are FULL pages of every row using them
                rows, cols = np.nonzero(bt == pid)
                assert len(rows) > 1 and (cols < lens[rows] // shape["PS"]).all()


def test_some_sequence_ends_exactly_on_a_page_boundary():
    for shape in SHAPES[3:5]:
        for seed in range(6):
            lens = M._lengths(shape, seed)
            assert (lens % shape["PS"] == 0).any() and (lens % shape["PS"] != 0).any()


@pytest.mark.parametrize("dist", DISTS)
def test_never_read_slots_hold_large_finite_garbage(dist):
    shape = SHAPES[3]
    _, i, lens, bt, pool, _ = _unpack(shape, dist)
    live = M._live_mask(bt, lens, shape["PS"], pool)
    assert live.sum() == shape["L"] or dist == "adversarial"          # every live token slot is addressed exactly once
    assert (~live).any()
    kd, vd = i["k_cache"][~live], i["v_cache"][~live]
    assert np.abs(kd).mean() > 20 and np.abs(vd).mean() > 300         # dwarfs live data of every distribution
    assert np.abs(kd).max() < 65504 and np.abs(vd).max() < 65504


@pytest.mark.parametrize("dist", DISTS)
def test_reference_never_reads_dead_slots_or_invalid_entries(dist):
    shape = SHAPES[3]
    c, i, lens, bt, pool, npg = _unpack(shape, dist, with_reference=True)
    rng = np.random.default_rng(0)
    live = M._live_mask(bt, lens, shape["PS"], pool)
    k2, v2, bt2 = i["k_cache"].copy(), i["v_cache"].copy(), bt.copy()
    k2[~live] = rng.standard_normal(k2[~live].shape) * 5
    v2[~live] = rng.standard_normal(v2[~live].shape) * 5
    bt2[np.arange(bt.shape[1])[None, :] >= npg[:, None]] = pool + 12345
    inp2 = {**i, "k_cache": k2, "v_cache": v2, "block_table": bt2}
    ref_in = {k: (v.astype(np.float64) if v.dtype.kind == "f" else v) for k, v in inp2.items()}
    assert np.array_equal(M._reference(ref_in, shape, "fp16")["out"], c.reference["out"])


@pytest.mark.parametrize("dist", DISTS)
def test_make_inputs_is_deterministic_and_seed_sensitive(dist):
    shape = SHAPES[4]
    a, b = OP.make_inputs(shape, "fp16", 17, dist), OP.make_inputs(shape, "fp16", 17, dist)
    assert a.keys() == b.keys() == {"q", "k_cache", "v_cache", "block_table", "seq_lens"}
    for key in a:
        assert np.array_equal(a[key], b[key]) and a[key].dtype == b[key].dtype
    c = OP.make_inputs(shape, "fp16", 18, dist)
    assert not np.array_equal(a["q"], c["q"]) and not np.array_equal(a["k_cache"], c["k_cache"])


def test_distributions_differ_but_share_block_structure_except_sharing():
    shape = SHAPES[4]
    by = {d: OP.make_inputs(shape, "fp16", 5, d) for d in DISTS}
    assert all(np.array_equal(by[d]["seq_lens"], by["normal"]["seq_lens"]) for d in DISTS)
    for d in DISTS[1:]:
        assert not np.array_equal(by[d]["q"], by["normal"]["q"])
    assert np.array_equal(by["normal"]["block_table"], by["precision_trap"]["block_table"])


@pytest.mark.parametrize("dtype,limit", [("fp16", 65504.0), ("bf16", 3.0e38)])
@pytest.mark.parametrize("dist", DISTS)
def test_inputs_and_outputs_are_finite_and_representable(dist, dtype, limit):
    for shape in SHAPES:
        c = _case(shape, dist, dtype)
        assert np.isfinite(c.reference["out"]).all() and np.abs(c.reference["out"]).max() < limit


def test_shape_ok_bounds():
    ok = M.shape_ok
    base = {"Hkv": 1, "G": 1, "D": 64, "PS": 16}
    assert ok({**base, "B": 1, "L": 1}) and ok({**base, "B": 1, "L": M.S_CAP}) and not ok({**base, "B": 1, "L": M.S_CAP + 1})
    assert ok({**base, "B": 2, "L": 2}) and not ok({**base, "B": 2, "L": 1})
    assert ok({**base, "B": 2, "L": M.S_CAP + 1}) and not ok({**base, "B": 2, "L": M.S_CAP + 2})   # a length-1 row must fit
    assert ok({**base, "B": 64, "L": 131072}) and not ok({**base, "B": 64, "L": 64 * M.S_CAP})


@pytest.mark.parametrize("b,total", [(1, 1), (1, 8192), (2, 2), (2, 8193), (3, 3), (64, 64), (64, 131072),
                                     (64, 63 * 8192 + 1), (7, 5000), (40, 700)])
def test_length_partition_extremes(b, total):
    shape = {"B": b, "L": total, "Hkv": 1, "G": 1, "D": 64, "PS": 16}
    assert M.shape_ok(shape)
    for seed in range(5):
        lens = M._lengths(shape, seed)
        assert lens.sum() == total and lens.min() >= 1 and lens.max() <= M.S_CAP and len(lens) == b
        if b > 1:
            assert lens.min() == 1


def test_hidden_shape_sampler_yields_valid_shapes():
    for task, _, _ in TASKS:
        spec = load_spec(SPECS / task)
        shapes = sample_shapes(spec, OP, seed=1, n=37)
        assert len(shapes) == 37 and all(OP.shape_ok(s) and in_shape_class(spec, s) for s in shapes)


# ------------------------------------------------------------------------- bug models: do the inputs punish them?
def _tolerance(dtype):
    return load_device({"fp16": "t4", "bf16": "tpu_v5e"}[dtype]).tolerance[dtype]


def _violations(c, got, tol):
    ref = c.reference["out"]
    got = np.asarray(got, dtype=np.float64)
    bad = ~np.isfinite(got) | (np.abs(got - ref) > tol["atol"] + tol["rtol"] * np.abs(ref))
    return int(bad.sum())


def _model(c, dtype, *, mask_tail=True, max_sub=True, scale=True, kv_div=True, score_dt=None, pv_dt=None):
    """Attention computed the way a (possibly buggy) kernel would. Default = a correct kernel: fp32 scores, fp32 online
    softmax, probabilities rounded to the compute dtype for the P @ V product (tl.dot / MXU operand), fp32 denominator."""
    inp = c.inputs
    q, kc, vc = (inp[n].astype(np.float32) for n in ("q", "k_cache", "v_cache"))
    bt, lens = inp["block_table"], inp["seq_lens"]
    n_seq, hq, d = q.shape
    ps, hkv = kc.shape[1], kc.shape[2]
    g = hq // hkv
    out = np.zeros((n_seq, hq, d), dtype=np.float64)
    with np.errstate(all="ignore"):
        for b in range(n_seq):
            n = int(lens[b])
            pages = bt[b, : -(-n // ps)]
            kb, vb = kc[pages].reshape(-1, hkv, d), vc[pages].reshape(-1, hkv, d)
            if mask_tail:
                kb, vb = kb[:n], vb[:n]
            for h in range(hq):
                j = h // g if kv_div else h % hkv
                s = (kb[:, j] @ q[b, h]) * np.float32(d ** -0.5 if scale else 1.0)
                if score_dt is not None:
                    s = s.astype(score_dt).astype(np.float32)
                p = np.exp(s - s.max() if max_sub else s)
                den = float(p.astype(np.float64).sum())
                if pv_dt is not None:                                  # unnormalised p * V summed in a narrow dtype
                    num = np.sum(p.astype(pv_dt)[:, None] * vb[:, j].astype(pv_dt), axis=0, dtype=pv_dt)
                else:
                    num = round_to(p, dtype).astype(np.float64) @ vb[:, j].astype(np.float64)
                out[b, h] = num.astype(np.float64) / den
    return out


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("dist", DISTS)
def test_a_correct_fp32_kernel_passes_every_distribution(dist, dtype):
    tol = _tolerance(dtype)
    for seed in range(3):
        c = _case(MID, dist, dtype, seed)
        assert _violations(c, _model(c, dtype), tol) == 0


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("bug", ["no_tail_mask", "wrong_kv_head", "no_scale"])
def test_structural_bugs_fail_under_every_distribution(bug, dist, dtype):
    tol = _tolerance(dtype)
    kw = {"no_tail_mask": {"mask_tail": False}, "wrong_kv_head": {"kv_div": False}, "no_scale": {"scale": False}}[bug]
    assert sum(_violations(c, _model(c, dtype, **kw), tol) for c in (_case(MID, dist, dtype, s) for s in range(3))) > 0


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_precision_trap_defeats_naive_softmax_and_narrow_storage(dtype):
    tol = _tolerance(dtype)
    narrow = np.float16 if dtype == "fp16" else ml_dtypes.bfloat16
    c = _case(MID, "precision_trap", dtype, 0)
    naive = _model(c, dtype, max_sub=False)                              # exp() without max subtraction (fp32)
    assert (~np.isfinite(naive)).mean() > 0.2 and _violations(c, naive, tol) > 0
    tame = _case(MID, "normal", dtype, 0)
    assert _violations(tame, _model(tame, dtype, max_sub=False), tol) == 0      # harmless on tame data: the trap is deliberate
    assert _violations(c, _model(c, dtype, score_dt=narrow), tol) > 0           # scores kept in the 16-bit dtype
    if dtype == "fp16":
        assert _violations(c, _model(c, dtype, pv_dt=np.float16), tol) > 0      # fp16 sum(p * V) overflows


# ----------------------------------------------------------------------------------------------- SOL and specs
def _live_bytes(shape, c, dtype_bytes):
    i = c.inputs
    npg = int((-(-i["seq_lens"].astype(np.int64) // shape["PS"])).sum())
    hkv, d = shape["Hkv"], shape["D"]
    return (2 * shape["L"] * hkv * d + 2 * shape["B"] * hkv * shape["G"] * d) * dtype_bytes + 4 * shape["B"] + 4 * npg


@pytest.mark.parametrize("task,device,dtype", TASKS)
@pytest.mark.parametrize("dist", DISTS)
def test_sol_bytes_is_a_tight_lower_bound(task, device, dtype, dist):
    spec = load_spec(SPECS / task)
    db = 2
    for shape in SHAPES:
        if not in_shape_class(spec, shape):
            continue
        c = _case(shape, dist, dtype)
        got = eval_expr(spec.sol["bytes"], {**shape, "dtype_bytes": db})
        exact = _live_bytes(shape, c, db)
        assert 0 < got <= exact
        assert exact - got <= 4 * (shape["B"] + 1)                       # only the block-table term is a floor
        assert eval_expr(spec.sol["flops"], shape) == 4 * shape["L"] * shape["Hkv"] * shape["G"] * shape["D"]


@pytest.mark.parametrize("task,device,dtype", TASKS)
def test_spec_shape_class_matches_operator_and_visible_shapes(task, device, dtype):
    spec = load_spec(SPECS / task)
    assert spec.operator == OP.name and tuple(spec.shape_params) == ("B", "L", "Hkv", "G", "D", "PS")
    assert spec.shape_class["B"] == {"min": 1, "max": M.B_MAX}
    assert spec.shape_class["L"] == {"min": 1, "max": M.L_MAX}
    assert spec.shape_class["Hkv"] == {"choices": [1, 2, 4, 8]} and spec.shape_class["G"] == {"choices": [1, 4, 8]}
    assert spec.shape_class["PS"] == {"choices": [16, 32]}
    assert set(spec.shape_class["D"]["choices"]) == ({64, 128} if task.endswith("gpu") else {128})
    assert all(in_shape_class(spec, s) and OP.shape_ok(s) for s in OP.visible_shapes)


@pytest.mark.parametrize("task,device,dtype", TASKS)
def test_timing_shapes_are_in_class_and_not_launch_bound(task, device, dtype):
    spec = load_spec(SPECS / task)
    dev = load_device(device)
    rng = np.random.default_rng(0)
    decode = np.concatenate([rng.integers(1, 30, 400), rng.integers(30, 128, 400), np.full(100, 128)])
    ctx = np.clip(np.exp(rng.normal(6.5, 1.0, 5000)), 20, 8500).astype(np.int64)
    trace = TraceStats(decode, decode, np.zeros_like(decode), ctx, ctx, {})
    shapes = timing_shapes(spec, OP, trace, seed=0, n=4)
    assert len(shapes) == 4
    for s in shapes:
        assert 1 <= s["B"] <= M.B_MAX and s["L"] <= M.L_MAX and OP.shape_ok(s)
        assert sol_seconds(spec.sol, s, dev.default_dtype, dev) >= 5.0e-6
