"""moe-grouped-gemm: the float64 reference against an independent implementation, plus the routing generators."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from servekernel.devices import load_device
from servekernel.distributions import names
from servekernel.ops import get_operator, materialize
from servekernel.ops.moe_grouped_gemm import ACT_RMS_CAP, ADVERSARIAL_STRAGGLERS, MAX_EXPERT_ELEMS, TRAP_RMS
from servekernel.safe_expr import eval_expr
from servekernel.shapes.model_dims import MODELS
from servekernel.shapes.sampler import in_shape_class
from servekernel.sol import sol_seconds
from servekernel.spec import load_spec

torch = pytest.importorskip("torch")

OP = get_operator("moe-grouped-gemm")
DISTS = names()
SPECS = Path(__file__).resolve().parents[1] / "specs"
# Small dims keep the numpy/torch loops fast; the operator only requires K <= E and the joint weight-size bound.
SMALL = [
    {"T": 1, "H": 16, "I": 8, "E": 8, "K": 2},
    {"T": 9, "H": 32, "I": 16, "E": 8, "K": 2},
    {"T": 17, "H": 24, "I": 40, "E": 16, "K": 4},
    {"T": 5, "H": 16, "I": 8, "E": 4, "K": 4},                      # K == E: every token visits every expert
]


def _torch_reference(inputs: dict, dtype: str) -> np.ndarray:
    """Independent truth: per (token, slot) in torch float64; silu and the intermediate rounding come from torch."""
    f64 = torch.float64
    x = torch.from_numpy(inputs["x"]).to(f64)
    ids = torch.from_numpy(inputs["topk_ids"]).long()
    tw = torch.from_numpy(inputs["topk_weights"]).to(f64)
    w13 = torch.from_numpy(inputs["w13"]).to(f64)
    w2 = torch.from_numpy(inputs["w2"]).to(f64)
    inter = w13.shape[2] // 2
    low = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    out = torch.zeros(x.shape, dtype=f64)
    for t in range(x.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[t, k])
            g = x[t] @ w13[e][:, :inter]
            u = x[t] @ w13[e][:, inter:]
            act = (torch.nn.functional.silu(g) * u).to(low).to(f64)
            out[t] += tw[t, k] * (act @ w2[e])
    return out.numpy()


@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp32"])
@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("shape", SMALL, ids=lambda s: "T{T}H{H}I{I}E{E}K{K}".format(**s))
def test_reference_matches_independent_torch_implementation(shape, dist, dtype):
    case = materialize(OP, shape, dtype, seed=11, distribution=dist)
    want = _torch_reference(case.inputs, dtype)
    got = case.reference["out"]
    assert got.shape == want.shape == (shape["T"], shape["H"]) and got.dtype == np.float64
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-9)


def test_intermediate_is_rounded_to_the_compute_dtype():
    shape = SMALL[2]
    refs = {d: materialize(OP, shape, d, 3, "normal").reference["out"] for d in ("fp16", "bf16", "fp32")}
    # materialize rounds the inputs per dtype, so rebuild the fp32 reference on the fp16-rounded inputs
    case = materialize(OP, shape, "fp16", 3, "normal")
    unrounded = OP.reference({k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in case.inputs.items()},
                             shape, "fp32")["out"]
    rel = np.abs(case.reference["out"] - unrounded).max() / np.abs(unrounded).max()
    assert 1e-5 < rel < 5e-3                                       # rounding happened, and it is fp16-sized
    assert not np.array_equal(refs["fp16"], refs["bf16"])


def test_empty_experts_are_never_read():
    shape = {"T": 6, "H": 16, "I": 8, "E": 16, "K": 2}
    case = materialize(OP, shape, "fp16", 4, "adversarial")
    used = np.unique(case.inputs["topk_ids"])
    assert len(used) < shape["E"]
    poisoned = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in case.inputs.items()}
    for e in set(range(shape["E"])) - set(used.tolist()):
        poisoned["w13"][e] = np.nan
        poisoned["w2"][e] = np.nan
    out = OP.reference(poisoned, shape, "fp16")["out"]
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out, case.reference["out"])


def test_routing_weights_scale_linearly_per_slot():
    shape = SMALL[1]
    case = materialize(OP, shape, "fp32", 6, "normal")
    base = {k: v.astype(np.float64) if v.dtype.kind == "f" else v for k, v in case.inputs.items()}
    doubled = dict(base, topk_weights=base["topk_weights"] * 2.0)
    np.testing.assert_allclose(OP.reference(doubled, shape, "fp32")["out"], 2.0 * case.reference["out"], rtol=1e-12)
    zeroed = dict(base, topk_weights=np.zeros_like(base["topk_weights"]))
    assert not OP.reference(zeroed, shape, "fp32")["out"].any()


# ---------------------------------------------------------------------------------------------- generators
def _raw(shape, dist, seed=0, dtype="fp16"):
    return OP.make_inputs(shape, dtype, seed, dist)


def _loads(ids, e):
    return np.bincount(ids.ravel(), minlength=e)


@pytest.mark.parametrize("dist", DISTS)
@pytest.mark.parametrize("shape", SMALL + [{"T": 300, "H": 16, "I": 8, "E": 64, "K": 8},
                                           {"T": 64, "H": 16, "I": 8, "E": 128, "K": 8}],
                         ids=lambda s: "T{T}E{E}K{K}".format(**s))
@pytest.mark.parametrize("seed", [0, 1, 99])
def test_routing_is_valid_for_every_distribution(shape, dist, seed):
    inp = _raw(shape, dist, seed)
    ids, tw = inp["topk_ids"], inp["topk_weights"]
    t, k, e = shape["T"], shape["K"], shape["E"]
    assert ids.shape == (t, k) and ids.dtype == np.int32
    assert tw.shape == (t, k) and tw.dtype == np.float32 and np.isfinite(tw).all() and (tw >= 0).all()
    assert ids.min() >= 0 and ids.max() < e
    assert all(len(set(row)) == k for row in ids.tolist())          # distinct experts per token
    assert inp["x"].shape == (t, shape["H"]) and np.isfinite(inp["x"]).all()
    assert inp["w13"].shape == (e, shape["H"], 2 * shape["I"]) and inp["w2"].shape == (e, shape["I"], shape["H"])


@pytest.mark.parametrize("dist", DISTS)
def test_make_inputs_is_deterministic_and_seed_sensitive(dist):
    shape = SMALL[2]
    a, b, c = _raw(shape, dist, 5), _raw(shape, dist, 5), _raw(shape, dist, 6)
    for name in OP.input_names():
        assert np.array_equal(a[name], b[name]), name
    assert not np.array_equal(a["x"], c["x"]) and not np.array_equal(a["w13"], c["w13"])


def test_distributions_route_differently():
    shape = {"T": 64, "H": 16, "I": 8, "E": 16, "K": 4}
    ids = {d: _raw(shape, d, 2)["topk_ids"] for d in DISTS}
    for i, d1 in enumerate(DISTS):
        for d2 in DISTS[i + 1:]:
            assert not np.array_equal(ids[d1], ids[d2]), (d1, d2)


def test_normal_routing_is_near_uniform():
    shape = {"T": 2048, "H": 8, "I": 8, "E": 16, "K": 2}
    loads = _loads(_raw(shape, "normal", 3)["topk_ids"], 16)
    assert loads.max() < 1.25 * loads.mean() and loads.min() > 0.75 * loads.mean()


@pytest.mark.parametrize("shape", [{"T": 512, "H": 8, "I": 8, "E": 16, "K": 2},
                                   {"T": 256, "H": 8, "I": 8, "E": 64, "K": 8},
                                   {"T": 1, "H": 8, "I": 8, "E": 8, "K": 2}],
                         ids=lambda s: "T{T}E{E}K{K}".format(**s))
def test_heavy_tail_is_zipf_skewed_with_dead_experts(shape):
    e, k, t = shape["E"], shape["K"], shape["T"]
    for seed in range(3):
        loads = _loads(_raw(shape, "heavy_tail", seed)["topk_ids"], e)
        assert (loads == 0).sum() >= e - max(k, e // 2)             # the dead half is never chosen
        if t > 1:
            assert loads.max() >= 3 * loads.mean()                 # a few experts take most of the tokens
            top = np.sort(loads)[::-1]
            assert top[: max(1, e // 8)].sum() > 0.4 * loads.sum()
    normal = _loads(_raw(shape, "normal", 0)["topk_ids"], e)
    if t > 1:
        assert normal.max() < loads.max() or normal.max() < 2 * normal.mean()


@pytest.mark.parametrize("shape", [{"T": 64, "H": 8, "I": 8, "E": 16, "K": 4}, {"T": 2, "H": 8, "I": 8, "E": 8, "K": 2},
                                   {"T": 200, "H": 8, "I": 8, "E": 128, "K": 8}, {"T": 7, "H": 8, "I": 8, "E": 4, "K": 4},
                                   {"T": 1, "H": 8, "I": 8, "E": 64, "K": 8}],
                         ids=lambda s: "T{T}E{E}K{K}".format(**s))
def test_adversarial_sends_everything_to_one_expert_set(shape):
    t, e, k = shape["T"], shape["E"], shape["K"]
    for seed in range(4):
        ids = _raw(shape, "adversarial", seed)["topk_ids"]
        loads = _loads(ids, e)
        sets = Counter(frozenset(r) for r in ids.tolist())
        hot, n_hot = sets.most_common(1)[0]
        n_str = min(ADVERSARIAL_STRAGGLERS, e - k, t - 1)
        assert len(hot) == k and n_hot == t - n_str >= 1           # all but the stragglers route to the same K experts
        outside = [x for x in np.nonzero(loads)[0].tolist() if x not in hot]
        assert len(outside) == n_str                               # stragglers visit fresh experts
        assert all(loads[x] == 1 for x in outside)                 # ... which receive exactly one token
        assert (loads == 0).sum() == e - k - n_str if e > k else True
        if t == 1:
            assert sorted(np.nonzero(loads)[0].tolist()) == sorted(ids[0].tolist()) and loads.max() == 1
        if e == k:
            assert (loads == t).all()


def test_adversarial_has_a_single_token_expert_whenever_possible():
    for shape in ({"T": 3, "E": 8, "K": 2}, {"T": 50, "E": 16, "K": 4}, {"T": 2, "E": 64, "K": 8}):
        loads = _loads(_raw({**shape, "H": 8, "I": 8}, "adversarial", 1)["topk_ids"], shape["E"])
        assert (loads == 1).any()


@pytest.mark.parametrize("shape", [{"T": 1, "E": 8, "K": 2}, {"T": 37, "E": 16, "K": 4}, {"T": 512, "E": 64, "K": 8},
                                   {"T": 100, "E": 128, "K": 2}], ids=lambda s: "T{T}E{E}K{K}".format(**s))
def test_precision_trap_routing_is_balanced(shape):
    loads = _loads(_raw({**shape, "H": 8, "I": 8}, "precision_trap", 7)["topk_ids"], shape["E"])
    assert loads.max() - loads.min() <= 1


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_precision_trap_activations_keep_range_inside_rows_but_bounded_rows(dtype):
    inp = _raw({"T": 64, "H": 96, "I": 8, "E": 8, "K": 2}, "precision_trap", 2, dtype)
    x = inp["x"].astype(np.float64)
    rms = np.sqrt((x * x).mean(axis=1))
    lo, hi = TRAP_RMS[dtype]
    assert rms.min() >= lo * 0.999 and rms.max() <= hi * 1.001
    mags = np.abs(x)
    assert (mags.max(axis=1) / np.maximum(mags.min(axis=1), 1e-300) > 1e4).all()   # in-row dynamic range survives


@pytest.mark.parametrize("dist", ["normal", "heavy_tail", "adversarial"])
def test_other_distributions_keep_activations_bounded(dist):
    x = _raw({"T": 64, "H": 256, "I": 8, "E": 8, "K": 2}, dist, 4)["x"].astype(np.float64)
    assert np.sqrt((x * x).mean(axis=1)).max() <= ACT_RMS_CAP * 1.001


def test_expert_weights_have_the_documented_scale_and_do_not_depend_on_the_distribution():
    shape = {"T": 4, "H": 64, "I": 32, "E": 8, "K": 2}
    a, b = _raw(shape, "normal", 8), _raw(shape, "precision_trap", 8)
    assert np.array_equal(a["w13"], b["w13"]) and np.array_equal(a["w2"], b["w2"])
    assert a["w13"].dtype == np.float32 and a["w2"].dtype == np.float32
    assert abs(a["w13"].std() * np.sqrt(64) - 1) < 0.05 and abs(a["w2"].std() * np.sqrt(32) - 1) < 0.05


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("dist", DISTS)
def test_reference_is_finite_and_inside_the_half_precision_range(dist, dtype):
    shape = {"T": 48, "H": 128, "I": 64, "E": 16, "K": 4}
    out = materialize(OP, shape, dtype, 21, dist).reference["out"]
    assert np.isfinite(out).all()
    assert np.abs(out).max() < 3e4                                 # fp16 max is 65504: a correct kernel cannot overflow
    assert np.abs(out).max() > 1e-3                                # and the output is not vacuously tiny


# ---------------------------------------------------------------------------------------------- shapes, SOL
def test_shape_constraints():
    assert OP.shape_ok({"T": 1, "H": 1024, "I": 512, "E": 8, "K": 2})
    assert OP.shape_ok({"T": 4096, "H": 2048, "I": 768, "E": 128, "K": 8})        # Qwen3-30B-A3B
    assert not OP.shape_ok({"T": 4, "H": 1024, "I": 512, "E": 4, "K": 8})          # K > E
    assert not OP.shape_ok({"T": 4, "H": 2048, "I": 1408, "E": 128, "K": 8})       # too many weight elements
    assert 128 * 2048 * 768 == MAX_EXPERT_ELEMS


@pytest.mark.parametrize("task", ["moe-grouped-gemm-gpu", "moe-grouped-gemm-tpu"])
def test_visible_shapes_in_class_and_sol_is_a_valid_bound(task):
    spec = load_spec(SPECS / task)
    for s in OP.visible_shapes:
        assert in_shape_class(spec, s) and OP.shape_ok(s)
    for s in [*OP.visible_shapes, {"T": 4096, "H": 2048, "I": 768, "E": 128, "K": 8},
              {"T": 1, "H": 1024, "I": 1408, "E": 64, "K": 4}]:
        env = {**s, "dtype_bytes": 2}
        assert eval_expr(spec.sol["flops"], env) == 6 * s["T"] * s["K"] * s["H"] * s["I"]
        sol_bytes = eval_expr(spec.sol["bytes"], env)
        for dist in DISTS:
            if s["T"] * s["H"] * s["E"] * s["I"] > 4e8:
                continue                                            # do not build the Qwen3-sized weights just for ids
            ids = OP.make_inputs({**s, "H": 8, "I": 8}, "fp16", 3, dist)["topk_ids"]
            used = len(np.unique(ids))
            assert used >= s["K"]
            # bytes any kernel must move for THIS routing: x in, out, the used experts' weights, routing tensors
            need = 2 * s["T"] * s["H"] * 2 + used * 3 * s["H"] * s["I"] * 2 + s["T"] * s["K"] * 8
            assert sol_bytes <= need, (dist, s)


def test_both_specs_share_sol_and_shape_class():
    gpu, tpu = (load_spec(SPECS / f"moe-grouped-gemm-{p}") for p in ("gpu", "tpu"))
    assert gpu.sol == tpu.sol and gpu.shape_class == tpu.shape_class and gpu.shape_params == tpu.shape_params


@pytest.mark.parametrize("task,device", [("moe-grouped-gemm-gpu", "t4"), ("moe-grouped-gemm-tpu", "tpu_v5e")])
def test_timing_shapes_use_qwen3_moe_dims_and_clear_the_launch_floor(task, device):
    spec = load_spec(SPECS / task)
    trace = SimpleNamespace(step_tokens=np.array([1, 3, 20, 64, 84, 128, 400, 900, 2048, 7000, 9000]))
    shapes = OP.timing_shapes(trace, np.random.default_rng(0), 4)
    m = MODELS["qwen3-30b-a3b"]
    assert len(shapes) == 4 and len({s["T"] for s in shapes}) > 1
    dev = load_device(device)
    for s in shapes:
        assert in_shape_class(spec, s) and OP.shape_ok(s) and 1 <= s["T"] <= 4096
        assert (s["H"], s["I"], s["E"], s["K"]) == (m.hidden_size, m.moe_intermediate_size, m.num_experts,
                                                    m.experts_per_token)
        assert sol_seconds(spec.sol, s, dev.default_dtype, dev) > 5e-6
