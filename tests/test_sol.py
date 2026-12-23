import pytest

from servekernel.devices import DeviceError, list_devices, load_device
from servekernel.safe_expr import ExprError, eval_expr, names_in
from servekernel.sol import InvalidMeasurement, milestone_bin, sol_score, sol_seconds, speedup

RMSNORM_SOL = {"bytes": "(4*T*H + H) * dtype_bytes"}


# ---- safe expression evaluator ---------------------------------------------------------------
def test_eval_arithmetic_and_functions():
    assert eval_expr("(4*T*H + H) * dtype_bytes", {"T": 2, "H": 8, "dtype_bytes": 2}) == (4 * 2 * 8 + 8) * 2
    assert eval_expr("max(a, b) / 2", {"a": 3, "b": 7}) == 3.5
    assert eval_expr("-x ** 2", {"x": 3}) == -9


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo hi')", "T.real", "[1,2][0]", "(lambda: 1)()", "open('x')",
    "T if T else 1", "x ** 1000", "1/0", "'abc'", "True + 1",
])
def test_eval_rejects_everything_else(expr):
    with pytest.raises(ExprError):
        eval_expr(expr, {"T": 4, "x": 2})


def test_eval_unknown_name_and_names_in():
    with pytest.raises(ExprError, match="unknown name"):
        eval_expr("T * Q", {"T": 1})
    assert names_in("max(T, 2) * H + dtype_bytes") == {"T", "H", "dtype_bytes"}


# ---- device profiles ------------------------------------------------------------------------
def test_ready_and_stub_devices():
    assert {"t4", "tpu_v5e", "l4", "h100", "tpu_v6e"} <= set(list_devices())
    t4 = load_device("t4")
    assert t4.peak_bw_gbps() == 320.0 and t4.default_dtype == "fp16" and "bf16" not in t4.supported_dtypes
    assert load_device("tpu_v5e").default_dtype == "bf16"
    for stub in ("l4", "h100", "tpu_v6e"):
        with pytest.raises(DeviceError, match="stub"):
            load_device(stub).peak_bw_gbps()
    with pytest.raises(DeviceError, match="unknown device"):
        load_device("a100")


def test_measured_mode_needs_calibration():
    # the TPU has never been measured (no TPU session was obtainable), so measured mode must refuse it
    with pytest.raises(DeviceError, match="measured"):
        load_device("tpu_v5e").peak_bw_gbps("measured")


def test_t4_measured_values_are_the_two_session_calibration_and_datasheet_stays_the_default():
    t4 = load_device("t4")
    assert t4.peak_bw_gbps("measured") == pytest.approx(240.38)         # out/t4-calib-1b + out/t4-calib-2, 2026-12-22
    assert t4.peak_bw_gbps() == 320.0 and t4.peak_bw_gbps("datasheet") == 320.0
    assert t4.peak_bw_gbps("measured") / t4.peak_bw_gbps() == pytest.approx(0.7512, abs=1e-3)


# ---- SOL bound and score -------------------------------------------------------------------
def test_sol_seconds_memory_bound_rmsnorm_on_t4():
    t4 = load_device("t4")
    shape = {"T": 4096, "H": 4096}
    nbytes = (4 * 4096 * 4096 + 4096) * 2
    assert sol_seconds(RMSNORM_SOL, shape, "fp16", t4) == pytest.approx(nbytes / 320e9)


def test_sol_seconds_takes_the_roofline_max():
    t4 = load_device("t4")
    gemm = {"bytes": "(M*K + K*N + M*N) * dtype_bytes", "flops": "2*M*N*K"}
    big = {"M": 8192, "N": 8192, "K": 8192}
    t = sol_seconds(gemm, big, "fp16", t4)
    assert t == pytest.approx(2 * 8192**3 / 65e12)                   # compute-bound
    skinny = {"M": 1, "N": 8192, "K": 8192}
    assert sol_seconds(gemm, skinny, "fp16", t4) == pytest.approx((8192 + 8192 * 8192 + 8192) * 2 / 320e9)  # memory-bound


def test_sol_score_anchor_points():
    t_sol, t_b = 1.0, 3.0
    assert sol_score(t_b, t_b, t_sol) == pytest.approx(0.5)          # matches baseline -> 0.5
    assert sol_score(t_b, t_sol * 1.0000001, t_sol) == pytest.approx(1.0, abs=1e-6)  # at the bound -> 1.0
    assert sol_score(t_b, 1.5, t_sol) == pytest.approx(2.0 / (0.5 + 2.0))
    assert sol_score(t_b, 30.0, t_sol) < 0.1                         # 10x slower -> near 0
    ks = [1.1, 1.5, 2.0, 3.0, 6.0]
    scores = [sol_score(t_b, k, t_sol) for k in ks]
    assert scores == sorted(scores, reverse=True)                    # monotone in candidate time


def test_sol_score_edge_cases():
    assert sol_score(3.0, 0.4, 1.0) == 1.0                           # faster than physics: clamped, anomaly gate flags it
    with pytest.raises(InvalidMeasurement):
        sol_score(1.0, 1.0, 1.0)                                     # baseline on the bound -> degenerate
    with pytest.raises(InvalidMeasurement):
        sol_score(2.0, -1.0, 1.0)


def test_speedup_and_milestones():
    assert speedup(3.0, 2.0) == pytest.approx(1.5)
    bins = [1.0, 1.05, 1.2, 1.5]
    assert milestone_bin(0.9, bins) is None
    assert milestone_bin(1.0, bins) == 1.0
    assert milestone_bin(1.27, bins) == 1.2
    assert milestone_bin(9.0, bins) == 1.5
