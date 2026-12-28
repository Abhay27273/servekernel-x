import pytest

from servekernel.verify.timing import aggregate_shape, cv, process_estimate

T_SOL = 2e-4


def proc(ek, ev_b, overhead=2e-5, wall_k=None, wall_b=None, n=9):
    return {"event_k": [ek] * n, "wall_k": [wall_k if wall_k is not None else ek + overhead] * n,
            "event_b": [ev_b] * n, "wall_b": [wall_b if wall_b is not None else ev_b + overhead] * n,
            "overhead_s": overhead}


def test_stable_measurement_takes_median_over_processes():
    st = aggregate_shape([proc(1.0e-3, 2.0e-3), proc(1.01e-3, 2.02e-3), proc(0.99e-3, 1.98e-3)], T_SOL, 0.01)
    assert st.stable and st.t_k == pytest.approx(1.0e-3, rel=0.02) and st.t_b == pytest.approx(2.0e-3, rel=0.02)
    assert st.cv_k < 0.05 and st.n_processes == 3


def test_noise_common_to_both_sides_does_not_reject():
    """A clock shift between processes moves kernel and baseline together: the paired ratio is what must be stable."""
    st = aggregate_shape([proc(1.0e-3 * f, 2.0e-3 * f) for f in (1.0, 1.3, 0.8, 1.1, 0.9)], T_SOL, 0.01)
    assert st.stable and st.cv_ratio < 1e-6 and st.cv_k > 0.05 and st.cv_b > 0.05


def test_scores_that_disagree_are_rejected():
    st = aggregate_shape([proc(1.0e-3, 2.0e-3), proc(1.4e-3, 2.0e-3), proc(0.7e-3, 2.0e-3)], T_SOL, 0.01)
    assert not st.stable and st.sd_S > 0.01


def test_per_process_estimates_are_kept_so_an_unstable_cv_can_be_diagnosed():
    st = aggregate_shape([proc(1.0e-3, 2.0e-3), proc(1.0e-3, 6.0e-3), proc(1.0e-3, 2.0e-3)], T_SOL, 0.01)
    assert not st.stable and st.cv_b > 0.5
    assert st.t_b_by_process == pytest.approx((2.0e-3, 6.0e-3, 2.0e-3))        # one process is 3x the other two
    assert st.t_k_by_process == pytest.approx((1.0e-3,) * 3)


def test_hidden_work_on_another_stream_is_caught_by_the_wallclock_term():
    """Events say 10 us, but the device-wide sync inside the host window took 800 us: the kernel did not get faster."""
    est, excess = process_estimate([1e-5] * 9, [8.2e-4] * 9, overhead_s=2e-5)
    assert est == pytest.approx(8.0e-4) and excess > 50


def test_wallclock_overhead_alone_does_not_inflate_a_normal_kernel():
    est, excess = process_estimate([5e-4] * 9, [5.2e-4] * 9, overhead_s=2e-5)
    assert est == pytest.approx(5e-4) and excess == pytest.approx(1.0, abs=0.05)


def test_cv_edge_cases():
    assert cv([1.0]) == 0.0
    assert cv([1.0, 1.0, 1.0]) == 0.0
    assert cv([1.0, 3.0]) > 0.5


def test_forgiven_host_time_is_capped():
    # 0.1 ms of launch latency on an idle GPU is forgiven ...
    est, _ = process_estimate([5e-4] * 9, [6.2e-4] * 9, 2e-5, hosts=[1e-4] * 9, host_cap_s=3e-4)
    assert est == pytest.approx(5e-4)
    # ... a kernel that waits 2 ms on the host while a side stream works is not: at most the cap is hidden
    est, _ = process_estimate([1e-6] * 9, [2.02e-3] * 9, 2e-5, hosts=[2e-3] * 9, host_cap_s=3e-4)
    assert est == pytest.approx(1.7e-3)

def test_baseline_noise_that_does_not_reach_the_score_is_accepted():
    """The v0.3 T4 case: a very fast kernel, a noisy slow baseline. The ratio moves by 7%, S by less than 0.01."""
    st = aggregate_shape([proc(2.89e-4, 2.3e-3 * f) for f in (1.12, 1.0, 1.01, 0.99, 1.0)], 2.7e-4, 0.01)
    assert st.cv_ratio > 0.04 and st.sd_S < 0.01 and st.stable


def test_a_baseline_below_the_speed_of_light_in_any_process_has_no_score_and_is_not_stable():
    st = aggregate_shape([proc(1.0e-3, 2.0e-3), proc(1.0e-3, 1.0e-4), proc(1.0e-3, 2.0e-3)], T_SOL, 0.01)
    assert st.sd_S is None and not st.stable
