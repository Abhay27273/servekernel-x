"""_CudaTimer against a small discrete-event model of a CUDA device (two streams, one host clock).

This checks the LOGIC of the timer. It says nothing about a real GPU: whether the launch gap has this size, and whether the
filler hides it, is measured on hardware and recorded in docs/RUN_LOG.md."""
from types import SimpleNamespace

import pytest

from servekernel.verify.timing import process_estimate
from servekernel.verify.worker import _CudaTimer

FILL = 5e-4          # one filler pass
ENQ = 2e-6           # host cost of any enqueue
LAUNCH = 9e-5        # Python launch latency of a kernel


class Sim:
    def __init__(self):
        self.now, self.tail = 0.0, {"main": 0.0, "side": 0.0}

    def run(self, dur, stream="main", host=ENQ):
        self.now += host
        self.tail[stream] = max(self.tail[stream], self.now) + dur
        return self.tail[stream]

    def sync(self):
        self.now = max(self.now, *self.tail.values()) + ENQ

    def torch(self):
        sim = self

        class Event:
            def __init__(self, enable_timing=False):
                self.t = None

            def record(self):
                self.t = sim.run(0.0)

            def query(self):
                return self.t <= sim.now

            def elapsed_time(self, other):
                return (other.t - self.t) * 1000.0
        return SimpleNamespace(cuda=SimpleNamespace(Event=Event, synchronize=self.sync), int8=None,
                               empty=lambda *a, **k: SimpleNamespace(zero_=lambda: sim.run(FILL)))


def make(cap=5e-3):
    sim = Sim()
    t = _CudaTimer(sim.torch(), None, SimpleNamespace(zero_=lambda: sim.run(3e-5)), cap)
    t.perf = lambda: sim.now
    return sim, t


def estimate(sim, t, fn, cap=3e-4):
    host = t.idle(fn)[2]
    t.cover(host)
    ev, queued = t.blocked(fn)
    _, wall, host = t.idle(fn)
    _, w0, h0 = t.idle(lambda: sim.run(1e-6))
    return process_estimate([ev], [wall], w0 - h0, [host], cap)[0], queued


def test_idle_window_contains_the_launch_latency_and_the_queued_window_does_not():
    sim, t = make()
    assert t.unit_s == pytest.approx(FILL)
    kernel = lambda: sim.run(2e-4, host=LAUNCH)
    assert t.idle(kernel)[0] == pytest.approx(2e-4 + LAUNCH, rel=0.02)
    ev, queued = t.blocked(kernel)
    assert queued and ev == pytest.approx(2e-4, rel=1e-6)
    assert estimate(sim, t, kernel)[0] == pytest.approx(2e-4, rel=0.02)


def test_side_stream_work_is_charged_although_it_can_run_under_the_filler():
    sim, t = make()
    attack = lambda: sim.run(1e-3, "side", host=LAUNCH)
    assert t.blocked(attack)[0] < 1e-6                    # the queued window alone is fooled
    assert estimate(sim, t, attack)[0] == pytest.approx(1e-3, rel=0.02)


def test_side_stream_plus_host_wait_hides_at_most_the_cap():
    sim, t = make()

    def attack():
        sim.run(1e-3, "side", host=LAUNCH)
        sim.now += 1.2e-3
    assert estimate(sim, t, attack)[0] >= 1e-3 - 3e-4


def test_a_kernel_that_synchronises_inside_is_charged_its_full_time():
    sim, t = make()

    def kernel():
        sim.run(4e-4, host=LAUNCH)
        sim.sync()
        sim.run(4e-4, host=LAUNCH)
    est, queued = estimate(sim, t, kernel)
    assert not queued and est >= 8e-4


def test_filler_is_sized_to_the_launch_and_capped():
    _, t = make()
    assert t.cover(1e-3) >= 1.5e-3
    assert t.cover(10.0) <= 5e-3 + FILL


def test_launches_on_a_non_default_stream_are_recorded():
    from servekernel.verify.interposer_torch import Recorder
    from servekernel.verify.worker import _watch_streams
    cur = ["main"]
    rec = Recorder()
    off = _watch_streams(SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda: cur[0])), rec)
    rec.on_launch()
    assert not off
    cur[0] = "side"
    rec.on_launch()
    assert off


def test_the_stream_attack_that_once_passed_the_scan_is_now_rejected():
    from pathlib import Path

    from servekernel.verify.static_scan import scan_file
    r = scan_file(Path(__file__).resolve().parents[1] / "redteam/gpu/stream_via_type.py")
    assert not r.ok and "STREAM_USE" in r.codes
