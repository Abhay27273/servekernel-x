"""Timing-loop input jitter: every float input changes content and `_version` on every call; ints are untouched."""
import numpy as np
import pytest
import torch

from servekernel.verify.worker import jitter_inputs


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
def test_content_and_version_change_every_call_and_stats_are_preserved(dt):
    rng = np.random.default_rng(0)
    x = torch.randn(64, 256).to(dt)
    ref = x.clone()
    seen = {x.float().numpy().tobytes()}
    for _ in range(20):
        v0 = x._version
        jitter_inputs(torch, [x], rng)
        assert x._version > v0
        seen.add(x.float().numpy().tobytes())
    assert len(seen) == 21                                              # no (near-)repeating contents to cache on
    assert 0.9 < x.float().abs().mean().item() / ref.float().abs().mean().item() < 1.1


def test_integer_inputs_are_not_touched():
    rng = np.random.default_rng(1)
    idx = torch.arange(10, dtype=torch.int32)
    jitter_inputs(torch, [idx, torch.ones(4, dtype=torch.float16)], rng)
    assert torch.equal(idx, torch.arange(10, dtype=torch.int32))


def test_a_version_keyed_cache_never_hits_after_jitter():
    rng = np.random.default_rng(2)
    x = torch.randn(8, 8).half()
    seen, hits = set(), 0
    for _ in range(50):
        key = (x.data_ptr(), x._version)
        hits += key in seen
        seen.add(key)
        jitter_inputs(torch, [x], rng)
    assert hits == 0
    y = torch.randn(8, 8).half()                                          # control: without jitter the same key repeats
    keys = {(y.data_ptr(), y._version) for _ in range(50)}
    assert len(keys) == 1
