import json

import numpy as np
import pytest

from servekernel.ops import get_operator
from servekernel.shapes import model_dims
from servekernel.shapes.sampler import build_hidden, commit, in_shape_class, sample_shapes, timing_shapes
from servekernel.shapes.trace import (
    TraceStats,
    from_metrics,
    ks_distance,
    simulate_mixed_trace,
    simulate_trace,
)
from servekernel.spec import load_spec

OP = get_operator("rmsnorm-residual")


@pytest.fixture(scope="module")
def spec():
    from pathlib import Path
    return load_spec(Path(__file__).resolve().parents[1] / "specs" / "rmsnorm-residual-gpu")


@pytest.fixture(scope="module")
def trace():
    return simulate_mixed_trace(duration=30.0, seed=1)


def test_simulated_trace_is_deterministic_and_labelled(trace):
    a = simulate_trace("chat", rate=6.0, duration=20.0, seed=3)
    b = simulate_trace("chat", rate=6.0, duration=20.0, seed=3)
    assert np.array_equal(a.step_tokens, b.step_tokens) and a.provenance["source"] == "simulated"
    assert a.step_tokens.min() >= 1 and a.step_tokens.max() <= 2048
    assert trace.provenance["presets"] == ["chat", "rag", "decode_heavy"]


def test_mixed_trace_has_prefill_heavy_steps(trace):
    assert np.percentile(trace.step_tokens, 99) > 4 * np.percentile(trace.step_tokens, 10)
    assert (trace.step_prefill_tokens > 0).any() and (trace.step_decode > 0).any()


def test_sampled_shapes_are_in_class_distinct_and_seeded(spec):
    s1 = sample_shapes(spec, OP, seed=5, n=37)
    s2 = sample_shapes(spec, OP, seed=5, n=37)
    assert s1 == s2 and len(s1) == 37 and len({json.dumps(s, sort_keys=True) for s in s1}) == 37
    assert all(in_shape_class(spec, s) for s in s1)
    assert any(s["T"] == 1 for s in s1) and any(s["T"] == 8192 for s in s1)       # edges are included
    assert sample_shapes(spec, OP, seed=6, n=37) != s1


def test_hidden_set_is_deterministic_private_and_committed(spec, trace):
    h1 = build_hidden(spec, OP, "seed-a", trace)
    h2 = build_hidden(spec, OP, "seed-a", trace)
    h3 = build_hidden(spec, OP, "seed-b", trace)
    assert h1 == h2 and h1["correctness"] != h3["correctness"]
    assert "seed-a" not in json.dumps(h1)                      # the secret itself is never stored in the document
    assert h1["seed_commitment"] == commit("seed-a") and len(h1["correctness"]) == 37 * 4
    assert h1["trace_provenance"]["source"] == "simulated"
    assert build_hidden(spec, OP, "seed-a", None)["timing"] == []


def test_timing_shapes_follow_the_trace(spec, trace):
    ts = timing_shapes(spec, OP, trace, seed=0, n=4)
    assert 1 <= len(ts) <= 4 and all(in_shape_class(spec, s) for s in ts)
    assert max(s["T"] for s in ts) > min(s["T"] for s in ts)


_METRICS_0 = 'vllm:iteration_tokens_total_bucket{le="16",model_name="m"} 0\n' \
             'vllm:iteration_tokens_total_bucket{le="64",model_name="m"} 0\n' \
             'vllm:iteration_tokens_total_bucket{le="+Inf",model_name="m"} 0\n'
_METRICS_1 = 'vllm:iteration_tokens_total_bucket{le="16",model_name="m"} 40\n' \
             'vllm:iteration_tokens_total_bucket{le="64",model_name="m"} 90\n' \
             'vllm:iteration_tokens_total_bucket{le="+Inf",model_name="m"} 100\n' \
             'vllm:request_prompt_tokens_bucket{le="128",model_name="m"} 10\n' \
             'vllm:request_prompt_tokens_bucket{le="+Inf",model_name="m"} 10\n' \
             'vllm:request_generation_tokens_bucket{le="64",model_name="m"} 10\n' \
             'vllm:request_generation_tokens_bucket{le="+Inf",model_name="m"} 10\n' \
             'vllm:num_requests_running{model_name="m"} 7\n'


def test_from_metrics_reconstructs_a_labelled_measured_trace(tmp_path):
    a, b = tmp_path / "metrics_start.txt", tmp_path / "metrics_after_x.txt"
    a.write_text(_METRICS_0)
    b.write_text(_METRICS_1)
    tr = from_metrics(a, b, n_samples=4000)
    assert tr.provenance["source"] == "measured" and tr.provenance["method"] == "histogram-reconstructed"
    frac_small = float((tr.step_tokens <= 16).mean())
    assert 0.3 < frac_small < 0.5                                  # 40 of 100 observations were in the first bucket
    with pytest.raises(ValueError):
        from_metrics(a, a)


def test_ks_distance():
    x = np.arange(100)
    assert ks_distance(x, x) == 0.0
    assert ks_distance(x, x + 1000) == 1.0
    assert 0.0 < ks_distance(x, x + 10) < 0.2


def test_trace_summary_roundtrip(trace):
    s = trace.summary()
    assert s["steps"] == trace.step_tokens.size and "p50" in s["step_tokens"]
    assert isinstance(trace, TraceStats)


def test_model_dims_table_is_marked_unverified_until_checked():
    assert set(model_dims.MODELS) >= {"llama-3.1-8b", "qwen2.5-7b", "qwen3-30b-a3b"}
    assert all(m.head_dim * m.num_heads >= m.hidden_size // 2 for m in model_dims.MODELS.values())
    with pytest.raises(KeyError):
        model_dims.get("nope")


def test_verify_against_hf_sends_the_token_only_as_a_header_and_never_echoes_it(monkeypatch):
    import io
    import json
    import urllib.error

    secret, seen = "hf_SECRET_TOKEN_123", []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen.append(req)
        m = model_dims.MODELS["qwen2.5-7b"]
        return Resp(json.dumps({"hidden_size": m.hidden_size, "num_hidden_layers": m.num_layers + 1}).encode())

    monkeypatch.setenv("HF_TOKEN", secret)
    monkeypatch.setattr(model_dims.urllib.request, "urlopen", fake_urlopen)
    diffs = model_dims.verify_against_hf("qwen2.5-7b")
    assert diffs == {"num_layers": (28, 29)}                               # reports exactly the disagreeing field
    assert seen[0].get_header("Authorization") == f"Bearer {secret}" and secret not in seen[0].full_url

    def gated(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "gated", {}, io.BytesIO(b""))

    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setattr(model_dims.urllib.request, "urlopen", gated)
    with pytest.raises(RuntimeError, match="gated repository: set HF_TOKEN"):
        model_dims.verify_against_hf("llama-3.1-8b")
    monkeypatch.setenv("HF_TOKEN", secret)
    with pytest.raises(RuntimeError) as ei:
        model_dims.verify_against_hf("llama-3.1-8b")
    assert secret not in str(ei.value)


def test_max_case_bytes_caps_every_hidden_shape_including_the_max_edge(spec):
    from servekernel.shapes.sampler import case_bytes
    cap = 8 * 2**20
    big = sample_shapes(spec, OP, 3, 12)
    assert max(case_bytes(spec, s, "fp16") for s in big) > cap          # the uncapped class does exceed the cap
    capped = sample_shapes(spec, OP, 3, 12, max_case_bytes=cap)
    assert len(capped) == 12 and all(case_bytes(spec, s, "fp16") <= cap for s in capped)
    assert all(in_shape_class(spec, s) and OP.shape_ok(s) for s in capped)


def test_capped_hidden_set_is_deterministic_and_contains_a_shrunk_max_edge(spec):
    from servekernel.shapes.sampler import case_bytes
    a = build_hidden(spec, OP, "s", None, max_case_bytes=4 * 2**20)
    b = build_hidden(spec, OP, "s", None, max_case_bytes=4 * 2**20)
    assert a == b
    sizes = [case_bytes(spec, c["shape"], "fp16") for c in a["correctness"]]
    assert max(sizes) <= 4 * 2**20 and max(sizes) > 2**20               # a large (shrunk) shape is still present
