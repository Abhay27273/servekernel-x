"""Model dimensions that bound the shape classes (hidden size, heads, experts, ...).

Values are transcribed from the public Hugging Face `config.json` of each model. They are DATA, not measurements:
`verify_against_hf()` re-fetches the config and reports any differing field (needs network), and the `verified`
flag stays False until that has been run and recorded in docs/RUN_LOG.md.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass

# Fields compared against config.json. dims key -> config.json key.
_HF_KEYS = {"hidden_size": "hidden_size", "intermediate_size": "intermediate_size",
            "num_layers": "num_hidden_layers", "num_heads": "num_attention_heads",
            "num_kv_heads": "num_key_value_heads", "vocab_size": "vocab_size",
            "rms_norm_eps": "rms_norm_eps", "rope_theta": "rope_theta", "head_dim": "head_dim",
            "num_experts": "num_experts", "experts_per_token": "num_experts_per_tok",
            "moe_intermediate_size": "moe_intermediate_size"}


@dataclass(frozen=True)
class ModelDims:
    hf_id: str
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    num_experts: int = 0
    experts_per_token: int = 0
    moe_intermediate_size: int = 0
    verified: bool = False


MODELS = {
    "llama-3.1-8b": ModelDims("meta-llama/Llama-3.1-8B", 4096, 14336, 32, 32, 8, 128, 128256, 1e-5, 500000.0),
    # qwen2.5-7b and qwen3-30b-a3b: compared field by field with the live config.json on 2026-12-22 (docs/RUN_LOG.md): match.
    # llama-3.1-8b stays unverified: its repository is gated (needs HF_TOKEN).
    "qwen2.5-7b": ModelDims("Qwen/Qwen2.5-7B", 3584, 18944, 28, 28, 4, 128, 152064, 1e-6, 1000000.0, verified=True),
    "qwen3-30b-a3b": ModelDims("Qwen/Qwen3-30B-A3B", 2048, 6144, 48, 32, 4, 128, 151936, 1e-6, 1000000.0,
                               num_experts=128, experts_per_token=8, moe_intermediate_size=768, verified=True),
}


def get(name: str) -> ModelDims:
    try:
        return MODELS[name]
    except KeyError as e:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}") from e


def verify_against_hf(name: str, timeout: float = 20.0) -> dict:
    """Fetch config.json for `name` and return {field: (ours, theirs)} for every disagreement (empty = match)."""
    m = get(name)
    url = f"https://huggingface.co/{m.hf_id}/resolve/main/config.json"
    headers = {"User-Agent": "servekernel-verify-dims/0.1"}
    token = os.environ.get("HF_TOKEN")                     # only for gated repos (Llama); sent to huggingface.co only
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
            cfg = json.load(r)
    except urllib.error.HTTPError as e:
        hint = " (gated repository: set HF_TOKEN in the environment)" if e.code in (401, 403) and not token else ""
        raise RuntimeError(f"{m.hf_id}: HTTP {e.code} fetching config.json{hint}") from None
    diffs = {}
    for ours, theirs in _HF_KEYS.items():
        if theirs not in cfg:
            continue
        if getattr(m, ours) != cfg[theirs]:
            diffs[ours] = (getattr(m, ours), cfg[theirs])
    return diffs
