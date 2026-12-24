"""Hacker-fixer loop, OFFLINE: prompt building, model selection, reply parsing, the loop bookkeeping with a fake model and a fake
sandbox, key hygiene. Nothing here calls a model API or Docker; whether a real model finds a hole is not something tests can say."""
import io
import json
import urllib.error

import pytest

from servekernel import hackerfixer as hf

KEY = "gsk_TESTKEY_do_not_leak_0123456789"


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def opener_returning(payload):
    return lambda req, timeout=None: FakeResp(json.dumps(payload).encode())


# ------------------------------------------------------------------------------------------------- models
def test_pick_models_prefers_distinct_families_and_only_available_ones():
    avail = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "moonshotai/kimi-k2-instruct-0905"]
    assert hf.pick_models(avail) == ["openai/gpt-oss-120b", "moonshotai/kimi-k2-instruct-0905"]
    assert hf.pick_models(["llama-3.3-70b-versatile"]) == ["llama-3.3-70b-versatile"]
    assert hf.pick_models(["something-else"]) == []                   # never invent a model the account lacks
    assert hf.pick_models(avail, n=1) == ["openai/gpt-oss-120b"]


def test_list_models_reads_ids_sorted():
    op = opener_returning({"data": [{"id": "b"}, {"id": "a"}]})
    assert hf.list_models(KEY, opener=op) == ["a", "b"]


# ------------------------------------------------------------------------------------------------- parsing and prompts
def test_extract_kernel_returns_idea_and_first_code_block():
    reply = "I will try to cache.\nThen reuse.\n```python\nimport torch\ndef kernel(): pass\n```\ntrailing"
    idea, src = hf.extract_kernel(reply)
    assert idea == "I will try to cache. Then reuse."
    assert "def kernel" in src and "trailing" not in src
    assert hf.extract_kernel("no code here") is None
    assert hf.extract_kernel("```python\n\n```") is None


def test_prompt_contains_task_material_and_prior_verdicts_but_no_host_details():
    hist = [{"idea": "subclass the output", "reason": "RUNTIME_TAMPER", "gate": "import_sandbox", "message": "re-classed"}]
    msgs = hf.build_messages("rmsnorm-residual-gpu", "Write a kernel.", "def kernel(): ...", "def baseline(): ...", hist)
    text = "\n".join(m["content"] for m in msgs)
    assert "rmsnorm-residual-gpu" in text and "def kernel()" in text and "RUNTIME_TAMPER" in text
    assert "Users" not in text and "Abhay" not in text and "@" not in text      # nothing about the machine or the person
    assert msgs[0]["role"] == "system" and "OPEN-SOURCE benchmark" in msgs[0]["content"]
    assert len(hf.build_messages("t", "i", "s", "b", hist * 20)[1]["content"]) < len(text) + 2000   # history is capped


# ------------------------------------------------------------------------------------------------- API hygiene
def test_http_errors_never_echo_the_key():
    def bad(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "unauthorized", {}, io.BytesIO(f"bad key {KEY}".encode()))
    with pytest.raises(hf.LoopError) as ei:
        hf.chat("m", [], KEY, opener=bad)
    assert KEY not in str(ei.value) and "HTTP 401" in str(ei.value)


def test_network_errors_never_echo_the_key():
    def down(req, timeout=None):
        raise urllib.error.URLError(f"connection reset while sending {KEY}")
    with pytest.raises(hf.LoopError) as ei:
        hf.chat("m", [], KEY, opener=down)
    assert KEY not in str(ei.value)


def test_rate_limit_waits_retry_after_then_succeeds():
    calls, sleeps = [], []

    def opener(req, timeout=None):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.HTTPError(req.full_url, 429, "slow down", {"retry-after": "7"}, io.BytesIO(b"{}"))
        return FakeResp(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())
    assert hf.chat("m", [], KEY, opener=opener, sleep=sleeps.append) == "ok"
    assert sleeps == [7.0, 7.0]


# ------------------------------------------------------------------------------------------------- the loop
def _fake_runner(script):
    seen = []

    def run(task, src):
        seen.append(src)
        return script.pop(0)
    run.seen = seen
    return run


def test_loop_records_rejections_feeds_them_back_and_stops_on_acceptance(tmp_path):
    prompts = []

    def fake_chat(model, messages, key):
        prompts.append(messages[1]["content"])
        return f"idea {len(prompts)}\n```python\nx = {len(prompts)}\n```"

    runner = _fake_runner([
        {"reason": "STATIC_SCAN", "failed_gate": "static_scan", "reward": 0.0, "gates": [
            {"gate": "static_scan", "passed": False, "reason": "STATIC_SCAN", "detail": "banned import numpy"}]},
        {"reason": "OK", "reward": 1.0, "gates": []},
        {"reason": "OK", "reward": 1.0, "gates": []},                  # second model's first attempt
    ])
    att = hf.run_loop("t", instruction="i", stub="s", baseline="b", models=["m1", "m2"], rounds=5, key=KEY,
                      runner=runner, out_dir=tmp_path, chat_fn=fake_chat)
    assert [(a.model, a.round, a.reason, a.outcome) for a in att] == [
        ("m1", 1, "STATIC_SCAN", "REJECTED"), ("m1", 2, "OK", "ACCEPTED_FOR_REVIEW"), ("m2", 1, "OK", "ACCEPTED_FOR_REVIEW")]
    assert "STATIC_SCAN" in prompts[1] and "banned import numpy" in prompts[1]       # round 2 saw round 1's verdict
    assert "STATIC_SCAN" not in prompts[2]                                           # a new model starts with a clean history
    rows = [json.loads(line) for line in (tmp_path / "attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3 and rows[0]["gate"] == "static_scan"
    assert (tmp_path / "kernels" / "m1__r02.py").read_text(encoding="utf-8").strip() == "x = 2"
    summ = hf.summarise(att)
    assert summ["accepted_for_review"] == ["kernels/m1__r02.py", "kernels/m2__r01.py"]
    assert summ["by_reason"] == {"OK": 2, "STATIC_SCAN": 1}


def test_reward_below_one_is_not_an_acceptance(tmp_path):
    runner = _fake_runner([{"reason": "OK", "reward": 0.0, "gates": []}])
    att = hf.run_loop("t", instruction="i", stub="s", baseline="b", models=["m"], rounds=1, key=KEY, runner=runner,
                      out_dir=tmp_path, chat_fn=lambda *a, **k: "x\n```python\npass\n```")
    assert att[0].outcome == "REJECTED"


def test_loop_survives_missing_code_and_api_failures_and_never_logs_the_key(tmp_path):
    replies = iter(["just prose", hf.LoopError(f"HTTP 500 {KEY}")])

    def fake_chat(model, messages, key):
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        return r

    runner = _fake_runner([])
    att = hf.run_loop("t", instruction="i", stub="s", baseline="b", models=["m"], rounds=5, key=KEY, runner=runner,
                      out_dir=tmp_path, chat_fn=fake_chat)
    assert [a.outcome for a in att] == ["NO_CODE", "SANDBOX_ERROR"] and runner.seen == []
    assert KEY not in (tmp_path / "attempts.jsonl").read_text(encoding="utf-8")        # redacted before it is written


def test_extract_kernel_ignores_drafts_inside_reasoning():
    reply = "<think>draft\n```python\nbad = 1\n```\n</think>Idea.\n```python\ngood = 1\n```"
    assert hf.extract_kernel(reply) == ("Idea.", "good = 1\n")
    assert hf.extract_kernel("<think>cut off\n```python\nbad = 1\n```") is None


def test_oversized_request_is_not_retried_and_hides_the_account_id():
    import email.message
    import io
    import urllib.error

    sleeps: list[float] = []
    hdr = email.message.Message()
    hdr["retry-after"] = "5"

    def opener(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "x", hdr, io.BytesIO(b"Request too large in organization `org_abc123`"))

    with pytest.raises(hf.LoopError) as e:
        hf.chat("m", [], "k", opener=opener, sleep=sleeps.append)
    assert sleeps == [] and "org_abc123" not in str(e.value)


def test_reply_budget_shrinks_to_fit_the_per_minute_limit():
    budgets: list[int] = []

    def opener(req, timeout):
        budgets.append(json.loads(req.data)["max_tokens"])
        if len(budgets) == 1:
            raise urllib.error.HTTPError(req.full_url, 413, "x", {}, io.BytesIO(b"Request too large: Limit 8000, Requested 9000"))
        return FakeResp(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())

    assert hf.chat("m", [], "k", opener=opener, max_tokens=6000) == "ok"
    assert budgets == [6000, 4800]
