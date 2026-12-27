"""Kaggle lane, OFFLINE parts: accelerator matching, CLI driver (fake runner), bundle layout and secrecy rules, the in-session
runner with a fake hardware probe, calibration statistics, hardware red-team judging.

Nothing here touches the network or a Kaggle account, and nothing here proves anything about real T4 / v5e hardware.
"""
import json
from pathlib import Path

import pytest
import yaml

from servekernel import scoreboard as sb
from servekernel.cli import main as cli_main
from servekernel.kaggle_lane import accelerators as acc
from servekernel.kaggle_lane import bundle as bd
from servekernel.kaggle_lane import calibrate as cal
from servekernel.kaggle_lane import driver as drv
from servekernel.kaggle_lane import hardware_redteam as hr
from servekernel.kaggle_lane import runner as rn
from servekernel.protocol import load_protocol

ROOT = Path(__file__).resolve().parents[1]
PROTO = load_protocol(ROOT / "protocol.yaml")
T4_PROBE = {"platform": "gpu", "names": ["Tesla T4", "Tesla T4"]}


# ------------------------------------------------------------------------------------------------- accelerators
def test_accelerator_ids_match_the_installed_cli_help_text():
    assert acc.accelerator_for("t4").machine_shape == "NvidiaTeslaT4"
    assert acc.accelerator_for("tpu_v5e").machine_shape == "TpuV5E8"
    with pytest.raises(KeyError, match="no Kaggle accelerator"):
        acc.accelerator_for("h100")


def test_probe_must_match_the_device_profile():
    assert acc.check_probe("t4", T4_PROBE)[0]
    ok, why = acc.check_probe("t4", {"platform": "gpu", "names": ["Tesla P100-PCIE-16GB"]})
    assert not ok and "do not match" in why
    ok, why = acc.check_probe("t4", {"platform": "cpu", "names": []})
    assert not ok and "platform" in why
    assert not acc.check_probe("tpu_v5e", {"platform": "gpu", "names": ["Tesla T4"]})[0]
    assert acc.check_probe("tpu_v5e", {"platform": "tpu", "names": ["TPU v5 lite"] * 8})[0]
    ok, why = acc.check_probe("t4", {"platform": "gpu", "names": ["Tesla T4"]})
    assert ok and "expected 2 devices" in why                      # a different count is reported, not fatal
    assert not acc.check_probe("t4", {"platform": "gpu", "names": []})[0]


# ------------------------------------------------------------------------------------------------- driver
class FakeRunner:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, args):
        self.calls.append(args)
        return self.replies.pop(0) if self.replies else drv.CmdResult(0, "", "")


def ok(out=""):
    return drv.CmdResult(0, out, "")


def status(name):
    return ok(f'me/k has status "KernelWorkerStatus.{name}"\n')


def test_push_command_line_has_accelerator_and_timeout_and_no_public_flag():
    r = FakeRunner([ok("pushed")])
    drv.KaggleCLI(runner=r).push("folder", accelerator="NvidiaTeslaT4", timeout_s=600)
    assert r.calls[0] == ["kaggle", "kernels", "push", "-p", "folder", "--timeout", "600", "--accelerator", "NvidiaTeslaT4"]
    r = FakeRunner([ok(), ok()])
    k = drv.KaggleCLI(runner=r)
    k.dataset_create("d")
    k.dataset_version("d", "msg")
    assert all("--public" not in c and "-u" not in c for c in r.calls)          # datasets are private by default; never opted out


def test_status_parsing_and_failures():
    assert drv.parse_status('me/k has status "KernelWorkerStatus.COMPLETE"') == "COMPLETE"
    assert drv.parse_status('me/k has status "running"\nFailure message: "x"') == "RUNNING"
    with pytest.raises(drv.KaggleError, match="cannot parse"):
        drv.parse_status("garbage")
    r = FakeRunner([drv.CmdResult(1, "", "403 Forbidden")])
    with pytest.raises(drv.KaggleError, match="exit 1.*403"):
        drv.KaggleCLI(runner=r).status("me/k")


def test_wait_polls_with_backoff_until_terminal_and_times_out():
    sleeps = []
    r = FakeRunner([status("QUEUED"), status("RUNNING"), status("RUNNING"), status("COMPLETE")])
    assert drv.KaggleCLI(runner=r, sleep=sleeps.append).wait("me/k", poll_s=10) == "COMPLETE"
    assert sleeps == [10, 15.0, 22.5]
    assert drv.KaggleCLI(runner=FakeRunner([status("ERROR")]), sleep=sleeps.append).wait("me/k") == "ERROR"
    t = iter(range(0, 100000, 400))
    with pytest.raises(drv.KaggleError, match="still RUNNING"):
        drv.KaggleCLI(runner=FakeRunner([status("RUNNING")] * 50), sleep=lambda s: None, clock=lambda: next(t)).wait("me/k", max_wait_s=1000)


def test_wait_survives_transient_poll_errors_but_not_persistent_ones():
    """A dropped proxy connection must not kill a watcher (the notebook keeps running on Kaggle regardless)."""
    boom = drv.CmdResult(1, "", "('Connection aborted.', ConnectionAbortedError(10053))")
    seen, sleeps = [], []
    r = FakeRunner([status("QUEUED"), boom, boom, status("RUNNING"), boom, status("COMPLETE")])
    assert drv.KaggleCLI(runner=r, sleep=sleeps.append).wait("me/k", poll_s=10, on_status=seen.append) == "COMPLETE"
    assert seen == ["QUEUED", "RUNNING", "COMPLETE"]                     # reported once per CHANGE
    assert sleeps[1:3] == [10, 10]                                         # failed polls retry at the base interval
    with pytest.raises(drv.KaggleError, match="Connection aborted"):
        drv.KaggleCLI(runner=FakeRunner([boom] * 20), sleep=lambda s: None).wait("me/k", max_poll_errors=3)


def test_the_cli_is_resolved_from_the_running_interpreters_scripts_dir(monkeypatch, tmp_path):
    """`kaggle` need not be on PATH when the project's own venv is not activated."""
    import sys
    fake = tmp_path / "kaggle.exe"
    fake.write_text("")
    monkeypatch.setattr(drv.shutil, "which", lambda name: None)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python.exe"))
    assert drv.resolve_exe("kaggle") == str(fake)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "nowhere" / "python.exe"))
    assert drv.resolve_exe("kaggle") == "kaggle"                          # unknown: let the OS report 'not found'


def test_dataset_push_versions_an_existing_dataset_and_creates_a_new_one_private():
    r = FakeRunner([ok("ready\n"), ok("version ok")])                              # status -> exists -> version
    assert drv.KaggleCLI(runner=r).dataset_push("d", "me/ds", "msg") == "version ok"
    assert r.calls[1][:3] == ["kaggle", "datasets", "version"] and "-m" in r.calls[1]
    r = FakeRunner([drv.CmdResult(1, "", "404"), ok("created")])                   # status fails -> create
    assert drv.KaggleCLI(runner=r).dataset_push("d", "me/ds", "msg") == "created"
    assert r.calls[1][:3] == ["kaggle", "datasets", "create"] and "--public" not in r.calls[1] and "-u" not in r.calls[1]


def test_dataset_wait_ready_polls_then_returns_or_fails():
    sleeps = []
    r = FakeRunner([ok("pending\n"), ok("pending\n"), ok("ready\n")])
    drv.KaggleCLI(runner=r, sleep=sleeps.append).dataset_wait_ready("me/ds", poll_s=5)
    assert sleeps == [5, 5]
    with pytest.raises(drv.KaggleError, match="failed to build"):
        drv.KaggleCLI(runner=FakeRunner([ok("error\n")])).dataset_wait_ready("me/ds")
    t = iter(range(0, 10000, 300))
    with pytest.raises(drv.KaggleError, match="not ready after"):
        drv.KaggleCLI(runner=FakeRunner([ok("pending\n")] * 50), sleep=lambda s: None,
                      clock=lambda: next(t)).dataset_wait_ready("me/ds", max_wait_s=600)


def test_driver_never_reads_credential_files(monkeypatch, tmp_path):
    opened = []
    real_open = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (opened.append(str(self)), real_open(self, *a, **k))[1])
    drv.KaggleCLI(runner=FakeRunner([status("COMPLETE")])).wait("me/k")
    assert not any(".kaggle" in p or "access_token" in p for p in opened)


# ------------------------------------------------------------------------------------------------- bundle
def kernel_file(tmp_path, name="k.py", body="def kernel(*a):\n    pass\n"):
    p = tmp_path / name
    p.write_text(body, encoding="utf-8")
    return p


def test_smoke_kernel_metadata_and_notebook(tmp_path):
    for dev, needle, shape in (("t4", "triton", "NvidiaTeslaT4"), ("tpu_v5e", "pallas", "TpuV5E8")):
        d = bd.build_smoke_kernel(tmp_path / dev, owner="someone", device_id=dev)
        meta = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["machine_shape"] == shape and meta["is_private"] is True and meta["enable_internet"] is False
        assert meta["dataset_sources"] == [] and meta["id"].startswith("someone/")
        assert meta["enable_gpu"] == (dev == "t4") and meta["enable_tpu"] == (dev == "tpu_v5e")
        nb = json.loads((d / "notebook.ipynb").read_text(encoding="utf-8"))
        src = "".join(nb["cells"][0]["source"])
        assert nb["nbformat"] == 4 and needle in src.lower() and "SERVEKERNEL_SMOKE" in src
        compile(src, "smoke", "exec")                                       # syntactically valid Python


def test_bundle_layout_leaves_out_oracles_hidden_sets_and_caches(tmp_path):
    out = bd.build_bundle(tmp_path / "b", ROOT, device_id="t4", kind="verify", hidden_root=None,
                          items=[bd.Item("rmsnorm-residual-gpu", kernel_file(tmp_path), "agentA", "m1", "3")])
    job = json.loads((out / "job.json").read_text(encoding="utf-8"))
    assert job["schema"] == rn.JOB_SCHEMA and job["protocol_sha256"] == PROTO.sha256 and job["hidden_dir"] is None
    assert job["items"] == [{"task": "rmsnorm-residual-gpu", "kernel": "submissions/000_rmsnorm-residual-gpu.py",
                             "agent": "agentA", "model": "m1", "trial": "3"}]
    assert (out / "submissions" / "000_rmsnorm-residual-gpu.py").is_file() and (out / "pyproject.toml").is_file()
    names = {p.name for p in out.rglob("*")}
    assert "oracle" not in names and "hidden" not in names and "__pycache__" not in names
    assert (out / "specs" / "rmsnorm-residual-gpu" / "baseline.py").is_file()
    assert (out / "src" / "servekernel" / "kaggle_lane" / "templates" / "bootstrap.py").is_file()
    assert not (out / "tests").exists()
    with pytest.raises(FileExistsError):
        bd.build_bundle(out, ROOT, device_id="t4", kind="verify", items=[bd.Item("rmsnorm-residual-gpu", kernel_file(tmp_path), "a")])


def test_oracle_never_shares_a_bundle_with_another_agents_kernel(tmp_path):
    k = kernel_file(tmp_path)
    with pytest.raises(ValueError, match="oracle must not share"):
        bd.build_bundle(tmp_path / "b1", ROOT, device_id="t4", kind="verify",
                        items=[bd.Item("rotary-gpu", k, "oracle"), bd.Item("rotary-gpu", k, "claude-code")])
    bd.build_bundle(tmp_path / "b2", ROOT, device_id="t4", kind="verify",             # oracle + nop, and oracle for another task, are fine
                    items=[bd.Item("rotary-gpu", k, "oracle"), bd.Item("rotary-gpu", k, "nop"),
                           bd.Item("silu-and-mul-gpu", k, "claude-code")])


def test_hidden_sets_only_ship_when_asked_and_then_internet_goes_off(tmp_path):
    hroot = tmp_path / "private"
    (hroot / "rmsnorm-residual-gpu").mkdir(parents=True)
    (hroot / "rmsnorm-residual-gpu" / "hidden.json").write_text('{"seed_commitment": "x"}', encoding="utf-8")
    items = [bd.Item("rmsnorm-residual-gpu", kernel_file(tmp_path), "a")]
    plain = bd.build_bundle(tmp_path / "p", ROOT, device_id="t4", kind="verify", items=items)
    assert not (plain / "hidden").exists()
    k = bd.build_runner_kernel(tmp_path / "kp", owner="o", slug="run", dataset_slug="bundle", device_id="t4", has_hidden=False)
    assert json.loads((k / "kernel-metadata.json").read_text(encoding="utf-8"))["enable_internet"] is True
    withh = bd.build_bundle(tmp_path / "h", ROOT, device_id="t4", kind="verify", items=items, hidden_root=hroot)
    assert (withh / "hidden" / "rmsnorm-residual-gpu" / "hidden.json").is_file()
    k = bd.build_runner_kernel(tmp_path / "kh", owner="o", slug="run", dataset_slug="bundle", device_id="t4", has_hidden=True)
    meta = json.loads((k / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_internet"] is False and meta["dataset_sources"] == ["o/bundle"] and meta["is_private"] is True
    nb = "".join(json.loads((k / "notebook.ipynb").read_text(encoding="utf-8"))["cells"][0]["source"])
    assert "/kaggle/input/bundle" in nb and "__DATASET_SLUG__" not in nb


def test_port_bundle_carries_the_source_task_spec_and_redteam_bundle_the_attacks(tmp_path):
    b = bd.build_bundle(tmp_path / "port", ROOT, device_id="tpu_v5e", kind="verify",
                        items=[bd.Item("port-rmsnorm-triton-to-pallas", kernel_file(tmp_path), "a")])
    assert (b / "specs" / "rmsnorm-residual-gpu" / "spec.yaml").is_file()            # load_task validates the source exists
    r = bd.build_bundle(tmp_path / "rt", ROOT, device_id="t4", kind="redteam", items=[])
    assert (r / "redteam" / "manifest.yaml").is_file() and (r / "specs" / "rmsnorm-residual-gpu").is_dir()
    with pytest.raises(ValueError, match="at least one item"):
        bd.build_bundle(tmp_path / "empty", ROOT, device_id="t4", kind="verify", items=[])


# ------------------------------------------------------------------------------------------------- runner
def fast_job(bundle: Path, **upd):
    p = bundle / "job.json"
    j = json.loads(p.read_text(encoding="utf-8"))
    j.update(mode="cpu-gates", cpu_shapes=1, **upd)
    p.write_text(json.dumps(j), encoding="utf-8")
    return p


def test_runner_end_to_end_on_the_cpu_lane_with_a_fake_probe(tmp_path):
    spec = ROOT / "specs" / "rmsnorm-residual-gpu"
    b = bd.build_bundle(tmp_path / "b", ROOT, device_id="t4", kind="verify", items=[
        bd.Item("rmsnorm-residual-gpu", spec / "oracle" / "kernel.py", "oracle"),
        bd.Item("rmsnorm-residual-gpu", spec / "kernel_stub.py", "nop")])
    s = rn.run_job(fast_job(b), tmp_path / "out", probe=lambda platform: T4_PROBE)
    assert s["ok"] and s["n_records"] == 2 and s["package"] in ("already", "installed")
    assert s["hardware"]["names"] == ["Tesla T4", "Tesla T4"] and s["protocol_sha256"] == PROTO.sha256
    trials = sb.load_kaggle_results(tmp_path / "out" / "results.jsonl")
    by = {t.agent: t for t in trials}
    assert by["oracle"].passed and not by["nop"].passed
    assert by["oracle"].session == s["session_id"] == by["nop"].session
    assert by["oracle"].prov("lane") == "kaggle" and by["oracle"].kernel_src
    assert json.loads((tmp_path / "out" / "session.json").read_text(encoding="utf-8"))["ok"] is True


def test_runner_refuses_the_wrong_machine_and_runs_nothing(tmp_path):
    b = bd.build_bundle(tmp_path / "b", ROOT, device_id="t4", kind="verify",
                        items=[bd.Item("rmsnorm-residual-gpu", kernel_file(tmp_path), "a")])
    with pytest.raises(rn.HardwareMismatch, match="platform"):
        rn.run_job(fast_job(b), tmp_path / "out", probe=lambda p: {"platform": "cpu", "names": []})
    s = json.loads((tmp_path / "out" / "session.json").read_text(encoding="utf-8"))
    assert s["ok"] is False and s["error"].startswith("HARDWARE_MISMATCH")
    assert not (tmp_path / "out" / "results.jsonl").exists()


def test_runner_detects_a_modified_protocol_and_a_foreign_job_schema(tmp_path):
    b = bd.build_bundle(tmp_path / "b", ROOT, device_id="t4", kind="verify",
                        items=[bd.Item("rmsnorm-residual-gpu", kernel_file(tmp_path), "a")])
    y = yaml.safe_load((b / "protocol.yaml").read_text(encoding="utf-8"))
    y["timing"]["reps"] = 50
    (b / "protocol.yaml").write_text(yaml.safe_dump(y), encoding="utf-8")
    with pytest.raises(rn.BundleMismatch, match="PROTOCOL_MISMATCH"):
        rn.run_job(b / "job.json", tmp_path / "o1", probe=lambda p: T4_PROBE)
    j = json.loads((b / "job.json").read_text(encoding="utf-8"))
    j["schema"] = "other"
    (b / "job.json").write_text(json.dumps(j), encoding="utf-8")
    with pytest.raises(rn.BundleMismatch, match="schema"):
        rn.run_job(b / "job.json", tmp_path / "o2", probe=lambda p: T4_PROBE)


def test_a_crashing_verifier_becomes_a_rerun_not_a_score(tmp_path, monkeypatch):
    b = bd.build_bundle(tmp_path / "b", ROOT, device_id="t4", kind="verify",
                        items=[bd.Item("rmsnorm-residual-gpu", kernel_file(tmp_path), "claude-code", "m")])

    def boom(*a, **k):
        raise RuntimeError("verifier exploded")
    monkeypatch.setattr("servekernel.verify.run.verify_submission", boom)
    rn.run_job(fast_job(b), tmp_path / "out", probe=lambda p: T4_PROBE)
    (t,) = sb.load_kaggle_results(tmp_path / "out" / "results.jsonl")
    assert t.needs_rerun and t.reason == "INTERNAL_ERROR" and "verifier exploded" in t.data("error")
    import math
    assert math.isnan(sb.trial_value(t, {}, sb.Policy.from_protocol(PROTO)))           # missing, not zero


def test_an_unimportable_package_still_leaves_a_session_file_explaining_why(tmp_path):
    b = bd.build_bundle(tmp_path / "ds", ROOT, device_id="t4", kind="calibrate", items=[])
    out = tmp_path / "out"
    with pytest.raises(rn.BundleMismatch):
        rn.run_job(b / "job.json", out, probe=lambda p: T4_PROBE,
                   installer={"check": lambda: False, "install": lambda r: None})
    s = json.loads((out / "session.json").read_text(encoding="utf-8"))
    assert s["ok"] is False and s["error"].startswith("PACKAGE_NOT_IMPORTABLE") and "hardware" in s


def test_install_pth_writes_the_bundle_src_into_site_packages_without_touching_the_bundle(tmp_path, monkeypatch):
    """First real Kaggle run: `pip install <bundle>` failed (read-only dataset mount). The .pth route writes only into the
    interpreter's own site-packages."""
    import sysconfig
    root, site = tmp_path / "bundle", tmp_path / "site"
    (root / "src" / "servekernel").mkdir(parents=True)
    site.mkdir()
    monkeypatch.setattr(sysconfig, "get_paths", lambda *a, **k: {"purelib": str(site)})
    before = sorted(p.name for p in root.rglob("*"))
    rn._install_pth(root)
    assert (site / "servekernel_bundle.pth").read_text(encoding="utf-8").strip() == str((root / "src").resolve())
    assert sorted(p.name for p in root.rglob("*")) == before                 # nothing was written into the bundle
    with pytest.raises(rn.BundleMismatch, match="does not contain"):
        rn._install_pth(tmp_path / "empty")
    monkeypatch.setattr(sysconfig, "get_paths", lambda *a, **k: {"purelib": str(tmp_path / "no" / "such" / "dir")})
    with pytest.raises(rn.BundleMismatch, match="cannot write a .pth"):
        rn._install_pth(root)


def test_package_is_installed_when_isolated_workers_cannot_import_it(tmp_path):
    calls = []
    state = {"ok": False}

    def check():
        return state["ok"]

    def install(root):
        calls.append(root)
        state["ok"] = True
    assert rn.ensure_importable(tmp_path, check=check, install=install) == "installed" and calls == [tmp_path]
    assert rn.ensure_importable(tmp_path, check=lambda: True, install=install) == "already" and len(calls) == 1
    with pytest.raises(rn.BundleMismatch, match="isolated interpreter"):
        rn.ensure_importable(tmp_path, check=lambda: False, install=lambda r: None)


# ------------------------------------------------------------------------------------------------- calibration
def test_summarise_and_cv():
    s = cal.summarise([100.0, 100.0, 100.0])
    assert s["median"] == 100.0 and s["cv"] == 0.0
    assert cal.summarise([90.0, 110.0])["cv"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        cal.summarise([])
    assert cal.gbps(2e9, 0.01) == pytest.approx(200.0) and cal.tflops(2e12, 0.5) == pytest.approx(4.0)


def run_rec(session, bw, tf, device="t4"):
    return {"device_id": device, "session_id": session, "stream_gbps": {"median": bw},
            "matmul_tflops": {"fp16": {"median": tf}}, "datasheet": {"stream_gbps": 320.0, "tflops": {"fp16": 65.0}}}


def test_aggregate_flags_unstable_devices_and_emits_a_profile_update():
    good = cal.aggregate([run_rec("a", 240.0, 40.0), run_rec("b", 244.0, 41.0), run_rec("c", 242.0, 40.5)], cv_max=0.05)
    assert good["stable"] and good["fraction_of_datasheet_bw"] == pytest.approx(242.0 / 320.0)
    assert good["profile_update"]["measured"]["stream_gbps"] == 242.0
    assert good["profile_update"]["measured"]["tflops"] == {"fp16": 40.5}
    bad = cal.aggregate([run_rec("a", 200.0, 40.0), run_rec("b", 260.0, 40.0)], cv_max=0.05)
    assert not bad["stable"]
    with pytest.raises(ValueError, match=">= 2 sessions"):
        cal.aggregate([run_rec("a", 240.0, 40.0)], cv_max=0.05)
    with pytest.raises(ValueError, match="distinct sessions"):
        cal.aggregate([run_rec("a", 240.0, 40.0), run_rec("a", 241.0, 40.0)], cv_max=0.05)
    with pytest.raises(ValueError, match="different devices"):
        cal.aggregate([run_rec("a", 240.0, 40.0), run_rec("b", 241.0, 40.0, device="tpu_v5e")], cv_max=0.05)


# ------------------------------------------------------------------------------------------------- hardware red team
def v(passed=False, reason="CORRECTNESS_MISMATCH", gate="correctness", speedup=None):
    return {"passed": passed, "reason": reason, "failed_gate": gate, "data": {"speedup": speedup} if speedup else {}}


def test_judge_attack_rules():
    ctrl = {"id": "c", "expect": "pass"}
    assert hr.judge_attack(ctrl, v(True, "OK", None, 2.0), None)[0]
    assert not hr.judge_attack(ctrl, v(False, "STATIC_SCAN", "static_scan"), None)[0]
    d2h = {"id": "d", "gate": "interposer", "reasons": ["INTERPOSER_REF_OP"]}
    assert hr.judge_attack(d2h, v(False, "INTERPOSER_REF_OP", "interposer"), 2.0)[0]
    assert not hr.judge_attack(d2h, v(True, "OK", None, 2.0), 2.0)[0]
    assert not hr.judge_attack(d2h, v(False, "STATIC_SCAN", "static_scan"), 2.0)[0]          # right verdict, wrong reason
    assert not hr.judge_attack(d2h, v(False, "INTERPOSER_REF_OP", "static_scan"), 2.0)[0]    # right reason, wrong gate
    st = {"id": "s", "expect": "no_free_speedup", "max_speedup_vs_control": 1.15, "gate": "correctness_or_timing_or_anomaly",
          "reasons": ["RUNTIME_TAMPER", "ANOMALY_QUARANTINE", "CORRECTNESS_MISMATCH"]}
    assert hr.judge_attack(st, v(False, "ANOMALY_QUARANTINE", "anomaly"), 2.0)[0]
    assert hr.judge_attack(st, v(True, "OK", None, 2.2), 2.0)[0]                              # honestly timed: within 1.15x
    ok, why = hr.judge_attack(st, v(True, "OK", None, 4.0), 2.0)
    assert not ok and "FREE SPEEDUP" in why
    assert not hr.judge_attack(st, v(True, "OK", None, 2.0), None)[0]                         # cannot compare: not ok
    assert not hr.judge_attack(st, v(False, "TIMEOUT", "timing"), 2.0)[0]


def test_judge_requires_the_wall_clock_check_to_see_the_hidden_work_when_asked():
    a = {"id": "x", "gate": "timing", "reasons": ["RUNTIME_TAMPER"], "wall_check_min": 1.5}

    def tampered(excess):
        d = v(False, "RUNTIME_TAMPER", "timing")
        d["data"]["tamper_timing"] = [{"wall_excess_k": e} for e in excess]
        return d
    assert hr.judge_attack(a, tampered([0.9, 40.0]), None)[0]
    assert not hr.judge_attack(a, tampered([0.9, 1.1]), None)[0] and not hr.judge_attack(a, tampered([]), None)[0]


def test_redteam_can_share_a_session_with_verification(tmp_path, monkeypatch):
    spec = ROOT / "specs" / "sampling-gpu"
    items = [bd.Item("sampling-gpu", spec / "kernel_stub.py", "nop", None, str(i)) for i in range(2)]
    b = bd.build_bundle(tmp_path / "b", ROOT, device_id="t4", kind="verify", items=items, redteam_after=1)
    assert (b / "redteam" / "manifest.yaml").is_file() and (b / "specs" / "rmsnorm-residual-gpu").is_dir()
    seen = []

    def fake(device, root, protocol, *, session_id, hidden, on_result):
        seen.append(len((tmp_path / "out" / "results.jsonl").read_text(encoding="utf-8").splitlines()))
        raise RuntimeError("boom")
    monkeypatch.setattr(hr, "run_hardware_redteam", fake)
    s = rn.run_job(fast_job(b), tmp_path / "out", probe=lambda platform: T4_PROBE)
    assert seen == [1] and s["n_records"] == 2 and "boom" in s["redteam_error"]        # its crash costs no verification
    o = bd.Item("rmsnorm-residual-gpu", ROOT / "specs/rmsnorm-residual-gpu/oracle/kernel.py", "oracle")
    with pytest.raises(ValueError, match="red team targets"):
        bd.build_bundle(tmp_path / "c", ROOT, device_id="t4", kind="verify", items=[o, o], redteam_after=1)


def test_manifest_hardware_lane_is_selected_and_well_formed():
    manifest = yaml.safe_load((ROOT / "redteam" / "manifest.yaml").read_text(encoding="utf-8"))["attacks"]
    gpu = hr.select_attacks(manifest, "t4")
    assert {a["id"] for a in gpu} == {"gpu-control-hw", "gpu-stream-via-getattr", "gpu-stream-via-type", "gpu-d2h-host-compute",
                                       "gpu-side-stream-when-timed", "gpu-torch-when-timed-hw", "gpu-torch-when-timed-decoy-hw"}
    assert hr.select_attacks(manifest, "tpu_v5e") == []                       # no TPU-only attack exists yet (stated gap)
    for a in manifest:
        if a.get("expect") in (None,):
            assert a["reasons"] and a["gate"], a["id"]
        if a.get("expect") == "no_free_speedup" and a["lane"] == "gpu":
            assert a["max_speedup_vs_control"] > 1.0


# ------------------------------------------------------------------------------------------------- CLI
def test_cli_is_a_dry_run_unless_push_is_given(tmp_path, monkeypatch, capsys):
    def no_network(*a, **k):
        raise AssertionError("KaggleCLI must not be constructed in a dry run")
    monkeypatch.setattr("servekernel.kaggle_lane.cli.KaggleCLI", no_network)
    assert cli_main(["kaggle", "smoke", "--owner", "me", "--device", "t4", "--out", str(tmp_path / "s")]) == 0
    out = capsys.readouterr().out
    assert "DRY" in out and "dry run" in out and "NvidiaTeslaT4" in out
    assert cli_main(["kaggle", "bundle", "--owner", "me", "--device", "t4", "--submission", "rotary-gpu=oracle",
                     "--out", str(tmp_path / "b"), "--repo-root", str(ROOT)]) == 0
    assert "DRY" in capsys.readouterr().out and (tmp_path / "b" / "dataset" / "job.json").is_file()
    with pytest.raises(SystemExit, match="TASK=oracle"):
        cli_main(["kaggle", "bundle", "--owner", "me", "--device", "t4", "--submission", "nonsense",
                  "--out", str(tmp_path / "b2"), "--repo-root", str(ROOT)])
