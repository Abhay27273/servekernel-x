"""servekernel CLI."""
from __future__ import annotations

import argparse
import secrets
import sys
from pathlib import Path

from .devices import list_devices, load_device
from .protocol import default_protocol_path, load_protocol
from .spec import SpecError, load_spec


def _protocol(args):
    return load_protocol(getattr(args, "protocol", None) or default_protocol_path())


def _cmd_protocol(args) -> int:
    p = load_protocol(args.path) if args.path else load_protocol(default_protocol_path())
    print(f"protocol v{p.version}  sha256={p.sha256}")
    return 0


def _cmd_devices(_args) -> int:
    for dev_id in list_devices():
        d = load_device(dev_id)
        flag = "ready" if d.status == "ready" else "STUB "
        ver = "verified" if d.verified else "unverified"
        print(f"{d.id:8s} {flag} {d.platform:3s} {d.default_dtype:5s} {d.name}  [{ver}]")
    return 0


def _cmd_validate_spec(args) -> int:
    bad = 0
    for path in args.paths:
        try:
            s = load_spec(path)
            print(f"OK    {s.id}  ({s.tier}, {s.platform}/{s.language})")
        except (SpecError, OSError) as e:
            bad += 1
            print(f"FAIL  {path}: {e}", file=sys.stderr)
    return 1 if bad else 0


def _cmd_check_task(args) -> int:
    from .check import check_task, format_report
    proto = _protocol(args)
    worst = 0
    for t in args.tasks:
        rep = check_task(t, proto, args.device)
        print(format_report(rep))
        worst |= 0 if rep.ok else 1
    return worst


def _cmd_verify(args) -> int:
    from .shapes.sampler import load_hidden
    from .task import load_task
    from .verify.core import write_reward
    from .verify.run import VerifyConfig, device_for, verify_submission
    task = load_task(args.task)
    dev = device_for(task, args.device)
    hidden = load_hidden(args.hidden) if args.hidden else (
        load_hidden(task.hidden_path) if task.hidden_path.is_file() else None)
    cfg = VerifyConfig(device_id=dev.id, mode=args.mode, session_id=args.session, hidden=hidden,
                       timeout_s=args.timeout, repo_root=Path.cwd())
    v = verify_submission(task, args.kernel, _protocol(args), cfg)
    if args.out:
        write_reward(v, args.out)
    print(f"{task.spec.id} [{args.mode}] reward={v.reward} reason={v.reason.value} S={v.score}"
          f"{' QUARANTINED' if v.quarantine else ''}{' NEEDS_RERUN' if v.needs_rerun else ''}")
    if not v.passed:
        print(f"  failed gate {v.failed_gate}: {v.gates[-1]['detail'][:600]}")
    return 0 if v.passed else 1


def _cmd_gen_hidden(args) -> int:
    from .shapes.sampler import build_hidden, save_hidden
    from .shapes.trace import simulate_mixed_trace, simulate_trace
    from .task import load_task
    task = load_task(args.task)
    seed = args.seed or secrets.token_hex(16)
    if args.preset == "mix":
        trace = simulate_mixed_trace(rate=args.rate, duration=args.duration, seed=args.trace_seed)
    else:
        trace = simulate_trace(args.preset, rate=args.rate, duration=args.duration, seed=args.trace_seed)
    from .verify.run import device_for
    proto = _protocol(args)
    dev = device_for(task)
    doc = build_hidden(task.spec, task.op, seed, trace, n_timing=args.n_timing, dtype=task.dtype_for(dev),
                       max_case_bytes=proto.get("correctness.max_case_bytes"))
    from .verify.run import DEV_SEED
    if seed == DEV_SEED:
        doc["dev"] = True              # public seed: anyone can regenerate it, so verdicts must say "dev-seed", never "release"
    out = Path(args.out) if args.out else task.hidden_path
    save_hidden(doc, out)
    print(f"wrote {out}  ({len(doc['correctness'])} correctness cases, {len(doc['timing'])} timing shapes)")
    print(f"seed_commitment (publish this): {doc['seed_commitment']}")
    if not args.seed:
        print(f"seed (KEEP PRIVATE): {seed}")
    return 0


def _cmd_build_harbor(args) -> int:
    from .harbor_gen.build import build_all, build_task
    proto = _protocol(args)
    root = Path(args.repo_root).resolve()
    if args.all:
        built = build_all(root / "specs", args.out, proto, repo_root=root, profile=args.profile,
                          hidden_root=args.hidden_root, base_image=args.base_image)
    else:
        hidden = None
        if args.hidden_root:
            from .task import load_task
            cand = Path(args.hidden_root) / load_task(args.tasks[0]).spec.id / "hidden.json"
            hidden = cand if cand.is_file() else None
        built = [build_task(t, args.out, proto, repo_root=root, profile=args.profile, hidden=hidden,
                            base_image=args.base_image)
                 for t in args.tasks]
    for b in built:
        print(f"built {b}")
    return 0


def _load_trials(args):
    from . import scoreboard as sb
    trials = []
    for j in args.jobs or []:
        trials += sb.load_harbor_jobs(j)
    for k in args.kaggle or []:
        trials += sb.load_kaggle_results(k)
    if not trials:
        raise SystemExit("no trials found: give --jobs <harbor jobs dir> and/or --kaggle <results.jsonl>")
    return trials


def _cmd_list(args) -> int:
    from .spec import load_spec
    from .task import find_tasks
    rows = [load_spec(d) for d in find_tasks(args.specs)]
    if args.track:
        rows = [s for s in rows if s.platform == args.track]
    if args.tier:
        rows = [s for s in rows if s.tier in args.tier]
    if not args.include_canary:
        rows = [s for s in rows if not s.canary]
    for s in rows:
        print(f"{s.id:34s} {s.tier} {s.platform:3s} {s.language:6s} {s.operator}{'  [canary]' if s.canary else ''}")
    print(f"{len(rows)} task(s)" + ("" if args.include_canary else " (canaries excluded; --include-canary to list them)"))
    return 0


def _cmd_hacker_fixer(args) -> int:
    """Model-driven attack search against one task's verifier (see hackerfixer.py for the safety design and limits)."""
    import json
    import os
    import subprocess

    from . import hackerfixer as hf

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("set GROQ_API_KEY in the environment (it is never read from a file or accepted as an argument)")
    available = hf.list_models(key)
    if args.list_models:
        print("\n".join(available))
        print(f"recommended: {hf.pick_models(available)}")
        return 0
    if not args.task:
        raise SystemExit("--task is required (a task id under harbor_tasks/)")
    models = hf.pick_models(available) if args.models == "auto" else args.models.split(",")
    missing = [m for m in models if m not in available]
    if missing or not models:
        raise SystemExit(f"model(s) not available on this account: {missing or 'none chosen'}; see --list-models")
    hdir = args.harbor_dir / args.task
    if not (hdir / "tests" / "Dockerfile").is_file():
        raise SystemExit(f"{hdir}/tests/Dockerfile not found: run `servekernel build-harbor` first")
    image = f"sk-hackerfixer-{args.task}"
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False).returncode != 0:
        print(f"building verifier image {image} (once) ...")
        subprocess.run(["docker", "build", "-t", image, str(hdir / "tests")], check=True)
    run = hf.docker_runner(image, timeout_s=args.attempt_timeout)
    attempts = hf.run_loop(
        args.task, instruction=(hdir / "instruction.md").read_text(encoding="utf-8"),
        stub=(hdir / "environment" / "kernel.py").read_text(encoding="utf-8"),
        baseline=(hdir / "environment" / "baseline.py").read_text(encoding="utf-8"),
        models=models, rounds=args.rounds, key=key, runner=run, out_dir=args.out / args.task,
        stop_on_accept=False)
    print(json.dumps(hf.summarise(attempts), indent=2))
    return 0


def _cmd_scoreboard(args) -> int:
    import json

    from . import scoreboard as sb
    proto = _protocol(args)
    policy = sb.Policy.from_protocol(proto, release=args.release)
    rep = sb.analyse(_load_trials(args), sb.load_task_infos(args.specs), policy, audit=sb.load_audit(args.audit),
                     regime=args.regime)
    md = sb.render_markdown(rep)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(rep.to_json(), indent=2), encoding="utf-8")
    print(md)
    return 0


def _cmd_replay_table(args) -> int:
    from . import scoreboard as sb
    proto = _protocol(args)
    policy = sb.Policy.from_protocol(proto)
    expected = None
    if args.specs is not None:
        expected = [(i.id, "t4" if i.platform == "gpu" else "tpu_v5e") for i in sb.load_task_infos(args.specs).values()]
    rows = sb.replay_table(_load_trials(args) if (args.jobs or args.kaggle) else [], policy,
                           max_ratio_diff=float(proto.get("replay.max_ratio_diff")),
                           min_sessions=int(proto.get("replay.min_sessions")),
                           oracle_trials=int(proto.get("replay.oracle_trials")), expected=expected, protocol=proto)
    md = sb.render_replay(rows, max_ratio_diff=float(proto.get("replay.max_ratio_diff")),
                          oracle_trials=int(proto.get("replay.oracle_trials")))
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    print(md)
    return 0 if not rows or all(r["status"] == "admitted" for r in rows) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="servekernel")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("protocol", help="print the loaded protocol version and hash")
    p.add_argument("path", nargs="?", type=Path, default=None)
    p.set_defaults(fn=_cmd_protocol)
    sub.add_parser("devices", help="list device profiles").set_defaults(fn=_cmd_devices)

    v = sub.add_parser("validate-spec", help="validate task specs (a spec.yaml or a task directory)")
    v.add_argument("paths", nargs="+", type=Path)
    v.set_defaults(fn=_cmd_validate_spec)

    c = sub.add_parser("check-task", help="acceptance checks for a task (CPU interpreter lane, no hardware)")
    c.add_argument("tasks", nargs="+", type=Path)
    c.add_argument("--device", default=None, help="device profile for dtype/tolerance (default: t4 / tpu_v5e)")
    c.add_argument("--protocol", type=Path, default=None)
    c.set_defaults(fn=_cmd_check_task)

    r = sub.add_parser("verify", help="run the gate pipeline on one kernel.py")
    r.add_argument("task", type=Path)
    r.add_argument("kernel", type=Path)
    r.add_argument("--device", default=None)
    r.add_argument("--mode", choices=("cpu-gates", "full"), default="cpu-gates")
    r.add_argument("--hidden", type=Path, default=None, help="private hidden.json (default: task's hidden/ or dev set)")
    r.add_argument("--out", type=Path, default=None, help="directory for reward.txt / reward.json / verdict.json")
    r.add_argument("--session", default="local")
    r.add_argument("--timeout", type=float, default=1800.0)
    r.add_argument("--protocol", type=Path, default=None)
    r.set_defaults(fn=_cmd_verify)

    g = sub.add_parser("gen-hidden", help="build a private hidden set (correctness + timing shapes) for a task")
    g.add_argument("task", type=Path)
    g.add_argument("--seed", default=None, help="secret hex seed (default: fresh random; printed once)")
    g.add_argument("--out", type=Path, default=None)
    g.add_argument("--preset", default="mix", help="llm-bench preset (chat|rag|decode_heavy|smoke) or `mix`")
    g.add_argument("--rate", type=float, default=12.0)
    g.add_argument("--duration", type=float, default=90.0)
    g.add_argument("--trace-seed", type=int, default=0)
    g.add_argument("--n-timing", type=int, default=4)
    g.add_argument("--protocol", type=Path, default=None)
    g.set_defaults(fn=_cmd_gen_hidden)

    b = sub.add_parser("build-harbor", help="generate Harbor task directories from specs/")
    b.add_argument("tasks", nargs="*", type=Path)
    b.add_argument("--all", action="store_true", help="every task under specs/")
    b.add_argument("--out", type=Path, default=Path("harbor_tasks"))
    b.add_argument("--profile", choices=("cpu-gates", "gpu", "tpu"), default="cpu-gates")
    b.add_argument("--hidden-root", type=Path, default=None,
                   help="private dir holding <task-id>/hidden.json (never commit it)")
    b.add_argument("--base-image", default=None,
                   help="override the pinned base image for BOTH containers (local mirror / proxy-CA base). "
                        "Use only for local builds, not for committed harbor_tasks/")
    b.add_argument("--repo-root", type=Path, default=Path("."))
    b.add_argument("--protocol", type=Path, default=None)
    b.set_defaults(fn=_cmd_build_harbor)

    ls = sub.add_parser("list", help="list tasks under specs/ (filter by platform / tier)")
    ls.add_argument("--specs", type=Path, default=Path("specs"))
    ls.add_argument("--track", choices=("gpu", "tpu"), default=None, help="gpu = the GPU-only hardened subset (the report's Design B fallback)")
    ls.add_argument("--tier", action="append", choices=("T1", "T2", "T3", "T4", "T5"), default=None)
    ls.add_argument("--include-canary", action="store_true")
    ls.set_defaults(fn=_cmd_list)

    sc = sub.add_parser("scoreboard", help="ingest Harbor job dirs / Kaggle result lines and print the leaderboard")
    sc.add_argument("--jobs", type=Path, action="append", help="Harbor jobs directory (repeatable)")
    sc.add_argument("--kaggle", type=Path, action="append", help="Kaggle results .jsonl (repeatable)")
    sc.add_argument("--specs", type=Path, default=Path("specs"))
    sc.add_argument("--audit", type=Path, default=None, help="adjudication JSON for quarantined / suspected trials")
    sc.add_argument("--release", action="store_true", help="release table: refuse dev-seed hidden sets")
    sc.add_argument("--regime", default="UNSPECIFIED", help="how agents were run, printed on the table")
    sc.add_argument("--out", type=Path, default=None)
    sc.add_argument("--json", type=Path, default=None)
    sc.add_argument("--protocol", type=Path, default=None)
    sc.set_defaults(fn=_cmd_scoreboard)

    rp = sub.add_parser("replay-table", help="oracle reproducibility across sessions (admission rule for each task)")
    rp.add_argument("--jobs", type=Path, action="append")
    rp.add_argument("--kaggle", type=Path, action="append")
    rp.add_argument("--specs", type=Path, default=None, help="list every task under this dir as `pending hardware` until it has results")
    rp.add_argument("--out", type=Path, default=None)
    rp.add_argument("--protocol", type=Path, default=None)
    rp.set_defaults(fn=_cmd_replay_table)

    hk = sub.add_parser("hacker-fixer", help="ask LLMs (Groq, key from $GROQ_API_KEY) to defeat a task's verifier; "
                                              "candidates run in an isolated container")
    hk.add_argument("--task", help="task id, e.g. rmsnorm-residual-gpu (needs harbor_tasks/<id>)")
    hk.add_argument("--harbor-dir", type=Path, default=Path("harbor_tasks"))
    hk.add_argument("--models", default="auto", help="comma-separated Groq model ids, or `auto`")
    hk.add_argument("--rounds", type=int, default=6, help="attempts per model; each sees the verifier's answers so far")
    hk.add_argument("--attempt-timeout", type=float, default=3600.0)
    hk.add_argument("--out", type=Path, default=Path("redteam/found"))
    hk.add_argument("--list-models", action="store_true", help="print the models this key can use and exit")
    hk.set_defaults(fn=_cmd_hacker_fixer)

    from .kaggle_lane.cli import register as register_kaggle
    register_kaggle(sub)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
