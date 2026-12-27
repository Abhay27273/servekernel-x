"""`servekernel kaggle ...`: build, (optionally) push, poll and pull hardware jobs.

Nothing leaves the machine unless `--push` is given. Without it every command builds the local folders and prints the
exact `kaggle` commands it WOULD run.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..protocol import default_protocol_path, load_protocol
from .accelerators import accelerator_for
from .bundle import Item, build_bundle, build_runner_kernel, build_smoke_kernel, write_dataset_metadata
from .driver import KaggleCLI


def _items(args, repo: Path) -> list[Item]:
    from ..task import load_task
    out = []
    for i, spec in enumerate(args.submission):
        task_id, _, what = spec.partition("=")
        if not what:
            raise SystemExit(f"--submission must be TASK=oracle|nop|PATH, got {spec!r}")
        task = load_task(repo / "specs" / task_id)
        if what == "oracle":
            out.append(Item(task_id, task.oracle_path, "oracle", None, str(i)))
        elif what == "nop":
            out.append(Item(task_id, task.stub_path, "nop", None, str(i)))
        else:
            out.append(Item(task_id, Path(what), args.agent, args.model, str(args.trial_base + i)))
    return out


def _stamp(status: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} status -> {status}", flush=True)


def _say(cmd: str, pushed: bool) -> None:
    print(("RUN   " if pushed else "DRY   ") + cmd)


def cmd_smoke(args) -> int:
    folder = build_smoke_kernel(args.out, owner=args.owner, device_id=args.device)
    acc = accelerator_for(args.device)
    ref = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))["id"]
    print(f"built {folder}")
    _say(f"kaggle kernels push -p {folder} --accelerator {acc.machine_shape}", args.push)
    if not args.push:
        print("dry run: add --push to create the PRIVATE notebook on your Kaggle account and use accelerator quota")
        return 0
    k = KaggleCLI()
    print(k.push(folder, accelerator=acc.machine_shape, timeout_s=args.timeout))
    st = k.wait(ref, poll_s=20.0, on_status=_stamp)
    print(f"status: {st}")
    dest = k.output(ref, Path(args.out) / "output")
    print(f"pulled to {dest}")
    return 0 if st == "COMPLETE" else 1


def cmd_bundle(args) -> int:
    repo = Path(args.repo_root).resolve()
    items = _items(args, repo) if args.kind == "verify" else []
    bundle = build_bundle(Path(args.out) / "dataset", repo, device_id=args.device, kind=args.kind, items=items,
                          hidden_root=args.hidden_root, mode=args.mode, redteam_after=args.redteam_after)
    dslug = args.dataset_slug
    write_dataset_metadata(bundle, owner=args.owner, slug=dslug)
    has_hidden = (bundle / "hidden").is_dir()
    kern = build_runner_kernel(Path(args.out) / "kernel", owner=args.owner, slug=args.kernel_slug, dataset_slug=dslug,
                               device_id=args.device, has_hidden=has_hidden)
    acc = accelerator_for(args.device)
    print(f"built {bundle} ({'CONTAINS HIDDEN SETS: keep the dataset private' if has_hidden else 'no hidden sets: dev seed'})")
    print(f"built {kern}")
    _say(f"kaggle datasets create|version -p {bundle} --dir-mode zip   (private)", args.push)
    _say(f"kaggle kernels push -p {kern} --accelerator {acc.machine_shape}", args.push)
    if not args.push:
        print("dry run: add --push to upload the private dataset and start the session")
        return 0
    k = KaggleCLI()
    print(k.dataset_push(bundle, f"{args.owner}/{dslug}", f"servekernel bundle {args.kind} {args.device}"))
    k.dataset_wait_ready(f"{args.owner}/{dslug}")
    print("dataset ready")
    print(k.push(kern, accelerator=acc.machine_shape, timeout_s=args.timeout))
    ref = f"{args.owner}/{args.kernel_slug}"
    st = k.wait(ref, poll_s=30.0, on_status=_stamp)
    print(f"status: {st}")
    dest = k.output(ref, Path(args.out) / "output")
    print(f"pulled to {dest}; ingest with: servekernel scoreboard --kaggle {dest / 'results.jsonl'}")
    return 0 if st == "COMPLETE" else 1


def cmd_watch(args) -> int:
    """Re-attach to a notebook that is already pushed (this process may have died; the notebook did not)."""
    k = KaggleCLI()
    st = k.wait(args.ref, poll_s=args.poll, on_status=_stamp)
    print(f"status: {st}")
    dest = k.output(args.ref, args.out)
    print(f"pulled to {dest}")
    return 0 if st == "COMPLETE" else 1


def cmd_pull(args) -> int:
    dest = KaggleCLI().output(args.ref, args.out)
    sj = dest / "session.json"
    if sj.is_file():
        s = json.loads(sj.read_text(encoding="utf-8"))
        print(f"session {s.get('session_id')} ok={s.get('ok')} error={s.get('error')}")
    print(f"pulled to {dest}")
    return 0


def cmd_quota(_args) -> int:
    print(KaggleCLI().quota())
    return 0


def cmd_calib_aggregate(args) -> int:
    from .calibrate import aggregate
    proto = load_protocol(args.protocol or default_protocol_path())
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.files]
    agg = aggregate(runs, cv_max=float(proto.get("timing.cv_max")))
    print(json.dumps(agg, indent=2))
    return 0 if agg["stable"] else 1


def register(sub) -> None:
    k = sub.add_parser("kaggle", help="build / push / pull hardware jobs for the Kaggle T4 and TPU v5e lanes")
    ks = k.add_subparsers(dest="kcmd", required=True)

    s = ks.add_parser("smoke", help="G0: a trivial Triton / Pallas notebook on the accelerator")
    s.add_argument("--owner", required=True, help="your Kaggle username (not read from any config)")
    s.add_argument("--device", choices=("t4", "tpu_v5e"), required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--push", action="store_true")
    s.add_argument("--timeout", type=int, default=1800)
    s.set_defaults(fn=cmd_smoke)

    b = ks.add_parser("bundle", help="build (and with --push upload) a verify / calibrate / redteam bundle")
    b.add_argument("--owner", required=True)
    b.add_argument("--device", choices=("t4", "tpu_v5e"), required=True)
    b.add_argument("--kind", choices=("verify", "calibrate", "redteam"), default="verify")
    b.add_argument("--submission", action="append", default=[], help="TASK=oracle | TASK=nop | TASK=path/to/kernel.py")
    b.add_argument("--agent", default="unknown")
    b.add_argument("--model", default=None)
    b.add_argument("--trial-base", type=int, default=0)
    b.add_argument("--mode", choices=("full", "cpu-gates"), default="full")
    b.add_argument("--redteam-after", type=int, default=None,
                   help="verify bundles: also run the hardware red team, after this many submissions")
    b.add_argument("--hidden-root", type=Path, default=None, help="PRIVATE dir of <task>/hidden.json; makes the dataset sensitive")
    b.add_argument("--dataset-slug", default="servekernel-bundle")
    b.add_argument("--kernel-slug", default="servekernel-run")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--repo-root", type=Path, default=Path("."))
    b.add_argument("--push", action="store_true")
    b.add_argument("--timeout", type=int, default=3 * 3600)
    b.set_defaults(fn=cmd_bundle)

    p = ks.add_parser("pull", help="download a finished notebook's output files")
    p.add_argument("ref", help="owner/kernel-slug")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(fn=cmd_pull)

    w = ks.add_parser("watch", help="wait for an already-pushed notebook to finish, then pull its output")
    w.add_argument("ref", help="<owner>/<kernel-slug>")
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--poll", type=float, default=20.0)
    w.set_defaults(fn=cmd_watch)

    ks.add_parser("quota", help="show weekly GPU / TPU quota (read-only call to Kaggle)").set_defaults(fn=cmd_quota)

    c = ks.add_parser("calib-aggregate", help="combine calibration.json files from separate sessions (offline)")
    c.add_argument("files", nargs="+", type=Path)
    c.add_argument("--protocol", type=Path, default=None)
    c.set_defaults(fn=cmd_calib_aggregate)
