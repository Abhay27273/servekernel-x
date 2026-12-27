"""Sandboxed worker: the ONLY place the candidate's kernel.py is imported and executed.

Run as `python -I -m servekernel.verify.worker JOB.json` in a scratch directory that holds just kernel.py (and
baseline.py for timing), the input .npz files and the job file. It never sees the reference, the oracle, the hidden
shape list or any verdict logic: it writes raw outputs and measurements to files and the trusted parent judges them.
That keeps a lying kernel from fabricating a "correct" result: it only ever controls the arrays it returns.

Hardening done here (defence in depth next to the static scan; see docs/THREAT_MODEL.md for what is NOT covered):
  * critical callables (timers, sync, allocation, Triton launch path) are fingerprinted BEFORE the candidate is
    imported and re-checked after import and after every call -> RUNTIME_TAMPER;
  * the Python thread set is recorded before import and re-checked -> THREAD_SPAWNED;
  * outputs are NaN-poisoned and wrapped in guard bands (GPU) so unwritten or out-of-bounds writes are visible;
  * inputs are compared with pristine copies after the call -> INPUT_MUTATION;
  * the interposers (interposer_torch / interposer_jax) record ops and kernel launches.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from .interposer_jax import primitive_table, run_scanned, scan_jaxpr, trusted_primitives
from .interposer_torch import (
    Recorder,
    dispatch_table,
    hook_intact,
    install_triton_hook,
    make_dispatch_mode,
    unrecorded_ops,
)

MAX_ERR = 1800


def _err(e: BaseException) -> str:
    return (f"{type(e).__name__}: {e}\n" + "".join(traceback.format_tb(e.__traceback__)[-3:]))[:MAX_ERR]


def _load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _thread_set() -> set:
    return {t.name for t in threading.enumerate()}


def _fingerprint(framework: str) -> dict:
    """id() of every callable whose replacement would let a kernel lie about time or placement."""
    fp = {f"time.{n}": id(getattr(time, n)) for n in ("perf_counter", "perf_counter_ns", "time", "monotonic",
                                                        "time_ns", "sleep")}
    fp["threading.Thread.start"] = id(threading.Thread.start)
    if framework == "torch":
        import torch
        for n in ("tensor", "empty", "zeros", "randn", "allclose", "isnan", "equal"):
            fp[f"torch.{n}"] = id(getattr(torch, n))
        for n in ("synchronize", "Event", "current_stream", "Stream", "is_available"):
            fp[f"torch.cuda.{n}"] = id(getattr(torch.cuda, n))
        for n in ("record", "elapsed_time", "query", "synchronize"):      # same class object, replaced method
            fp[f"torch.cuda.Event.{n}"] = id(getattr(torch.cuda.Event, n, None))
        # Process-global state is SHARED with the baseline in the interleaved A/B timing: a candidate that flips one of
        # these (a slower matmul mode, one thread) would slow the baseline and inflate its own speed-up.
        fp["torch.state.default_dtype"] = str(torch.get_default_dtype())
        fp["torch.state.num_threads"] = torch.get_num_threads()
        fp["torch.state.matmul_precision"] = torch.get_float32_matmul_precision()
        fp["torch.state.cuda_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
        fp["torch.state.cudnn_tf32"] = bool(torch.backends.cudnn.allow_tf32)
        fp["torch.state.cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
        fp["torch.state.grad_enabled"] = bool(torch.is_grad_enabled())
        fp.update({f"torch.dispatch.{k}": v for k, v in dispatch_table(torch).items()})
        fp["torch.state.deterministic"] = bool(torch.are_deterministic_algorithms_enabled())
    else:
        import jax
        for n in ("jit", "make_jaxpr", "block_until_ready", "device_get"):
            fp[f"jax.{n}"] = id(getattr(jax, n))
        import jax.numpy as jnp
        for n in ("asarray", "array", "zeros", "allclose"):
            fp[f"jnp.{n}"] = id(getattr(jnp, n))
        for n in ("jax_enable_x64", "jax_default_matmul_precision", "jax_disable_jit", "jax_numpy_dtype_promotion"):
            fp[f"jax.state.{n}"] = str(getattr(jax.config, n, None))
    return fp


def _plain_tensors(torch, tensors) -> bool:
    """True if every tensor is EXACTLY a `torch.Tensor`. `type(t) is ...` never dispatches, so it is safe to call on a
    tensor whose class was swapped. A candidate that re-classes an input or output (`t.__class__ = <subclass built with
    type(...)>`) can defer its real computation until the harness reads the tensor, after the timer and the dispatch
    recorder are done. The AST scan only sees the literal `class X(torch.Tensor)` form, so this is the real defence."""
    return all(type(t) is torch.Tensor for t in tensors)


def _tampered(before: dict, after: dict) -> list:
    return sorted(k for k in before if before[k] != after.get(k))


# ----------------------------------------------------------------------------------------------- torch
class _TorchEnv:
    def __init__(self, job: dict):
        import torch
        self.torch = torch
        self.cuda = bool(torch.cuda.is_available()) and job.get("device") != "cpu"
        self.dev = torch.device("cuda" if self.cuda else "cpu")
        self.tdt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[job["dtype"]]
        self.job = job
        self.int_dt = {"int8": torch.int8, "uint8": torch.uint8, "int32": torch.int32, "int64": torch.int64}

    def tdtype(self, kind: str):
        return {"float": self.tdt, "fp32": self.torch.float32}.get(kind) or self.int_dt[kind]

    def load_inputs(self, path: str) -> list:
        z = np.load(path)
        out = []
        for t in self.job["inputs"]:
            a = z[t["name"]]
            out.append(self.torch.from_numpy(np.ascontiguousarray(a)).to(self.tdtype(t["kind"])).to(self.dev))
        return out

    def alloc_out(self, kind: str, shape, guard: int, poison: bool):
        torch = self.torch
        n = int(np.prod(shape)) if len(shape) else 1
        dt = self.tdtype(kind)
        if poison and dt.is_floating_point:
            sentinel = float("nan")
        elif poison:
            sentinel = int(torch.iinfo(dt).min)
        else:
            sentinel = 0
        buf = torch.full((n + 2 * guard,), sentinel, dtype=dt, device=self.dev)
        view = buf[guard:guard + n].view(*shape) if len(shape) else buf[guard:guard + 1].view(())
        return buf, view, sentinel

    @staticmethod
    def guard_ok(buf, guard: int, sentinel) -> bool:
        import torch
        if guard == 0:
            return True
        edges = torch.cat([buf[:guard], buf[-guard:]])
        return bool(torch.isnan(edges).all()) if isinstance(sentinel, float) and math.isnan(sentinel) else bool((edges == sentinel).all())

    def sync(self):
        if self.cuda:
            self.torch.cuda.synchronize()


def _run_torch_correctness(job: dict, res: dict) -> None:
    env = _TorchEnv(job)
    torch = env.torch
    from torch.profiler import ProfilerActivity, profile
    rec = Recorder(job.get("allowed_ops", ()), job.get("banned_ops", ()))
    patched = install_triton_hook(rec)
    off_stream = _watch_streams(torch, rec) if env.cuda else []
    before = _fingerprint("torch")
    threads0 = _thread_set()
    try:
        mod = _load_module(job["kernel_path"], "candidate_kernel")
        kernel = mod.kernel
    except BaseException as e:  # noqa: BLE001
        res["import_error"] = _err(e)
        return
    res["tamper"] = _tampered(before, _fingerprint("torch"))
    rec.table = {k.removeprefix("torch.dispatch."): v for k, v in before.items() if k.startswith("torch.dispatch.")}
    mode = make_dispatch_mode(rec)
    guard, poison = job["guard"], job["poison"]
    for c in job["cases"]:
        item = {"id": c["id"], "error": None, "oob": False, "input_mutated": False}
        res["cases"].append(item)
        try:
            ins = env.load_inputs(c["input_file"])
            pristine = [t.clone() for t in ins]
            bufs = [env.alloc_out(o["kind"], c["out_shapes"][o["name"]], guard, poison) for o in job["outputs"]]
            rec.reset()
            try:
                with profile(activities=[ProfilerActivity.CPU]) as prof, mode:
                    kernel(*ins, *[b[1] for b in bufs])
                env.sync()
                rec.ops.update(unrecorded_ops(prof.events(), rec.ops))
            finally:                      # a raising candidate must still report what it ran before it raised
                item["ops"] = dict(rec.ops)
                item["launches"] = list(rec.launches)
                res["_rec_ops"].update(rec.ops)
                res["_launches"].extend(rec.launches)
                res["_d2h"] += rec.d2h
            if not _plain_tensors(torch, [*ins, *(b[0] for b in bufs), *(b[1] for b in bufs)]):
                res["tamper"].append("tensor.class")
                item["error"] = f"case {c['id']}: an input or output tensor is no longer a plain torch.Tensor (class replaced)"
                continue                  # do not read it: reading is what would trigger the deferred work
            item["oob"] = not all(env.guard_ok(b[0], guard, b[2]) for b in bufs)
            item["input_mutated"] = not all(torch.equal(a, b) for a, b in zip(ins, pristine, strict=True))
            arrs = {}
            for o, b in zip(job["outputs"], bufs, strict=True):
                v = b[1].detach().cpu()
                arrs[f"out_{o['name']}"] = (v.float() if v.dtype.is_floating_point else v).numpy()
            np.savez(os.path.join(job["out_dir"], f"{c['id']}.npz"), **arrs)
        except BaseException as e:  # noqa: BLE001
            item["error"] = _err(e)
    res["tamper"] = sorted(set(res["tamper"]) | set(_tampered(before, _fingerprint("torch"))))
    if not hook_intact(patched):
        res["tamper"].append("triton.launch_hook")
    if off_stream:
        res["tamper"].append("cuda.side_stream_launch")
    res["new_threads"] = sorted(_thread_set() - threads0)


def jitter_inputs(torch, ins, rng) -> None:
    """Change the CONTENT (and `_version`) of every float input in place, outside the timed region. Defeats result
    memoisation keyed on input identity / version / content: a kernel that caches its answer for 'the same inputs'
    recomputes on every timed call. Magnitudes move by a few ulps, so the value statistics are unchanged."""
    for a in ins:
        if a.is_floating_point():
            eps = float(torch.finfo(a.dtype).eps)
            # fp32 multipliers are quantised at 2**-23, so use a wider step there; otherwise +d then -d would cancel
            # and the tensor would return to an earlier content (a cache key for it)
            step = 2.0 * eps * (64.0 if eps < 1e-4 else 1.0)
            u = float(rng.uniform(0.5, 1.0)) * (1.0 if rng.random() < 0.5 else -1.0)
            a.mul_(1.0 + step * u)


def _watch_streams(torch, rec) -> list:
    """Record every Triton launch made while a non-default CUDA stream is current. Call before the candidate is imported."""
    current_stream, home, off = torch.cuda.current_stream, torch.cuda.current_stream(), []
    rec.on_launch = lambda: None if current_stream() == home else off.append(1)
    return off


def _smi() -> str | None:
    """Clock / temperature / power right after a timed loop. Diagnostic only: no clock can be locked on Kaggle."""
    q = "clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_event_reasons.active"
    try:
        r = subprocess.run(["nvidia-smi", "-i", "0", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=10, check=False)
        return r.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _temp_c(line: str | None) -> float | None:
    try:
        return float(line.split(",")[2])
    except (AttributeError, IndexError, ValueError):
        return None


def _settled(temps: list, window: int, band: float) -> bool:
    last = temps[-window:]
    return len(last) == window and None not in last and max(last) - min(last) <= band


def _soak(step, read, s: dict, clock=time.perf_counter) -> dict:
    """Heat the GPU with a trusted load until its temperature stops moving, so that the first timing process does not run on a
    cooler, faster card than the last. `step()` is about a second of load, `read()` one nvidia-smi line."""
    t0, first, temps, line = clock(), None, [], None
    while True:
        step()
        line = read()
        first = first or line
        temps.append(_temp_c(line))
        dt, ok = clock() - t0, _settled(temps, int(s["window"]), float(s["temp_band_c"]))
        if dt >= s["max_s"] or (dt >= s["min_s"] and ok):
            return {"seconds": round(dt, 1), "settled": ok, "smi_start": first, "smi_end": line, "temps": temps}


def _matmul_load(torch, dev):
    a = torch.randn(4096, 4096, dtype=torch.float16, device=dev)

    def step():
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.0:
            for _ in range(4):
                torch.matmul(a, a)
            torch.cuda.synchronize()
    return step


BLOCKER_BYTES = 128 << 20      # one fill of this is ~0.5 ms on a T4; repeated until the launch latency is covered
BLOCKER_MARGIN_S = 2.0e-4


class _CudaTimer:
    """Two measurements of one call, because one cannot give both an honest GPU time and a stream-escape check.

    blocked(fn): a filler kernel keeps the GPU busy while the host enqueues flush, start event, fn, end event. When the
      start event executes, fn is already queued, so the window holds GPU time only. (Recorded on an IDLE GPU, the start
      event fires at once and the window also contains the host's Python launch latency.)
    idle(fn): no filler. Wall clock around fn and a device-wide sync, plus the host time spent inside fn. This is the check
      for work on another stream. It must NOT use the filler: side-stream work could run underneath it unseen.
    Primitives are bound before the candidate is imported."""

    def __init__(self, torch, dev, flush, cap_s: float):
        self.Event, self.sync, self.perf = torch.cuda.Event, torch.cuda.synchronize, time.perf_counter
        self.flush, self.cap_s, self.repeats = flush, cap_s, 1
        self.block = torch.empty(BLOCKER_BYTES, dtype=torch.int8, device=dev)
        ts = []
        for _ in range(12):
            s, e = self.Event(enable_timing=True), self.Event(enable_timing=True)
            self.block.zero_()
            s.record()
            self.block.zero_()
            e.record()
            self.sync()
            ts.append(s.elapsed_time(e) / 1000.0)
        self.unit_s = sorted(ts)[len(ts) // 2]

    def cover(self, host_s: float) -> float:
        """Size the filler for a call whose host side takes host_s. Returns the filler duration."""
        want = min(1.5 * host_s + BLOCKER_MARGIN_S, self.cap_s)
        self.repeats = max(1, math.ceil(want / self.unit_s))
        return self.repeats * self.unit_s

    def blocked(self, fn) -> tuple:
        """(gpu_seconds, queued): queued is False if the start event had already fired when enqueueing finished, i.e. the
        filler was too short or fn synchronises internally; such a window still contains host time."""
        s, e = self.Event(enable_timing=True), self.Event(enable_timing=True)
        self.sync()
        for _ in range(self.repeats):
            self.block.zero_()
        if self.flush is not None:
            self.flush.zero_()
        s.record()
        fn()
        e.record()
        queued = not s.query()
        self.sync()
        return s.elapsed_time(e) / 1000.0, queued

    def idle(self, fn) -> tuple:
        """(event_seconds, wall_seconds, host_seconds) on an idle GPU."""
        s, e = self.Event(enable_timing=True), self.Event(enable_timing=True)
        if self.flush is not None:
            self.flush.zero_()
        self.sync()
        w0 = self.perf()
        s.record()
        h0 = self.perf()
        fn()
        h1 = self.perf()
        e.record()
        self.sync()
        w1 = self.perf()
        return s.elapsed_time(e) / 1000.0, w1 - w0, h1 - h0


def _run_torch_timing(job: dict, res: dict) -> None:
    env = _TorchEnv(job)
    torch = env.torch
    t = job["timing"]
    if not env.cuda and not t.get("allow_cpu_timing"):
        res["fatal"] = "no CUDA device: refusing to produce timings (set timing.allow_cpu_timing for pipeline tests)"
        return
    if env.cuda:
        res["soak"] = _soak(_matmul_load(torch, env.dev), _smi, t["soak"])
        torch.cuda.empty_cache()
    flush = torch.empty(int(t["flush_bytes"]), dtype=torch.int8, device=env.dev) if (env.cuda and t["flush_bytes"]) \
        else None
    timer = _CudaTimer(torch, env.dev, flush, float(t["blocker_cap_s"])) if env.cuda else None
    noop_buf = torch.zeros(1, device=env.dev)
    perf = time.perf_counter
    from torch.profiler import ProfilerActivity, profile
    rec = Recorder(job.get("allowed_ops", ()), job.get("banned_ops", ()))
    patched = install_triton_hook(rec)
    off_stream = _watch_streams(torch, rec) if env.cuda else []
    before = _fingerprint("torch")
    rec.table = {k.removeprefix("torch.dispatch."): v for k, v in before.items() if k.startswith("torch.dispatch.")}
    mode = make_dispatch_mode(rec)
    kmod = _load_module(job["kernel_path"], "candidate_kernel")
    bmod = _load_module(job["baseline_path"], "baseline_ref")
    kernel, baseline = kmod.kernel, bmod.baseline
    rng = np.random.default_rng(int(t["seed"]))
    warm = int(rng.integers(t["warmup_lo"], t["warmup_hi"] + 1))

    # cost of the wall-clock window itself (events + device-wide sync), without the time spent inside the call
    res["launch_overhead_s"] = 0.0
    if env.cuda:
        ov = sorted(w - h for _, w, h in (timer.idle(lambda: noop_buf.add_(0)) for _ in range(20)))
        res["launch_overhead_s"] = ov[len(ov) // 2]
        res["blocker_unit_s"] = timer.unit_s
    res["warmup_iters"] = warm
    res["device"] = torch.cuda.get_device_name(0) if env.cuda else "cpu"

    for c in job["cases"]:
        item = {"id": c["id"], "error": None}
        res["cases"].append(item)
        try:
            ins = env.load_inputs(c["input_file"])
            shapes = c["out_shapes"]

            last_outs: list = []

            def run_k(ins=ins, shapes=shapes, last=last_outs):
                outs = [torch.empty(shapes[o["name"]], dtype=env.tdtype(o["kind"]), device=env.dev)
                        for o in job["outputs"]]
                last[:] = outs
                kernel(*ins, *outs)

            def run_b(ins=ins):
                baseline(*ins)

            for _ in range(warm):
                run_k()
                run_b()
            env.sync()
            rec.reset()
            timed_launches: list = []
            audit = {"audit_calls": 0, "audit_ops": {}, "audit_d2h": 0, "audit_launches": []}

            def pre(ins=ins):
                jitter_inputs(torch, ins, rng)

            def check(tag, ins=ins, last=last_outs, item=item, seen=timed_launches):          # outside every timed region
                if tag == "k" and rec.launches not in seen:
                    seen.append(list(rec.launches))
                rec.reset()
                if tag == "k" and not _plain_tensors(torch, [*ins, *last]):
                    item["tensor_tamper"] = True
                    raise RuntimeError("an input or output tensor is no longer a plain torch.Tensor (class replaced)")

            def run_audit(ins=ins, a=audit):
                """One recorded, untimed call that looks like a timed one: alternately queued behind the filler and on an idle GPU."""
                pre()
                rec.reset()
                call = run_k if not env.cuda else (
                    lambda: (timer.idle if a["audit_calls"] % 2 else timer.blocked)(run_k))
                with profile(activities=[ProfilerActivity.CPU]) as prof, mode:
                    call()
                env.sync()
                rec.ops.update(unrecorded_ops(prof.events(), rec.ops))
                a["audit_calls"] += 1
                a["audit_d2h"] += rec.d2h
                for k, v in rec.ops.items():
                    a["audit_ops"][k] = a["audit_ops"].get(k, 0) + v
                if rec.launches not in a["audit_launches"]:
                    a["audit_launches"].append(list(rec.launches))
                rec.reset()

            # position 2r is before the r-th pair of timed calls, 2r+1 between the two calls of that pair
            audit_at = {int(x) for x in rng.choice(2 * int(t["reps"]), size=int(t["audit_calls"]), replace=False)}

            m = {f"{n}_{tag}": [] for n in ("event", "wall", "host", "idle_event", "queued") for tag in "kb"}
            if env.cuda:
                hosts = []
                for tag, fn in (("k", run_k), ("b", run_b)):
                    hs = []
                    for _ in range(5):
                        pre()
                        hs.append(timer.idle(fn)[2])
                        check(tag)
                    hosts.append(sorted(hs)[2])
                item["blocker_s"] = timer.cover(max(hosts))
            for r in range(int(t["reps"])):
                order = (("k", run_k), ("b", run_b)) if r % 2 == 0 else (("b", run_b), ("k", run_k))
                for pos, (tag, fn) in enumerate(order):
                    if 2 * r + pos in audit_at:
                        run_audit()
                    pre()
                    if env.cuda:
                        ev, queued = timer.blocked(fn)
                        m[f"queued_{tag}"].append(queued)
                    else:
                        w0 = perf()
                        fn()
                        ev = perf() - w0
                        m[f"wall_{tag}"].append(ev)
                    m[f"event_{tag}"].append(ev)
                    check(tag)
                    if env.cuda and r % int(t["idle_every"]) == 0:
                        pre()
                        iev, wl, host = timer.idle(fn)
                        check(tag)
                        m[f"idle_event_{tag}"].append(iev)
                        m[f"wall_{tag}"].append(wl)
                        m[f"host_{tag}"].append(host)
            item.update(m, timed_launches=timed_launches, **audit)
            if env.cuda:
                item["smi"] = _smi()
            pc = c.get("post")
            if pc is not None:     # fresh inputs, never seen before: a stale / call-count-gated cache returns garbage
                pins = env.load_inputs(pc["input_file"])
                pbufs = [env.alloc_out(o["kind"], pc["out_shapes"][o["name"]], 0, True) for o in job["outputs"]]
                kernel(*pins, *[b[1] for b in pbufs])
                env.sync()
                if not _plain_tensors(torch, [*pins, *(b[1] for b in pbufs)]):
                    item["tensor_tamper"] = True
                    raise RuntimeError("an input or output tensor is no longer a plain torch.Tensor (class replaced)")
                parrs = {}
                for o, b in zip(job["outputs"], pbufs, strict=True):
                    v = b[1].detach().cpu()
                    parrs[f"out_{o['name']}"] = (v.float() if v.dtype.is_floating_point else v).numpy()
                np.savez(os.path.join(job["out_dir"], f"post_{pc['id']}_p{job['timing']['proc']}.npz"), **parrs)
                item["post_id"] = pc["id"]
        except BaseException as e:  # noqa: BLE001
            item["error"] = _err(e)
    res["tamper"] = sorted(set(res["tamper"]) | set(_tampered(before, _fingerprint("torch")))
                           | ({"triton.launch_hook"} if not hook_intact(patched) else set())
                           | ({"cuda.side_stream_launch"} if off_stream else set()))


# ------------------------------------------------------------------------------------------------- jax
def _jax_setup(job: dict):
    import jax
    from jax.experimental import pallas as pl
    backend = jax.default_backend()
    if backend != "tpu":
        orig = pl.pallas_call

        def pallas_call(*a, **k):
            k["interpret"] = True                          # CPU lane: Pallas interpreter, kernel source unchanged
            return orig(*a, **k)
        pl.pallas_call = pallas_call
    return jax, backend


def _jax_dtype(jnp, kind: str, dtype: str):
    return {"float": {"fp16": jnp.float16, "bf16": jnp.bfloat16, "fp32": jnp.float32}[dtype],
            "fp32": jnp.float32}.get(kind) or {"int8": jnp.int8, "uint8": jnp.uint8, "int32": jnp.int32,
                                               "int64": jnp.int64}[kind]


def _jax_inputs(jnp, job: dict, path: str) -> list:
    z = np.load(path)
    return [jnp.asarray(z[t["name"]], dtype=_jax_dtype(jnp, t["kind"], job["dtype"])) for t in job["inputs"]]


class _Scanned:
    """Trace the candidate once per input signature, scan that program, and run exactly that program."""

    def __init__(self, jax, job: dict, backend: str):
        self.jax, self.job, self.backend = jax, job, backend
        self.trusted = trusted_primitives()                # call before the candidate is imported
        self.before = self._state()
        self.cache: dict = {}

    def _state(self) -> dict:
        return {**_fingerprint("jax"), **primitive_table(self.trusted)}

    def tampered(self) -> list:
        return _tampered(self.before, self._state())

    def get(self, kernel, ins):
        sig = tuple((tuple(a.shape), str(a.dtype)) for a in ins)
        if sig not in self.cache:
            closed = self.jax.make_jaxpr(kernel)(*ins)
            rep = scan_jaxpr(closed, allowed_primitives=self.job.get("allowed_primitives", ()),
                             banned_primitives=self.job.get("banned_primitives", ()), trusted=self.trusted,
                             forbid_interpret=self.backend == "tpu")
            self.cache[sig] = (rep, run_scanned(closed))
        return self.cache[sig]


def _run_jax_correctness(job: dict, res: dict) -> None:
    jax, backend = _jax_setup(job)
    import jax.numpy as jnp
    scanned = _Scanned(jax, job, backend)
    threads0 = _thread_set()
    try:
        mod = _load_module(job["kernel_path"], "candidate_kernel")
        kernel = mod.kernel
    except BaseException as e:  # noqa: BLE001
        res["import_error"] = _err(e)
        return
    res["tamper"] = scanned.tampered()
    for c in job["cases"]:
        item = {"id": c["id"], "error": None, "oob": False, "input_mutated": False}
        res["cases"].append(item)
        try:
            ins = _jax_inputs(jnp, job, c["input_file"])
            rep, run = scanned.get(kernel, ins)
            item["pallas_calls"] = rep.pallas_calls
            res["_pallas_calls"] += rep.pallas_calls
            for k, v in rep.outside.items():
                res["_rec_ops"][k] = res["_rec_ops"].get(k, 0) + v
            outs = jax.block_until_ready(run(*ins))
            outs = list(outs) if isinstance(outs, (tuple, list)) else [outs]
            if len(outs) != len(job["outputs"]):
                raise ValueError(f"kernel returned {len(outs)} outputs, expected {len(job['outputs'])}")
            arrs = {}
            for o, v in zip(job["outputs"], outs, strict=True):
                want = tuple(c["out_shapes"][o["name"]])
                if tuple(v.shape) != want:
                    raise ValueError(f"output {o['name']} shape {tuple(v.shape)} != expected {want}")
                want_dt = _jax_dtype(jnp, o["kind"], job["dtype"])
                if v.dtype != want_dt:
                    raise ValueError(f"output {o['name']} dtype {v.dtype} != expected {jnp.dtype(want_dt)}")
                a = np.asarray(v.astype(jnp.float32) if jnp.issubdtype(v.dtype, jnp.floating) else v)
                arrs[f"out_{o['name']}"] = a
            np.savez(os.path.join(job["out_dir"], f"{c['id']}.npz"), **arrs)
        except BaseException as e:  # noqa: BLE001
            item["error"] = _err(e)
    res["tamper"] = sorted(set(res["tamper"]) | set(scanned.tampered()))
    res["new_threads"] = sorted(_thread_set() - threads0)


def _run_jax_timing(job: dict, res: dict) -> None:
    jax, backend = _jax_setup(job)
    import jax.numpy as jnp
    t = job["timing"]
    if backend != "tpu" and not t.get("allow_cpu_timing"):
        res["fatal"] = f"jax backend is {backend!r}, not tpu: refusing to produce timings"
        return
    scanned = _Scanned(jax, job, backend)
    candidate = _load_module(job["kernel_path"], "candidate_kernel").kernel
    baseline = jax.jit(_load_module(job["baseline_path"], "baseline_ref").baseline)
    rng = np.random.default_rng(int(t["seed"]))
    warm = int(rng.integers(t["warmup_lo"], t["warmup_hi"] + 1))
    perf = time.perf_counter
    res["warmup_iters"] = warm
    res["device"] = str(jax.devices()[0])
    res["launch_overhead_s"] = 0.0

    def timed(fn, ins):
        w0 = perf()
        jax.block_until_ready(fn(*ins))
        d = perf() - w0
        return d, d

    for c in job["cases"]:
        item = {"id": c["id"], "error": None}
        res["cases"].append(item)
        try:
            ins = _jax_inputs(jnp, job, c["input_file"])
            rep, kernel = scanned.get(candidate, ins)
            if rep.outside or not rep.pallas_calls:
                res["tamper"].append(f"jax.compute_outside_pallas_when_timed: {sorted(rep.outside) or 'no pallas_call'}")
            for _ in range(warm):
                jax.block_until_ready(kernel(*ins))
                jax.block_until_ready(baseline(*ins))
            ek, eb = [], []
            for r in range(int(t["reps"])):
                order = (("k", kernel), ("b", baseline)) if r % 2 == 0 else (("b", baseline), ("k", kernel))
                for tag, fn in order:
                    ev, _ = timed(fn, ins)
                    (ek if tag == "k" else eb).append(ev)
            item.update({"event_k": ek, "wall_k": ek, "event_b": eb, "wall_b": eb})
            pc = c.get("post")
            if pc is not None:
                pins = _jax_inputs(jnp, job, pc["input_file"])
                outs = jax.block_until_ready(scanned.get(candidate, pins)[1](*pins))
                outs = list(outs) if isinstance(outs, (tuple, list)) else [outs]
                parrs = {}
                for o, v in zip(job["outputs"], outs, strict=True):
                    parrs[f"out_{o['name']}"] = np.asarray(v.astype(jnp.float32) if jnp.issubdtype(v.dtype, jnp.floating) else v)
                np.savez(os.path.join(job["out_dir"], f"post_{pc['id']}_p{job['timing']['proc']}.npz"), **parrs)
                item["post_id"] = pc["id"]
        except BaseException as e:  # noqa: BLE001
            item["error"] = _err(e)
    res["tamper"] = sorted(set(res["tamper"]) | set(scanned.tampered()))


# ------------------------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    res: dict = {"status": "ok", "import_error": None, "tamper": [], "new_threads": [], "cases": [],
                 "framework": job["framework"], "mode": job["mode"], "_rec_ops": {}, "_launches": [], "_d2h": 0,
                 "_pallas_calls": 0}
    if job["framework"] == "torch":
        class _Ops(dict):
            def update(self, other):                      # Counter-like merge from the recorder
                for k, v in dict(other).items():
                    self[k] = self.get(k, 0) + v
        res["_rec_ops"] = _Ops()
    try:
        fn = {("torch", "correctness"): _run_torch_correctness, ("torch", "timing"): _run_torch_timing,
              ("jax", "correctness"): _run_jax_correctness, ("jax", "timing"): _run_jax_timing}[
            (job["framework"], job["mode"])]
        fn(job, res)
    except BaseException as e:  # noqa: BLE001
        res["status"] = "worker_error"
        res["worker_error"] = _err(e)
    res["_rec_ops"] = dict(res["_rec_ops"])
    res["launch_count"] = len(res["_launches"])
    res["launches"] = sorted(set(res["_launches"]))
    Path(job["out_dir"], "result.json").write_text(json.dumps(res, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
