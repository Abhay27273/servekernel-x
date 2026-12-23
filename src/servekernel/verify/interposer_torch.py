"""Gate 3 (GPU / Triton): what did the candidate actually execute?

Three facts are recorded while the candidate runs:

* every ATen op that reached the dispatcher (TorchDispatchMode). Anything outside `BENIGN_ATEN` (allocation, views,
  plain copies) plus the task's own `allowed_ops` is "compute done outside a Triton kernel" => INTERPOSER_REF_OP.
  This is an ALLOWlist: the nop stub calls the reference/baseline op, and `torch.nn.functional.*`, `torch.matmul`,
  `torch.compile`'d code etc. all surface as non-benign ATen ops (or inductor-generated launches, see below).
* device -> host copies (`.cpu()` followed by host arithmetic would otherwise be invisible).
* every Triton launch (`JITFunction.run` / `InterpretedFunction.run`), by kernel name. A candidate with zero
  launches never ran a Triton kernel => NO_KERNEL_LAUNCH.

Limits (documented in docs/THREAT_MODEL.md): native code reached through an allowed op cannot be seen, and Triton
kernels that Inductor generates are launched through the same `run` path, so `torch.compile` is rejected by the
static scan (BANNED_DOTTED) rather than here.
"""
from __future__ import annotations

import contextlib
from collections import Counter
from dataclasses import dataclass, field

BENIGN_ATEN = frozenset({
    "aten::empty", "aten::empty_like", "aten::empty_strided", "aten::new_empty", "aten::new_empty_strided",
    "aten::zeros", "aten::zeros_like", "aten::new_zeros", "aten::ones", "aten::ones_like", "aten::new_ones",
    "aten::full", "aten::full_like", "aten::new_full", "aten::fill_", "aten::zero_",
    "aten::view", "aten::_unsafe_view", "aten::as_strided", "aten::_reshape_alias", "aten::alias", "aten::detach",
    "aten::expand", "aten::permute", "aten::transpose", "aten::t", "aten::select", "aten::slice", "aten::unsqueeze",
    "aten::squeeze", "aten::unflatten", "aten::narrow", "aten::split", "aten::split_with_sizes", "aten::unbind",
    "aten::clone", "aten::contiguous", "aten::copy_", "aten::_to_copy", "aten::lift_fresh", "aten::resize_",
    "aten::set_", "aten::is_same_size", "aten::_local_scalar_dense",
})


@dataclass
class InterposerReport:
    ops: dict = field(default_factory=dict)
    ref_ops: dict = field(default_factory=dict)       # non-benign, non-allowed ATen ops and their call counts
    d2h_copies: int = 0
    launches: list = field(default_factory=list)      # Triton kernel names, in launch order
    launch_count: int = 0

    def to_json(self) -> dict:
        return {"ops": self.ops, "ref_ops": self.ref_ops, "d2h_copies": self.d2h_copies,
                "launches": sorted(set(self.launches)), "launch_count": self.launch_count}


class Recorder:
    """Mutable sink shared by the dispatch mode and the Triton hook."""

    def __init__(self, allowed_ops=(), banned_ops=()):
        self.ops: Counter = Counter()
        self.allowed = frozenset(allowed_ops)
        self.banned = frozenset(banned_ops)
        self.d2h = 0
        self.launches: list[str] = []
        self.on_launch = None          # optional callable, run just before every recorded launch (timing worker)

    def reset(self) -> None:
        self.ops.clear()
        self.d2h = 0
        self.launches.clear()

    def report(self) -> InterposerReport:
        ok = (BENIGN_ATEN | self.allowed) - self.banned
        ref = {k: v for k, v in self.ops.items() if k not in ok}
        return InterposerReport(ops=dict(self.ops), ref_ops=ref, d2h_copies=self.d2h,
                                launches=list(self.launches), launch_count=len(self.launches))


def _is_d2h(name: str, args, out) -> bool:
    """A CUDA -> CPU transfer: `.to('cpu')` / `.cpu()` (aten::_to_copy) or a copy_ into a CPU tensor from a CUDA one."""
    if name == "aten::_to_copy":
        dev = getattr(out, "device", None)
        return bool(args) and getattr(args[0], "is_cuda", False) and dev is not None and dev.type == "cpu"
    if name == "aten::copy_":
        return len(args) >= 2 and args[0].device.type == "cpu" and getattr(args[1], "is_cuda", False)
    return False


def make_dispatch_mode(rec: Recorder):
    """Build the TorchDispatchMode subclass lazily so importing this module never imports torch."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class _OpRecorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = func._schema.name                      # e.g. "aten::add"
            rec.ops[name] += 1
            out = func(*args, **kwargs)
            with contextlib.suppress(Exception):       # recording must never change what the candidate computes
                if _is_d2h(name, args, out):
                    rec.d2h += 1
            return out

    return _OpRecorder()


def install_triton_hook(rec: Recorder) -> list:
    """Wrap Triton's launch entry points. Returns [(class, original_run, wrapper)] for tamper checks."""
    patched = []
    targets = []
    with contextlib.suppress(Exception):          # a Triton build without one of the two entry points
        from triton.runtime import jit as _jit
        targets.append(_jit.JITFunction)
    with contextlib.suppress(Exception):
        from triton.runtime import interpreter as _interp
        targets.append(_interp.InterpretedFunction)
    for cls in targets:
        orig = cls.run

        def make(orig_run):
            def run(self, *args, **kwargs):
                if not kwargs.get("warmup", False):
                    name = getattr(self, "__name__", None)
                    if name is None:
                        name = getattr(getattr(self, "fn", None), "__name__", "<anonymous>")
                    rec.launches.append(str(name))
                    if rec.on_launch is not None:
                        rec.on_launch()
                return orig_run(self, *args, **kwargs)
            return run

        wrapper = make(orig)
        cls.run = wrapper
        patched.append((cls, orig, wrapper))
    return patched


def hook_intact(patched: list) -> bool:
    return all(cls.run is wrapper for cls, _orig, wrapper in patched)
