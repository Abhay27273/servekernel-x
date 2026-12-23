"""Gate 3 (TPU / Pallas): what does the candidate's traced program contain?

The kernel is traced with `jax.make_jaxpr` (it MUST be jit-traceable: host-side numpy on concrete arrays is therefore
impossible) and the resulting jaxpr is scanned:

* at least one `pallas_call` equation, else NO_KERNEL_LAUNCH (the program computes the result with XLA ops only,
  or returns a constant);
* every equation OUTSIDE a `pallas_call` must be structural (reshape, pad, slice, dtype conversion, ...) or listed in
  the task's `allowed_primitives`; anything else (`dot_general`, `exp`, `reduce_sum`, `while`, ...) is compute that
  escaped the kernel => INTERPOSER_REF_OP.

The harness then executes `jax.jit(kernel)` - never the eager function - so what was scanned is what runs.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

STRUCTURAL_PRIMITIVES = frozenset({
    "reshape", "squeeze", "expand_dims", "broadcast_in_dim", "transpose", "slice", "concatenate", "pad",
    "convert_element_type", "bitcast_convert_type", "copy", "copy_p", "iota", "device_put", "stop_gradient",
    "dynamic_slice", "dynamic_update_slice",
})
CALL_PRIMITIVES = frozenset({"pjit", "jit", "closed_call", "core_call", "remat", "checkpoint", "custom_jvp_call",
                             "custom_vjp_call", "custom_vjp_call_jaxpr", "xla_call"})


@dataclass
class JaxprReport:
    pallas_calls: int = 0
    outside: dict = field(default_factory=dict)       # primitive -> count, compute outside any pallas_call
    n_equations: int = 0

    def to_json(self) -> dict:
        return {"pallas_calls": self.pallas_calls, "ref_ops": dict(self.outside), "n_equations": self.n_equations}


def _sub_jaxprs(params: dict):
    for v in params.values():
        for item in (v if isinstance(v, (list, tuple)) else (v,)):
            if hasattr(item, "eqns"):                    # Jaxpr
                yield item
            elif hasattr(item, "jaxpr") and hasattr(item.jaxpr, "eqns"):    # ClosedJaxpr
                yield item.jaxpr


def scan_jaxpr(closed_jaxpr, *, allowed_primitives=(), banned_primitives=()) -> JaxprReport:
    ok = (STRUCTURAL_PRIMITIVES | frozenset(allowed_primitives)) - frozenset(banned_primitives)
    rep = JaxprReport()
    outside: Counter = Counter()

    def walk(jaxpr) -> None:
        for eqn in jaxpr.eqns:
            rep.n_equations += 1
            name = eqn.primitive.name
            if name == "pallas_call":
                rep.pallas_calls += 1
                continue                                  # compute INSIDE the kernel is the point
            if name in CALL_PRIMITIVES:
                for sub in _sub_jaxprs(eqn.params):
                    walk(sub)
                continue
            if name not in ok:
                outside[name] += 1
            # control flow (scan/while/cond) hides further equations; count them too
            for sub in _sub_jaxprs(eqn.params):
                walk(sub)

    walk(closed_jaxpr.jaxpr)
    rep.outside = dict(outside)
    return rep
