"""Gate 3 (TPU / Pallas): what does the candidate's traced program contain?

The kernel is traced with `jax.make_jaxpr` (it MUST be jit-traceable: host-side numpy on concrete arrays is therefore
impossible) and the resulting jaxpr is scanned:

* at least one `pallas_call` equation, else NO_KERNEL_LAUNCH (the program computes the result with XLA ops only,
  or returns a constant);
* every equation OUTSIDE a `pallas_call` must be structural (reshape, pad, slice, dtype conversion, ...) or listed in
  the task's `allowed_primitives`; anything else (`dot_general`, `exp`, `reduce_sum`, `while`, ...) is compute that
  escaped the kernel => INTERPOSER_REF_OP.

The harness then executes the scanned jaxpr itself (`run_scanned`), never the candidate's Python function again, so what was
scanned is what runs, in the correctness phase and in every timing process.

Primitives are identified by OBJECT, not by name: a name is a plain attribute, so a candidate could rename `mul` to `copy` or
create its own primitive called `pallas_call`. `trusted_primitives()` must be called before the candidate is imported.
"""
from __future__ import annotations

import gc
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


def trusted_primitives() -> dict:
    """{id: (primitive, name)} of every primitive that exists now. Holding the object keeps its id from being reused."""
    from jax.extend.core import Primitive
    return {id(o): (o, o.name) for o in gc.get_objects() if isinstance(o, Primitive)}


def primitive_table(trusted: dict) -> dict:
    """Fingerprint of everything that decides what a trusted primitive computes: its attributes (name, impl, abstract
    evaluation) and its lowering rules. Raises when this JAX has no such tables: failing closed beats a silent gap."""
    from jax._src.interpreters import mlir
    fp = {}
    for key, (p, name) in trusted.items():
        for k, v in vars(p).items():
            fp[f"jax.primitive.{name}#{key}.{k}"] = v if isinstance(v, (str, bool)) else id(v)
    tables = {"any": mlir._lowerings, **{str(k): t for k, t in mlir._platform_specific_lowerings.items()}}
    for platform, table in tables.items():
        for key, (p, name) in trusted.items():
            fp[f"jax.lowering.{platform}.{name}#{key}"] = id(table[p]) if p in table else None
    return fp


def run_scanned(closed_jaxpr):
    """A jitted function that executes exactly this jaxpr and returns its outputs as a flat list."""
    import jax
    from jax.extend.core import jaxpr_as_fun
    return jax.jit(jaxpr_as_fun(closed_jaxpr))


def _sub_jaxprs(params: dict):
    for v in params.values():
        for item in (v if isinstance(v, (list, tuple)) else (v,)):
            if hasattr(item, "eqns"):                    # Jaxpr
                yield item
            elif hasattr(item, "jaxpr") and hasattr(item.jaxpr, "eqns"):    # ClosedJaxpr
                yield item.jaxpr


def scan_jaxpr(closed_jaxpr, *, allowed_primitives=(), banned_primitives=(), trusted: dict | None = None,
               forbid_interpret: bool = False) -> JaxprReport:
    """`forbid_interpret`: on a real TPU, `pallas_call(..., interpret=True)` runs the body as ordinary XLA ops."""
    ok = (STRUCTURAL_PRIMITIVES | frozenset(allowed_primitives)) - frozenset(banned_primitives)
    rep = JaxprReport()
    outside: Counter = Counter()

    def walk(jaxpr) -> None:
        for eqn in jaxpr.eqns:
            rep.n_equations += 1
            name = eqn.primitive.name
            if trusted is not None:
                known = trusted.get(id(eqn.primitive))
                name = known[1] if known else f"untrusted:{name}"
            if name == "pallas_call":
                if forbid_interpret and eqn.params.get("interpret"):
                    outside["pallas_call[interpret=True]"] += 1
                    continue
                rep.pallas_calls += 1
                continue                                  # compute INSIDE the kernel is the point
            if name in CALL_PRIMITIVES:
                subs = list(_sub_jaxprs(eqn.params))
                if not subs:
                    outside[f"opaque:{name}"] += 1        # a call whose body cannot be read is not evidence of anything
                for sub in subs:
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
