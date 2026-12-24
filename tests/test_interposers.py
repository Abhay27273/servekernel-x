import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")

import jax.numpy as jnp
from jax.experimental import pallas as pl

from servekernel.verify.interposer_jax import scan_jaxpr
from servekernel.verify.interposer_torch import BENIGN_ATEN, Recorder, make_dispatch_mode


def _copy(x_ref, o_ref):
    o_ref[...] = x_ref[...] * 2.0


def _pallas(x):
    return pl.pallas_call(_copy, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype), interpret=True)(x)


X = jnp.ones((8, 128), jnp.float32)


def test_pure_pallas_program_is_clean():
    rep = scan_jaxpr(jax.make_jaxpr(_pallas)(X))
    assert rep.pallas_calls == 1 and rep.outside == {}


def test_structural_glue_outside_the_kernel_is_allowed():
    def f(x):
        y = jnp.pad(x, [(0, 8), (0, 0)])
        return _pallas(y).reshape(2, 8, 128)[0, :8].astype(jnp.bfloat16)
    rep = scan_jaxpr(jax.make_jaxpr(f)(X))
    assert rep.pallas_calls == 1 and rep.outside == {}


def test_arithmetic_outside_the_kernel_is_reported_even_inside_jit_and_control_flow():
    def f(x):
        z = jax.jit(lambda a: jnp.exp(a) + 1.0)(_pallas(x))
        return jax.lax.fori_loop(0, 3, lambda i, c: c * 1.5, z)
    rep = scan_jaxpr(jax.make_jaxpr(f)(X))
    assert rep.pallas_calls == 1
    assert {"exp", "add", "mul"} <= set(rep.outside) or {"exp", "add"} <= set(rep.outside)
    assert any(k in rep.outside for k in ("while", "scan"))


def test_no_pallas_call_is_visible():
    rep = scan_jaxpr(jax.make_jaxpr(lambda x: jnp.sum(x, axis=-1))(X))
    assert rep.pallas_calls == 0 and "reduce_sum" in rep.outside


def test_allowed_primitives_extend_the_whitelist():
    f = lambda x: _pallas(jnp.sort(x, axis=-1))
    assert "sort" in scan_jaxpr(jax.make_jaxpr(f)(X)).outside
    assert scan_jaxpr(jax.make_jaxpr(f)(X), allowed_primitives=["sort"]).outside == {}


def test_torch_recorder_separates_benign_ops_from_compute():
    rec = Recorder()
    x = torch.randn(4, 4)
    with make_dispatch_mode(rec):
        y = torch.empty_like(x)
        y.copy_(x.view(16).view(4, 4))
        z = torch.add(x, 1.0)
    rep = rec.report()
    assert "aten::add" in rep.ref_ops and "aten::empty_like" not in rep.ref_ops and z.shape == y.shape
    assert "aten::copy_" in BENIGN_ATEN


def test_torch_allowed_and_banned_ops_are_honoured():
    x = torch.randn(4)
    rec = Recorder(allowed_ops=["aten::sort"], banned_ops=["aten::clone"])
    with make_dispatch_mode(rec):
        torch.sort(x)
        x.clone()
    ref = rec.report().ref_ops
    assert "aten::sort" not in ref and "aten::clone" in ref


def test_plain_tensor_check_detects_a_reclassed_tensor_without_dispatching():
    import torch

    from servekernel.verify.worker import _plain_tensors
    hits = []
    cls = type("Lazy", (torch.Tensor,), {"__torch_function__": classmethod(lambda c, f, t, a=(), k=None: hits.append(f) or f(*a, **(k or {})))})
    a, b = torch.zeros(3), torch.zeros(3)
    assert _plain_tensors(torch, [a, b])
    b.__class__ = cls
    assert not _plain_tensors(torch, [a, b])
    assert not hits                                       # the check itself never triggered the deferred hook
    assert _plain_tensors(torch, [])


def test_primitives_are_identified_by_object_not_by_name():
    import jax

    from servekernel.verify.interposer_jax import primitive_table, trusted_primitives
    trusted = trusted_primitives()
    before = primitive_table(trusted)
    f = lambda x: x * 2.0
    old = jax.lax.mul_p.name
    try:
        jax.lax.mul_p.name = "copy"
        assert scan_jaxpr(jax.make_jaxpr(f)(X)).outside == {}         # what the name-only scan used to see
        assert "mul" in scan_jaxpr(jax.make_jaxpr(f)(X), trusted=trusted).outside
        assert primitive_table(trusted) != before
    finally:
        jax.lax.mul_p.name = old
    assert primitive_table(trusted) == before


def test_interpret_mode_does_not_count_as_a_pallas_kernel_on_a_tpu():
    import jax
    from jax.experimental import pallas as pl

    def body(a, o):
        o[...] = a[...] * 2.0

    def f(x):
        return pl.pallas_call(body, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype), interpret=True)(x)

    closed = jax.make_jaxpr(f)(X)
    assert scan_jaxpr(closed).pallas_calls == 1
    rep = scan_jaxpr(closed, forbid_interpret=True)
    assert rep.pallas_calls == 0 and rep.outside
