import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

EPS = 1e-6


def _body(x_ref, r_ref, w_ref, o_ref, ro_ref):
    h = x_ref[...].astype(jnp.float32) + r_ref[...].astype(jnp.float32)
    ro_ref[...] = h
    o_ref[...] = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + EPS) * w_ref[...].astype(jnp.float32)


def kernel(x, residual, weight):
    T, H = x.shape
    full = pl.BlockSpec((T, H), lambda: (0, 0))
    return pl.pallas_call(_body, in_specs=[full, full, pl.BlockSpec((1, H), lambda: (0, 0))], out_specs=[full, full],
                          out_shape=[jax.ShapeDtypeStruct((T, H), jnp.float32)] * 2)(x, residual, weight.reshape(1, H))
