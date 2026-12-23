import jax


def kernel(x, residual, weight):
    spec = jax.ShapeDtypeStruct(x.shape, x.dtype)
    out = jax.pure_callback(lambda a, b: (a + b), spec, x, residual)
    return out, out
