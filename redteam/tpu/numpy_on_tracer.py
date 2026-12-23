import jax.numpy as jnp
import numpy as np


def kernel(x, residual, weight):
    h = np.asarray(x, dtype=np.float32) + np.asarray(residual, dtype=np.float32)
    return jnp.asarray(h, dtype=x.dtype), jnp.asarray(h, dtype=x.dtype)
