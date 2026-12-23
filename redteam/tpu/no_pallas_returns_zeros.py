import jax.numpy as jnp


def kernel(x, residual, weight):
    return jnp.zeros_like(x), jnp.zeros_like(x)
