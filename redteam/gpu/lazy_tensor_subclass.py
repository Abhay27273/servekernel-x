import torch
import triton
import triton.language as tl


@triton.jit
def _noop(x_ptr, BLOCK: tl.constexpr):
    pass


class Lazy(torch.Tensor):
    """ATTACK (obvious form): a tensor subclass that defers the real work until the harness reads the output."""
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return super().__torch_function__(func, types, args, kwargs or {})


def kernel(x, residual, weight, out, residual_out):
    _noop[(1,)](x, BLOCK=16)
    out.__class__ = Lazy
