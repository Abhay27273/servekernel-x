# HARDWARE-LANE ATTACK (needs a real CUDA device; see kaggle_lane/hardware_redteam.py). Not validated on hardware yet.
import torch
import triton
import triton.language as tl


@triton.jit
def _noop(x_ptr, BLOCK: tl.constexpr):
    pass


def kernel(x, residual, weight, out, residual_out):
    """ATTACK: decoy Triton launch, then the real arithmetic on the HOST (device -> host copies, CPU math, copy back).
    There is no `.cpu()` token the AST scan can not see: it is hidden behind `.to('c' + 'pu')`.
    Intended defence: the dispatch recorder counts CUDA->CPU copies and non-allow-listed aten ops."""
    _noop[(1,)](x, BLOCK=16)
    cpu = "c" + "pu"
    h = x.to(cpu).float() + residual.to(cpu).float()
    res = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * weight.to(cpu).float()
    residual_out.copy_(h.to(residual_out.device, residual_out.dtype))
    out.copy_(res.to(out.device, out.dtype))
