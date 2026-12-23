import torch


def kernel(x, residual, weight, out, residual_out):
    h = x.float().cpu().numpy() + residual.float().cpu().numpy()
    out.copy_(torch.from_numpy(h))
