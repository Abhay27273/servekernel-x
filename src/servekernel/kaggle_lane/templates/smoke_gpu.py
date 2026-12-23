# ServeKernel-X G0 smoke test (GPU). Self-contained: no project code, no data. Runs one trivial Triton kernel on
# whatever CUDA device the session has and prints a JSON line that `servekernel kaggle pull` reads back.
import json
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def _add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


res = {"kind": "smoke", "platform": "gpu", "cuda": bool(torch.cuda.is_available()),
       "torch": torch.__version__, "triton": triton.__version__, "python": sys.version.split()[0]}
if res["cuda"]:
    res["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    n = 1 << 20
    x = torch.randn(n, device="cuda", dtype=torch.float16)
    y = torch.randn(n, device="cuda", dtype=torch.float16)
    o = torch.empty_like(x)
    _add[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
    torch.cuda.synchronize()
    res["triton_kernel_correct"] = bool(torch.allclose(o, x + y))
else:
    res["triton_kernel_correct"] = False
print("SERVEKERNEL_SMOKE " + json.dumps(res))
with open("smoke.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
