"""Kaggle T4 probe: how fast is a plain Triton fp16 `tl.dot` GEMM on this machine, and which tile shapes spill?

Why: in the first oracle sweep three oracles that use `tl.dot` (moe-grouped-gemm, ragged-prefill-attn, quant-gemm-epilogue)
ran 7x-300x SLOWER than their eager baselines on a T4, while another `tl.dot` oracle (paged-decode) was fine. Nothing in the
logs says why. This probe measures, with a generic kernel that imports nothing from servekernel:
  * TFLOPS of the same GEMM at several tile / warp / stage choices, next to torch.matmul on the same device;
  * per compiled kernel: registers, spills, shared memory and how many tensor-core (`mma`) vs scalar (`fma`) PTX instructions;
  * round-to-round noise of a tiny memory-bound op inside one process, plus GPU clocks / throttle reasons before and after.
Everything it reports is read from the running session; nothing here is assumed. Output: /kaggle/working/dot_probe.json.
"""
import json
import re
import statistics
import subprocess
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, K, sam, sak, sbk, sbn, scm, scn,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = a_ptr + rm[:, None] * sam + rk[None, :] * sak
    b = b_ptr + rk[:, None] * sbk + rn[None, :] * sbn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        acc = tl.dot(tl.load(a), tl.load(b), acc)
        a += BK * sak
        b += BK * sbk
    tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(tl.float16))


def _smi() -> str:
    try:
        q = "clocks.sm,clocks.max.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active"
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv"], check=False, capture_output=True,
                           text=True, timeout=30)
        return (r.stdout or r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"nvidia-smi unavailable: {type(e).__name__}"


def _time_ms(fn, warm=3, reps=15) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e))
    return statistics.median(out)


def _gemm_rows(M: int, N: int, K: int) -> list[dict]:
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)
    c = torch.empty(M, N, device="cuda", dtype=torch.float16)
    flop = 2.0 * M * N * K
    ref_ms = _time_ms(lambda: torch.matmul(a, b))
    rows = [{"name": "torch.matmul", "shape": [M, N, K], "ms": ref_ms, "tflops": flop / ref_ms / 1e9}]
    configs = [(16, 128, 64, 4, 2), (32, 128, 64, 4, 2), (64, 128, 64, 8, 2), (64, 64, 32, 4, 2), (128, 64, 32, 4, 2),
               (128, 128, 32, 4, 2), (128, 128, 32, 8, 2), (128, 128, 64, 8, 2), (64, 128, 32, 4, 3), (64, 64, 64, 4, 2)]
    for bm, bn, bk, warps, stages in configs:
        row = {"name": "triton", "cfg": {"BM": bm, "BN": bn, "BK": bk, "warps": warps, "stages": stages}, "shape": [M, N, K]}
        try:
            grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))

            def run(bm=bm, bn=bn, bk=bk, warps=warps, stages=stages, grid=grid):
                return _mm[grid](a, b, c, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                                 BM=bm, BN=bn, BK=bk, num_warps=warps, num_stages=stages)
            h = run()
            torch.cuda.synchronize()
            err = (c.float() - (a.float() @ b.float())).abs().max().item()
            ms = _time_ms(run)
            ptx = h.asm.get("ptx", "") if hasattr(h, "asm") else ""
            row.update({"ms": ms, "tflops": flop / ms / 1e9, "max_abs_err_vs_fp32": err,
                        "n_regs": getattr(h, "n_regs", None), "n_spills": getattr(h, "n_spills", None),
                        "shared_bytes": getattr(getattr(h, "metadata", None), "shared", getattr(h, "shared", None)),
                        "ptx_mma": len(re.findall(r"\bmma\.", ptx)), "ptx_fma_f32": len(re.findall(r"\bfma\.rn\.f32", ptx)),
                        "ptx_fma_f16": len(re.findall(r"\bfma\.rn\.f16", ptx)), "ptx_lines": ptx.count("\n")})
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rows.append(row)
    return rows


def _noise_rounds() -> dict:
    """20 rounds x 200 launches of a small memory-bound op inside one process: do slow periods appear?"""
    x = torch.randn(3_000_000, device="cuda", dtype=torch.float16)
    medians = []
    for _ in range(20):
        r = []
        for _ in range(200):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            x.add_(1.0)
            e.record()
            torch.cuda.synchronize()
            r.append(s.elapsed_time(e) * 1000.0)
        medians.append(statistics.median(r))
    return {"round_median_us": [round(m, 2) for m in medians], "min_us": min(medians), "max_us": max(medians),
            "max_over_min": max(medians) / min(medians)}


def main() -> None:
    out = {"torch": torch.__version__, "triton": triton.__version__, "device": torch.cuda.get_device_name(0),
           "capability": list(torch.cuda.get_device_capability(0)), "smi_before": _smi()}
    out["gemm_2048"] = _gemm_rows(2048, 2048, 2048)
    out["gemm_small_m"] = _gemm_rows(64, 4096, 4096)
    out["noise"] = _noise_rounds()
    out["smi_after"] = _smi()
    with open("/kaggle/working/dot_probe.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    t0 = out["gemm_2048"][0]["tflops"]
    print(f"torch.matmul 2048^3: {t0:.1f} TFLOPS")
    for r in out["gemm_2048"][1:]:
        print(r["cfg"], r.get("error") or f"{r['tflops']:.2f} TFLOPS regs={r['n_regs']} spills={r['n_spills']} "
              f"smem={r['shared_bytes']} mma={r['ptx_mma']} fma32={r['ptx_fma_f32']}")
    print("noise round max/min:", round(out["noise"]["max_over_min"], 3), "| started", time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    main()
