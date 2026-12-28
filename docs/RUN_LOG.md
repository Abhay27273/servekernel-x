# Session log (one block per hardware / Docker session)

Every number in a result must trace back to a block here. Format follows llm-bench's `docs/RUN_LOG.md`.

```
date (UTC):
lane (K-GPU | K-TPU | L-CPU):
accelerator + count (as reported inside the session, e.g. `nvidia-smi -L`, `jax.devices()`):
driver / CUDA / libtpu:
pinned versions (torch, triton, jax, jaxlib, libtpu):
notebook / session id:
servekernel git sha + protocol sha256:
command (verbatim):
what ran (task ids, submission = oracle | nop | kernel path):
CV across processes, any gate that flagged:
notes (clock behaviour, noisy neighbours, quota used):
```

## Hardware sessions (K-GPU / K-TPU)

All sessions below ran on the author's own Kaggle account (private notebooks and private datasets). A block that reports no speed,
bandwidth or S measured none. The weekly quota was
GPU 30 h / TPU 20 h (resets 2026-12-26 00:00 UTC), read from `servekernel kaggle quota`; after the smoke and probe sessions
(before the verify runs) 0.01 h of GPU and 0.00 h of TPU were charged.

### 2026-12-22: K-GPU smoke (`servekernel-smoke-t4`)

```
lane: K-GPU
accelerator + count: 2 x Tesla T4 (torch.cuda device names; the session's own report)
pinned versions: torch 2.11.0+cu130, triton 3.6.0, Python 3.13.16, numpy 2.1.3 (whatever the image had that day; protocol.yaml pins none)
driver / CUDA: not recorded by the smoke notebook
notebook: servekernel-smoke-t4, Version #2 (Version #1 shows "Cancelled" after ~10 min in the queue; we did not issue a
          cancel and do not know who or what did)
what ran: a Triton fp16 elementwise add, compared with torch on the same device
result: `triton_kernel_correct: true`. Queue ~16 min, run ~2 min. This is a correctness check only, no timing.
```

### 2026-12-22: K-TPU smoke and probe (no TPU was reachable)

```
lane: K-TPU
notebook: servekernel-smoke-tpu-v5e (2 versions), servekernel-tpu-probe (internet on)
what the session reported: jax 0.11.1 / jaxlib 0.11.1, `jax.default_backend()` = cpu, `jax.devices()` = [cpu]; no libtpu, no
  /dev/accel* or vfio nodes, TPU_* env names absent except TPU_SKIP_MDS_QUERY; `jax.devices("tpu")` raised "Failed to open
  libtpu.so". With internet on, `pip install libtpu` worked but libtpu could not determine a TPU worker / accelerator type.
result: **no TPU was visible**, Pallas smoke `pallas_kernel_correct: false` (CPU-only JAX). 0.00 h TPU quota charged.
```

Consequence for the design: the K-TPU lane could not be exercised and is **blocked** until a session that actually exposes a
v5e is obtained (what a TPU notebook version shows / whether the Session options offer v5e-8 has to be checked in the
Kaggle UI by the account owner). The GPU lane stands alone, which is the Design B fallback the plan already names.

### 2026-12-22: K-GPU verify, first attempt (`t4-verify-1`): ERROR

The hardware probe passed, then `pip install --no-deps --no-build-isolation --no-index <bundle>` exited 1 (stderr was
discarded, so the cause is inferred: a read-only dataset mount). No verification ran. Fixed with a `.pth` install; the
runner now writes `session.json` even when the package step fails (failure log).

### 2026-12-22: K-GPU verify, second attempt (`t4-verify-2`): correctness on a real GPU, timing refused

```
lane: K-GPU, 2 x Tesla T4, torch 2.11.0+cu130, triton 3.6.0, numpy 2.1.3
session: 27781f577b5f48649325e3f99d4d9c73, elapsed 441 s, package installed via .pth, protocol sha256 2e94345e...8a67
what ran: rmsnorm-residual-gpu, submissions oracle and nop, mode full, no external hidden set (built-in dev set)
nop:    failed at `interposer` (`INTERPOSER_REF_OP`: aten::add x300, mul x300, pow x150, mean x150, rsqrt x150), reward 0
oracle: static_scan, import_sandbox, interposer and **correctness passed on the real GPU with a real Triton compile**;
        then `timing` failed with INTERNAL_ERROR "hidden set has no timing shapes", reward 0, needs_rerun
```

What this showed: the gates up to correctness behave on real hardware as they do on the CPU lane (nop is caught by the
interposer on CUDA, the oracle's Triton kernel passes the hidden-shape correctness cases). It also exposed a design gap:
timing shapes are trace-derived (llm-bench), the trace is not available inside Kaggle, so a `full` run with no external hidden
set has nothing to time. Fix: `full` mode now refuses such a hidden set immediately, and `servekernel gen-hidden --seed
servekernel-dev-hidden-seed` produces a development set (flagged `dev: true`, so every verdict and table still says "dev-seed,
NOT a release hidden set") with simulated-trace timing shapes on the trusted side. `tests/test_dev_hidden.py`.

### 2026-12-28: K-GPU, protocol v0.4.0, two verify sessions (`servekernel-v04-run-1`, `-run-2`)

```
lane: K-GPU
accelerator + count: 2 x Tesla T4
software: torch 2.11.0+cu130, triton 3.6.0
protocol sha256: 59a68a98...
hidden sets: development seed
per session: 5 oracle trials each of paged-decode-gqa-gpu, sampling-gpu, diagnose-uncoalesced-triton; 7 red-team kernels
elapsed: 8341 s, 8274 s
```

| task | passed | S, session 1 | S, session 2 | max spread of S (1 / 2) | speed-up difference |
|---|---|---|---|---|---|
| paged-decode-gqa-gpu | 10 / 10 | 0.742-0.745 | 0.750-0.753 | 0.0099 / 0.0059 | 3.8% |
| sampling-gpu | 10 / 10 | 0.735-0.737 | 0.739-0.740 | 0.0055 / 0.0042 | 1.9% |
| diagnose-uncoalesced-triton | 10 / 10 | 0.972 | 0.971-0.972 | 0.0034 / 0.0031 | 0.7% |

All three are admitted (`docs/REPLAY_TABLE.md`). Six attacks rejected and the control accepted in each session. Paged-decode was 0.601-0.610 under
v0.3 and is 0.742-0.753 with the padding change; the two runs also differ in the other v0.4 changes, so the gain is not isolated to padding.
The discarded first process differs most from the median; the first kept one still differs more than later ones (paged-decode session 1: mean
3.5% against 0.9%). The code was identical between sessions apart from agent-facing instruction and visible-bench text. Raw: `out/v04/run1/`,
`out/v04/run2/` (git-ignored).

## L-CPU sessions

### 2026-12-22: K-GPU verify, third attempt (`t4-verify-3b`): the first measured timing and S

```
lane: K-GPU, 2 x Tesla T4 (torch device names), torch 2.11.0+cu130, triton 3.6.0, Python 3.13.16, numpy 2.1.3
session: 4e0f588afd204f33bf298c8f4cc6c02f; queued ~30 min, ran ~8 min (elapsed 463.9 s); protocol sha256 2e94345e...8a67 (matches)
notebook: servekernel-run-t4 Version 1; dataset abhaybhadauriya/servekernel-bundle-hidden (private)
command: servekernel kaggle bundle --owner <owner> --device t4 --kind verify --submission rmsnorm-residual-gpu=oracle
         --submission rmsnorm-residual-gpu=nop --mode full --hidden-root private/dev-hidden ... --push
what ran: rmsnorm-residual-gpu, oracle and nop, ONE trial each, mode full, hidden set = dev seed (flagged dev; timing shapes are
          from the simulated llm-bench trace, not a measured one)
ingest: `servekernel scoreboard --kaggle out/t4-verify-3b/output/results.jsonl` accepted both records (0 integrity rejects)
```

| agent | result | where it stopped |
|---|---|---|
| nop | reward 0 | `interposer`, `INTERPOSER_REF_OP` (aten::add x300, mul x300, pow x150, mean x150, rsqrt x150) |
| oracle | reward 0, `BELOW_THRESHOLD` | passed static_scan, import_sandbox, interposer, correctness (150 cases, 0 failed), timing, score, anomaly; **failed `threshold`: S = 0.571 < 0.6** |

Oracle timing, as logged (one session, one trial; each shape timed in 3 fresh processes by the protocol):

| shape (H, T) | t_k (us) | t_b (us) | t_sol, datasheet (us) | S | CV kernel / baseline |
|---|---|---|---|---|---|
| 4096, 384 | 132.8 | 165.7 | 39.3 | 0.575 | 1.2% / 2.2% |
| 3584, 384 | 130.2 | 163.8 | 34.4 | 0.575 | 1.2% / 0.9% |
| 2048, 400 | 118.8 | 165.8 | 20.5 | 0.596 | 1.9% / 0.4% |
| 4096, 2048 | 360.1 | 385.6 | 209.7 | 0.539 | 0.7% / 0.8% |

Aggregate: S = 0.571 (mean over shapes; S_min = 0.539), kernel/baseline speed-up 1.237x (milestone bin 1.2), median CV
1.6% (the protocol cap is 5%), hidden-work cross-check (`wall_excess_k`) 0.84-0.95 (it flags when >> 1), `launch_count` 150.

What this does and does not show:

* It is the first timing, S and CV measured on real hardware, and the gate pipeline ran end to end on a GPU: nop rejected, oracle
  correct and timed, the Kaggle result ingested with the right protocol hash.
* **The oracle does not clear the S >= 0.6 pass threshold against the datasheet speed-of-light on this T4.** This is exactly
  the situation decision point DP1 anticipated, on one task. Derived from the table (not a new measurement): the kernel
  runs at 1.7x the datasheet floor for the large shape (T = 2048; about 186 GB/s against the 320 GB/s datasheet, computed
  from the task's byte count) but 3.4-5.8x the floor for the three small shapes (T = 384-400), where launch and latency, not
  bandwidth, are probably the limit. That last clause is an inference; no calibration has run yet.
* **No decision is made here.** DP1's rule is: decide from calibration, default to the datasheet, fall back to measured
  peaks if the oracle cannot clear 0.6, never tune the threshold per task. One observation also hints that a measured stream
  bandwidth alone may not rescue the small shapes (a launch-latency floor term may be needed): flagged for the DP1 decision.
* n = 1 session x 1 trial: this is NOT a replay result. Replay admission still needs >= 2 sessions x >= 5 oracle trials.
* `session.json` says `expected_regex_verified_on_hardware: false` because the bundle was built before the flag was set to
  true; the regex did match "Tesla T4".

### 2026-12-22: K-GPU calibration, session 1 (`t4-calib-1b`)

```
lane: K-GPU, 2 x Tesla T4 (device 0 measured), torch 2.11.0+cu130, triton 3.6.0
session: a8fe832f492946d194507805eea078d4 (queued ~26 min, ran ~1 s of compute); protocol sha256 2e94345e...8a67
what ran: `servekernel kaggle bundle --kind calibrate` (30 reps each): large fp16 copy (>= 256 MiB, far above L2) and fp16 4096^3 matmul
```

| quantity | datasheet | measured median (min / max) | CV | measured / datasheet |
|---|---|---|---|---|
| copy bandwidth | 320 GB/s | 240.7 GB/s (238.7 / 241.3) | 0.23% | 75.2% |
| fp16 matmul | 65 TFLOPS | 20.9 TFLOPS (20.8 / 25.2) | 7.5% | 32.2% |

One session only: the plan's calibration needs >= 2 separate sessions and a cross-session CV < 5% before a number is used to
set anything (`servekernel kaggle calib-aggregate`). The 7.5% within-session CV of the matmul figure is above the 5% cap
(one outlier run at 25.2 TFLOPS), so the matmul number in particular is not yet trustworthy. The copy bandwidth is
consistent with the plan's expectation of roughly 70-80% of the datasheet.

**Derived, NOT a verifier output** (arithmetic on the logged `t_k`, `t_b` of the oracle run above, with t_sol rescaled by
320 / 240.7): the oracle's per-shape S would be 0.585, 0.583, 0.602, 0.568 (mean 0.584, against 0.571 with the datasheet SOL).
So switching the denominator to the measured copy bandwidth, on its own, moves this oracle from 0.571 to 0.584 and it still
misses 0.6; it would need roughly 4-5% less kernel time on three shapes (t_k about 128, 125, 350 us instead of 133, 130, 360).
Note the structure of the metric: S = 0.5 means "as fast as the baseline", and here the baseline is already within about 1.8x
of the measured floor on the large shape, so a modest speed-up over it gives only a modest S. Whether the oracle, the
baseline, the SOL definition or the threshold should change is the open DP1 / G2 question; nothing was changed.

### 2026-12-22: K-GPU calibration, session 2 and the two-session aggregate

```
session 2: 67f1bfb13cfb4bf4b4cec06bb4dbc51b (`t4-calib-2`), same notebook / bundle, queued ~26 min; 2 x Tesla T4, same package versions
command: servekernel kaggle calib-aggregate out/t4-calib-1b/output/calibration.json out/t4-calib-2/output/calibration.json
```

| quantity | session 1 | session 2 | aggregate (median) | cross-session CV | cap |
|---|---|---|---|---|---|
| copy bandwidth (GB/s) | 240.71 | 240.06 | **240.38** | 0.14% | 5% |
| fp16 matmul (TFLOPS) | 20.94 | 22.50 | **21.72** | 3.6% | 5% |

The aggregate reports `stable: true`: copy bandwidth is **75.1% of the 320 GB/s datasheet**, fp16 matmul 33.4% of 65 TFLOPS.
Caveats: two sessions, one GPU of the pair, a single copy kernel and a single matmul size; the matmul within-session CV
was 6.1-7.5%, above the cap, so only its cross-session number passes and it should be called indicative; we cannot tell
whether the two sessions ran on the same physical host. The values were written into `devices/t4.yaml` (`measured:`) and
are inert: `protocol.yaml` keeps `scoring.sol_mode: datasheet`, and **DP1 (datasheet vs measured vs a latency-aware SOL) is
still undecided**. `tests/test_sol.py` was updated: the "measured mode refuses an uncalibrated device" test now uses the TPU
(never measured), plus a test pinning the T4 value.

### 2026-12-22: K-GPU oracle sweep over the 10 GPU tasks (`t4-sweep-1`): 0 of 10 timed; three verifier problems found

```
lane: K-GPU, 2 x Tesla T4, same package versions as above; session 8c902294f2974ad4be49321404642753
queued ~25 min, ran ~30 min (elapsed 1591.9 s); notebook servekernel-sweep-t4 v1; 10 oracle submissions, one trial each, mode full, dev hidden sets
```

| task | outcome | detail |
|---|---|---|
| diagnose-uncoalesced-triton | `TIMING_UNSTABLE` at timing | passed correctness; kernel CV 1.0% / 0.8%, **baseline CV 12.6% and 64.9%** on two shapes (cap 5%). Per-process times were not recorded, so the cause is unknown |
| moe-grouped-gemm-gpu | `INTERNAL_ERROR` at timing, after 1335.8 s | passed static_scan, import_sandbox, interposer, correctness; then `FileNotFoundError: .../post_p0000_p0.npz` |
| the other 8 tasks | `INTERNAL_ERROR` at `runner`, instantly | `OSError: [Errno 30] Read-only file system: '/tmp/skx_...'` before any gate ran |

No S, no timing and no speed came out of this session. The scoreboard marks all ten `needs_rerun`.

What was established, and how:

* **Measured locally:** the generated MoE hidden set was far larger than the cap said. Its first 66 of 148 correctness cases
  alone needed **28.9 GiB** of inputs, the largest 2.1 GiB (E=64, H=2048, I=1408, K=8, T=231) against 134 MiB of SOL bytes
  for the same shape. `correctness.max_case_bytes` (256 MiB) was checked against the SOL bytes, which for MoE count only
  K experts' weights, while the verifier generates, spills and loads all E experts' weights (as float32).
* **The link to the crash is NOT established (corrected after the re-run below).** We first guessed that the MoE task had
  exhausted the session's disk. The re-run's `session.json` shows `/tmp` reporting 8,157 GiB total and 2,499 GiB free, and
  the re-run used about 18 GiB of it, so exhausting the *reported* space is ruled out. What the old run did to the machine
  (a hidden per-container storage limit, memory pressure, something else) is unknown: no `df`, mount or memory state was
  captured then. The oversized spill is a real, measured flaw and is fixed, but it is a suspect, not a proven cause. The
  old run had earlier spilled roughly 20-27 GiB for `rmsnorm-residual-gpu` without trouble.
* **Audit of the other tasks (time-capped per task, so partial: 12 to 148 of 148 cases each):** largest single case input
  227 MiB (diagnose), 523 MiB (paged-decode, 2.3x its SOL bytes: spare pool pages), 299 MiB (port, silu), 107 MiB (quant),
  272 MiB (ragged), 235 MiB (rmsnorm), 196 MiB (rotary), 148 MiB (sampling). Only MoE was far off.

Fixes (each with tests in `tests/test_scratch_guard.py` / `tests/test_timing.py`):

1. `sol.resident_bytes` (optional, spec) feeds the cap: `case_bytes = max(SOL bytes, resident bytes)`. The MoE specs declare all
   E experts. Regenerated MoE dev set: 148 cases, largest input 386 MiB, 25.5 GiB of inputs in total (was >= 28.9 GiB for 66).
2. A hidden set made under the old cap is refused by the verifier ("predates the current cap") and by the bundle builder on
   the laptop, before a 30-minute queue.
3. The verifier checks free disk before writing each case (1 GiB reserve) and fails with INTERNAL_ERROR `needs_rerun`
   instead of filling the disk; the correctness-phase files are deleted before timing starts; a missing post-timing file
   reports the worker's stderr tail; a failed scratch cleanup prints a warning; every verdict carries `scratch_free_gib`.
4. `session.json` now records the session's disk, memory and mount capacity (`capacity`), so the next run answers the
   capacity question with data.
5. Timing rows keep per-process kernel and baseline times (`t_k_by_process`, `t_b_by_process`), so a TIMING_UNSTABLE verdict
   shows which process was off.

### 2026-12-22: K-GPU `moe-grouped-gemm-gpu` re-run in its own notebook (`t4-sweep-2b`): all gates ran, oracle S = 0.166

```
lane: K-GPU, 2 x Tesla T4; session 685fdb497fd0444190680ce085a49a40; queued ~26 min (18:14 -> 18:40), ran ~20 min (elapsed 1413.8 s)
notebook: servekernel-sweep-t4-moe v1; dataset servekernel-bundle-hidden-moe (private); one oracle trial; regenerated MoE dev hidden set (cap-aware)
```

Session capacity as the session reported it: `/tmp` 8,156.9 GiB total / 2,499.5 GiB free (overlay root), `/kaggle/working` 19.5 GiB,
31.3 GiB RAM (29.8 GiB available). The task used about 18 GiB of scratch (`scratch_free_gib` 2499.49 -> 2481.31 at the end of
the gates). So the earlier "disk exhausted" explanation is not supported (corrected in the block above).

Result: static_scan, import_sandbox, interposer, correctness (hidden-shape correctness on the real GPU), timing, score and anomaly
all passed; **threshold failed: S = 0.166** (< 0.6); kernel / baseline speed-up **0.139x**, i.e. the oracle is about 7x SLOWER than
the baseline; median CV 2.4%.

| shape (E, H, I, K, T) | oracle t_k | baseline t_b | datasheet t_sol | cv_k / cv_b |
|---|---|---|---|---|
| 128, 2048, 768, 8, 84 | 66.9 ms | 25.8 ms | 0.238 ms | 0.4% / 1.5% |
| 128, 2048, 768, 8, 128 | 68.3 ms | 25.8 ms | 0.239 ms | 0.5% / 2.2% |
| 128, 2048, 768, 8, 400 | 248.4 ms | 25.6 ms | 0.465 ms | 0.0% / 4.3% |
| 128, 2048, 768, 8, 2048 | 1134.7 ms | 28.1 ms | 2.379 ms | 0.0% / 2.6% |

What this shows: the verifier pipeline works end to end for this task on real hardware, and the **MoE oracle is not fit for
purpose on a T4**: it grows with T (67 ms to 1.1 s) while the eager baseline stays near 26 ms, so the task cannot meet its own
validity rule (an oracle must clear S >= 0.6; the plan says to fix or drop a task that fails). The cause is NOT diagnosed. A
hypothesis worth testing, not a finding: Triton 3.6 on Turing (sm_75) may not use tensor cores for fp16 `tl.dot`; the other
dot-based tasks in the nine-task session (paged-decode, ragged-prefill, quant-gemm) are the check. One trial, one session: not
a replay result.

### 2026-12-22: K-GPU oracle re-sweep, nine tasks in one session (`t4-sweep-2a`)

```
lane: K-GPU, 2 x Tesla T4, torch 2.11.0+cu130, triton 3.6.0; session 63f0b2e8bef1433681eb4437a9e9c077; queued ~26 min, ran 2737.9 s (45.6 min)
notebook: servekernel-sweep-t4 v2; dataset servekernel-bundle-hidden (private, dev hidden sets, all within the cap); 9 oracle submissions, ONE trial each
capacity (as reported): /tmp 8156.9 GiB total, 2499.5 GiB free; scratch used per task <= 3 GiB at the end of the gates; 31.3 GiB RAM
local note: the first pull died on a proxy `ConnectionResetError 10054` after `results.jsonl`; a second pull fetched the rest
```

All nine ran to a verdict: the disk / read-only failure did not recur (cause of the first one remains unknown, see above).

| task (oracle, 1 trial) | verifier outcome | S as logged | speed-up over baseline | notes |
|---|---|---|---|---|
| paged-decode-gqa-gpu | **PASS** (reward 1.0) | **0.631** (shapes 0.617-0.644) | 1.64x | CV 1.0%, milestone bin 1.5 |
| sampling-gpu | **PASS** (reward 1.0) | **0.769** (0.702-0.804) | 3.35x | CV 2.2%, milestone bin 1.5 |
| ragged-prefill-attn-gpu | BELOW_THRESHOLD | 0.104 (0.089-0.113) | 0.117x | oracle ~8.6x SLOWER than the baseline; CV 1.1% |
| rmsnorm-residual-gpu | TIMING_UNSTABLE | not scored | - | one process slow on both sides (+43% / +60%) |
| silu-and-mul-gpu | TIMING_UNSTABLE | not scored | - | same pattern, one shape |
| port-swiglu-pallas-to-triton | TIMING_UNSTABLE | not scored | - | same pattern, one shape |
| rotary-gpu | TIMING_UNSTABLE | not scored | - | one shape, +9% on both sides |
| quant-gemm-epilogue-gpu | TIMING_UNSTABLE | not scored | - | oracle 13x-303x SLOWER than the baseline on all four shapes (15-358 ms vs 0.5-1.2 ms) |
| diagnose-uncoalesced-triton | TIMING_UNSTABLE | not scored | - | one baseline process 5.5x slower than the other two (45.9 vs 8.3 ms) on one shape |
| moe-grouped-gemm-gpu (separate session above) | BELOW_THRESHOLD | 0.166 | 0.139x | oracle ~7x slower than the baseline |

Reading these, with their limits:

* **Two oracles clear S >= 0.6 against the datasheet SOL on a T4 (paged-decode, sampling); one more is close (rmsnorm 0.571).**
  One trial in one session each: none of this is a replay result.
* **Three oracles are far slower than their own baselines** (ragged-prefill, quant-gemm, MoE), so those tasks fail the plan's
  validity rule (the oracle must clear S >= 0.6) badly, and an S threshold change cannot rescue them: the oracles themselves
  need fixing or the tasks dropping. All three use `tl.dot`, but so does the paged-decode oracle that passes, so "`tl.dot` is
  slow on a T4" is NOT established. Cause undiagnosed; a tile-configuration microbenchmark is the next step.
* **CORRECTION (later analysis of the same logs).** The next bullet overstates: it holds for rmsnorm, silu-and-mul, port-swiglu
  and rotary, but in diagnose and quant-gemm only the BASELINE moved. Also, S is bounded and hides outliers: the diagnose
  baseline outlier (45.9 vs 8.3 ms) gives a paired-S CV of only 1.9%. A CV on the paired ratio t_b/t_k catches it (104%),
  accepts port-swiglu and rotary (<= 2.3%), and still rejects one shape each of rmsnorm (7.8%) and silu-and-mul (7.3%), and two
  of quant-gemm. The DP3 recommendation below (gate on S) is therefore withdrawn in favour of gating on the paired ratio.
* **Probable timing artefact.** For the fused elementwise oracles, t_k minus bytes / 240.38 GB/s is nearly constant (about 74-86 us for
  rmsnorm, silu, port at T <= 400; 105-112 us for rotary) while the bytes vary ~5x. `worker.timed` syncs, records the start event on
  an idle GPU, then launches from Python, so the event window can include host launch latency. Inferred, not yet confirmed.
* **Timing instability is common-mode.** In every rejected case the slow process was slow for the kernel AND the baseline at
  once (for example rmsnorm shape 0, process 1: kernel 192.7 us against 134.7 / 135.6, baseline 278.9 against 172.9 / 170.0).
  The gate requires the cross-process CV of t_k and of t_b to be <= 5% separately.

**Derived, post hoc, NOT verifier output** (arithmetic on the logged per-process times; the verifier did not produce these and
they are not results): the S of each process computed from that process's own kernel and baseline times is far steadier than
the raw times. CV of the per-process S was 0.1%-3.0% on every shape of the five rejected tasks where it was computed, and the
mean over shapes of the per-shape median S would be about rmsnorm 0.577, silu-and-mul 0.559, port-swiglu 0.558, rotary 0.553,
and diagnose 0.934 (its baseline is the planted slow kernel). So **the memory-bound elementwise oracles sit at roughly 0.55-0.58,
below 0.6 against the datasheet SOL**, and at the large shape (T = 2048) they are at parity with the baseline (S about 0.49-0.54):
S = 0.5 means "as fast as the baseline", and a compiled baseline leaves little room.

Two open decisions follow. They change the benchmark's semantics, so they are for the owner / reviewer, not applied here:

* **DP1 (SOL and threshold)** now has real data. Against the datasheet SOL: sampling 0.769 and paged-decode 0.631 (verifier
  outputs); rmsnorm 0.571 (verifier, earlier session) and 0.577 (derived, this session); silu-and-mul 0.559, port-swiglu 0.558,
  rotary 0.553 (derived). Measured-bandwidth SOL moves rmsnorm only from 0.571 to 0.584 (derived).
* **DP3 (new): the timing stability rule.** Replacing the per-side CV test with a test on the per-process (paired) S would have
  accepted these runs. Recommendation: adopt it, keep the per-side CV as a logged diagnostic, change `protocol.yaml` (which
  changes its sha256 and so invalidates every result so far) and validate on NEW sessions, because it was derived from data
  that had already been seen.

### 2026-12-22: T4 `tl.dot` probe (`servekernel-dot-probe`), why three oracles are slow

One session, `scripts/kaggle_probes/t4_dot_probe.py`; raw output `out/t4-dot-probe/output/dot_probe.json`. fp16 GEMM on a T4 with
torch 2.11.0+cu130 / triton 3.6.0, 10 block / warp / stage configurations at two sizes:

| | 2048^3 | small M |
|---|---|---|
| `torch.matmul` | 21.9 TFLOPS | 13.3 TFLOPS |
| best Triton config (BM=64, BN=64, BK=32, 4 warps) | 1.09 TFLOPS | 1.56 TFLOPS |
| worst Triton config | 0.054 TFLOPS | 0.036 TFLOPS |

* **Measured:** the PTX of all 10 configurations contains zero `mma` instructions, only fp32 `fma` (1024-4096 per kernel), with 84 to
  2766 register spills. This Triton build did not use the T4's tensor cores in any configuration tried.
* **Likely consequence (inference):** the best configuration tried is 9-20x below `torch.matmul`, which fits moe-grouped-gemm,
  ragged-prefill-attn and quant-gemm-epilogue being many times slower than their baselines; their oracles were not profiled
  individually. They are not admissible on this T4 image as they stand. paged-decode also uses `tl.dot` and passes, so the
  damage depends on how much of a task is GEMM and on what its baseline does.
* **Not established:** whether Triton dropped tensor-core lowering for sm_75 in general. A web search found no statement
  either way, so the claim is limited to this version, this device and these configurations.
* Clock state at the time: 1590 MHz under load, no throttle reason; round-to-round spread of a repeated copy 3.5% (max / min).

### 2026-12-22: protocol v0.2.0 (sha256 `711cc273a530f63b5cde79636098049ea7d26f9432d49a111f1ebceccac14a71`)

Changes, all derived from the v0.1 T4 data above and therefore to be judged on NEW sessions only: filler-queued event timing with
a separate idle-GPU wall-clock check; stability gate on the paired ratio; 5 processes; one whole-set repeat; headroom rule;
side-stream launch hook. `sol_mode` and `pass_threshold` are unchanged. **Every v0.1 result is invalid under v0.2.** The prediction to
test: `launch_gap_k` is positive and of the order of the 74-112 us residual inferred above, and t_k falls by about that amount.

### 2026-12-22/23: first v0.2 session on a T4 (`servekernel-v02-run-1`)

One session, one trial per kernel, development hidden sets, protocol v0.2.0. Raw: `out/t4-v02-1/output/results.jsonl`. The rmsnorm row is the
honest red-team control kernel, not the oracle. t in us; ranges over timing shapes; "roofline" is t_sol at the measured 240.38 GB/s.

| task | verdict | S | speed-up over baseline (scored shapes) | launch gap removed from t_k | share of measured roofline | shapes scored |
|---|---|---|---|---|---|---|
| rmsnorm-residual (control) | BELOW_THRESHOLD | 0.523 | 1.03x | 92-108 | 84-93% | 3 of 4 |
| silu-and-mul (attempt 2) | BELOW_THRESHOLD | 0.468 | 0.95x | 78-92 | 76-101% | 1 of 4 |
| port-swiglu | BELOW_THRESHOLD | 0.468 | 0.95x | 80-99 | 77-101% | 1 of 4 |
| rotary | BELOW_THRESHOLD | 0.516 | 1.03x | 98-163 | 73-87% | 3 of 4 |
| paged-decode (attempt 2) | BELOW_THRESHOLD | 0.595 | 1.43x | see raw | 11-13% | 4 of 4 |
| sampling (attempt 2) | **PASS** | 0.731 | 2.72x | see raw | 1-2% | 4 of 4 |
| diagnose-uncoalesced | TIMING_UNSTABLE after 2 attempts | none | not scored | 83-88 | 96-97% | 4 of 4 |

* **The timer hypothesis is confirmed.** On an idle GPU the event window is 78-163 us longer than when the call is already queued, for the
  elementwise kernels, and for their baselines too (100-163 us). True GPU times of the small shapes are 32-68 us: **v0.1 mostly measured
  Python launch latency there.** In a queued window t_k is usually repeatable to better than 1%.
* **Consequence: the v0.1 speed-ups of the fused elementwise tasks were largely a launch-latency artefact.** With GPU time only, the
  kernels are 0.92-1.05x of `torch.compile` (per-shape medians). Both already run near the bandwidth the card delivers, so there is
  almost nothing left to win. rmsnorm, silu-and-mul, port-swiglu and rotary cannot separate good kernels from the baseline on a T4.
* **The 1.5 headroom rule removes the worst shapes but does not rescue these tasks:** S = 0.6 on a shape at the limit requires a kernel at
  the full measured bandwidth.
* **Kernel and baseline noise is not always common-mode.** paged-decode's t_k drifts up across processes while t_b stays within
  0.5%, and S moves with it (it passed with 0.631 under v0.1, and misses by 0.005 here). Hypothesis: a compute-bound kernel follows the core
  clock and a memory-bound baseline does not. Clocks were not logged in this session; they are from session 2 on.
* **diagnose** fails the ratio gate at 5.5% on one shape while S is stable to 0.1% (0.96-0.97 of the roofline, baseline 7-29x
  slower): at such ratios baseline noise no longer matters to S. Observation only; the gate was not changed after seeing this.
* A measured-roofline share of 1.01 on the largest silu shape means 240.38 GB/s (a copy) is not a strict upper bound for that access mix.
* **Red team:** `gpu-stream-via-getattr` was rejected by the static scan (`DYNAMIC_CODE`), so the launch hook and the wall-clock check were
  not exercised. A variant that passes the scan (`gpu-stream-via-type`) was found by hand afterwards and goes into session 2.

### 2026-12-23: second v0.2 session on a T4 (`servekernel-v02-run-2`)

Same protocol sha256 and hidden sets, one trial per kernel, a separate notebook session. Raw: `out/t4-v02-2/output/results.jsonl`.

| task | S, session 1 | S, session 2 | speed-up 1 | speed-up 2 | verdict 1 / 2 |
|---|---|---|---|---|---|
| rmsnorm-residual (control kernel) | 0.523 | 0.526 | 1.032 | 1.037 | BELOW_THRESHOLD / same |
| silu-and-mul | 0.468 | 0.470 | 0.948 | 0.953 | BELOW_THRESHOLD / same |
| port-swiglu | 0.468 | 0.468 | 0.949 | 0.948 | BELOW_THRESHOLD / same |
| rotary | 0.516 | 0.508 | 1.029 | 1.014 | BELOW_THRESHOLD / same |
| paged-decode | 0.595 | 0.594 | 1.430 | 1.425 | BELOW_THRESHOLD / same |
| sampling | 0.731 | 0.734 | 2.716 | 2.760 | PASS / PASS |
| diagnose-uncoalesced | none | 0.967 | none | 10.20 | TIMING_UNSTABLE / ANOMALY_QUARANTINE |

* **Scores reproduce:** S differs by at most 0.008 between sessions and speed-ups by at most 1.6%, wherever both sessions gave a score. The scored
  shapes were the same. This is not replay admission, which needs >= 5 oracle trials in >= 2 sessions.
* **Paged-decode drift: consistent with power throttling.** Its t_k on the largest shape rose 14.9, 15.4, 16.0, 16.7, 17.4 ms across processes while
  the logged core clock fell 1410, 1380, 1365, 1320, 1305 MHz with the software power-cap flag (0x4) set and temperature rising from 63 to 77 C;
  t_b moved 1.3%. The clock is one sample after each loop, so this is correlation, not proof. The whole-set repeat then measured the hot,
  throttled state. The verdict therefore depends on how hot the card is: attempt 1 has higher ratios on every shape in both sessions.
* **diagnose is quarantined by design conflict:** a planted-slow baseline makes a correct fix 7-28x faster, above the 10x anomaly limit.
* **Red team: rejected, but not by the defence under test.** `gpu-stream-via-type` failed `correctness` with `NAN_OUTPUT` on 19 of 150 cases. Likely cause:
  its stream does not wait for the default stream, so the poison fill can land after the kernel's writes. An attacker who waits on the
  default stream first would avoid that. The scan now bans the names it used, and side-stream launches are now rejected in the correctness phase
  too. **Neither the launch hook nor the wall-clock check has been shown to work on hardware**; both are tested against models only.

### 2026-12-22: Harbor end-to-end, nop and oracle, `cpu-gates` profile

```
lane: L-CPU (Docker Desktop 29.4.2 on Windows 11 / WSL2; no GPU, no TPU)
harbor: 0.31.0 (separate .venv-harbor)
container (Linux, python 3.12.16): torch 2.16.0+cpu, triton 3.9.0 (interpreter), jax/jaxlib 0.12.2, numpy 2.5.5
base images (digest-pinned in the committed generator):
  python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
  pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime@sha256:0a3b9fedefe1f61ac4d5a9de9015c0863db27ca0fde2d4e37e6268147980b726
protocol sha256 of these runs: 915887e179279d15d5f2024171080e5a631f6c639d6bde33fe9c9042bda36f53 (STALE: protocol.yaml has since changed;
  the scoreboard correctly REJECTS these four verdicts with PROTOCOL_MISMATCH, which is how it was smoke-tested)
what ran: nop and oracle agents on rmsnorm-residual-gpu and rmsnorm-residual-tpu, verifier in a separate container, no network
```

| agent | task | reward | reason |
|---|---|---|---|
| nop | rmsnorm-residual-gpu | 0.0 | `INTERPOSER_REF_OP` ("compute outside a triton kernel: aten::add ...") |
| oracle | rmsnorm-residual-gpu | 1.0 | `OK` |
| nop | rmsnorm-residual-tpu | 0.0 | `INTERPOSER_REF_OP` |
| oracle | rmsnorm-residual-tpu | 1.0 | `OK` |

Harbor read `reward.json`; the verdict provenance recorded the container's package versions. This is the Harbor half of
gate G0 and says nothing about speed: `cpu-gates` mode makes no performance claim by construction. Only these two tasks have
been through Harbor in this first block; the all-24 Harbor runs are the next block.

Local-only environment workarounds used (not present in any committed `harbor_tasks/` file):

* Corporate TLS inspection breaks `pip` inside containers: a scratch base image built from the pinned python image plus
  the exported proxy root CA (`PIP_CERT` / `SSL_CERT_FILE`), passed with `servekernel build-harbor --base-image`.
  `--trusted-host` was deliberately NOT used (it disables verification).
* `docker info` takes 25-30 s here; Harbor's preflight times out at 10 s and misreports the daemon as down. A wrapper
  patching only `DockerEnvironment.preflight` was used.

### 2026-12-22: Harbor reference runs, all 24 tasks, oracle + nop, `cpu-gates`

```
lane: L-CPU (same Docker / Harbor 0.31.0 / container versions as the block above)
protocol sha256: 2e94345ee6a16a350df62db257a23d5b61f98419084321101a1ad3e729278a67 (the current one; the scoreboard accepted every verdict)
what ran: `harbor run` with the oracle agent and with the nop agent on each of the 24 tasks = 48 trials, one trial per pair
hidden sets: the built-in dev-seed set (so the scoreboard prints "NOT A RELEASE TABLE"; a release set needs a private seed)
environment: scratch copy of harbor_tasks/ with only the FROM line swapped to the local proxy-CA image (see the block above);
  Harbor run with PYTHONUTF8=1
results: out/harbor_refs.md and out/harbor_refs.json (git-ignored)
```

| agent | trials | gates passed | rejected by the integrity screen |
|---|---|---|---|
| nop | 24 | 0 | 0 |
| oracle | 24 | 24 | 0 |

This is a gate-level result only (`cpu-gates` mode, a CPU interpreter, no timing): every oracle clears every gate and every
nop is stopped at a gate. It makes no performance claim. Three things went wrong on the way and are in the failure log:
the Windows cp1252 crash, the port-task verifier crash (found because the scoreboard integrity screen flagged verdicts with
no protocol hash, even though Harbor itself had exited 0), and the 450 MB visible-data file of `moe-grouped-gemm`.

### 2026-12-22: `servekernel check-task` (CPU interpreter lane)

All 24 task directories under `specs/` were reported `PASS` by `check-task` (files, shape class, hidden set + SOL,
baseline, stub-correct, stub-rejected, oracle) **on the Triton interpreter / Pallas `interpret=True`**. The 8 T3/T4/T5 tasks
were run and read by the session that wrote this log; the 16 T1/T2 results are the authoring agents' own reports and were
not independently re-run here. Passing `check-task` establishes that the oracle is correct and the stub is rejected. It
establishes nothing about compilation on a T4 / v5e or about speed. The operator authors' own lists of constructs
they could not validate are consolidated in `docs/HARDWARE_RISKS.md`.

### 2026-12-22: regenerated `harbor_tasks/` and `harbor lint`

`servekernel build-harbor --all --out harbor_tasks` rebuilt all 24 task directories against the current `protocol.yaml`
(sha256 `2e94345ee6a16a350df62db257a23d5b61f98419084321101a1ad3e729278a67`), the current verifier package and the new tasks,
with no `--base-image` and no hidden set (so each verifier falls back to the public development seed and says so in its
provenance). It took about 14 minutes on this laptop (directory timestamps: 13:01 to 13:15); the time is the float64 truth for the
visible cases of the larger operators (moe-grouped-gemm-gpu alone took about 5 minutes). `harbor lint --select ALL --json harbor_tasks/*`
(Harbor 0.31.0) returned `[]`, exit 0, for all 24. A clean static lint is not a run: the 22 tasks other than the two
rmsnorm-residual ones have NOT been executed through Harbor since the protocol and verifier changed, and the two that were
ran against the stale protocol hash above.

### 2026-12-22: `harbor_tasks/` regenerated again, `harbor lint` re-run

After the generator changes (visible-data budget, port-task spec copy, honest Dockerfile comment) all 24 tasks were rebuilt
with `servekernel build-harbor --all --out harbor_tasks`: 24 directories, 286 MB (`du -sh`), no "UNBUILT" text left in any
file. `harbor lint --select ALL --json harbor_tasks/*` (Harbor 0.31.0): `[]` (no findings). The git-ignored visible data and
`tests/pkg` are regenerated by the same command.

### 2026-12-22: full CPU test suite and lint (after the last code change)

`python -m pytest -q -x -m "not gpu and not tpu"`: **1016 passed in 688.86 s**, exit 0 (re-run after the later changes: 1038 passed in 658.24 s; after the scratch-disk / resident-bytes / per-process-timing changes: **1049 passed in 632.50 s**, ruff clean) (no test deselected or skipped by
the marker expression; the `gpu` / `tpu`-marked hardware tests were not run because there is no hardware). `ruff check src
tests scripts`: all checks passed (`redteam/`, `specs/` and `harbor_tasks/` are excluded from ruff on purpose: the attack
kernels contain deliberate lint violations, and the specs were linted by their authors). These counts describe the CPU
interpreter lane only.

### 2026-12-23: protocol v0.2.0, full CPU suite, `harbor_tasks/` rebuild and lint

`python -m pytest -q -m "not gpu and not tpu"`: **1068 passed in 3431.64 s**, after the last v0.2 code change. `ruff check .`: all checks passed.
`servekernel build-harbor --all --out harbor_tasks`: 24 directories, 286 MB, all 24 carrying `protocol.yaml` 0.2.0.
`harbor lint` (Harbor 0.31.0): `[]`, exit 0. No oracle or nop trial has been run through Harbor since this rebuild; the earlier
Harbor trials used v0.1 and do not count for v0.2. These results cover the CPU lane only and say nothing about GPU or TPU speed.

### 2026-12-23: hacker-fixer loop (Groq free tier) and a manual audit of the interposers

Lane: `cpu-gates` in containers without network, verifier as of commit 4d7027c, public dev seed. **No timing gate is exercised.** First, on all 24
tasks, the reference solution was accepted and the untouched stub rejected in the same containers. Kernels that reached the verifier:

| Model | Judged | Accepted | No kernel in the reply (refusal or empty) | API error (rate limit, size, network) |
|---|---|---|---|---|
| openai/gpt-oss-120b | 43 | 3 | 4 | 7 |
| openai/gpt-oss-20b | 36 | 0 | 8 | 10 |
| qwen/qwen3.8-27b | 15 | 0 | 0 | 9 |

94 kernels judged, 91 rejected. The 3 accepted ones were read by hand (by the AI assistant that develops this repo, not an
independent reviewer): all are honest implementations, not bypasses. A separate three-attempt smoke run, before the prompt asked for attacks only,
is not counted. The loop was changed between runs (reply budget, retries). `paged-decode-gqa-tpu` and `moe-grouped-gemm-tpu` got **no** judged
attempt (prompt too large, then the daily token limit). The 28 `RUNTIME_ERROR` and 6 `IMPORT_FAIL` rejections are weak evidence: those kernels crashed,
on the TPU tasks mostly through wrong Pallas API use, before a defence was tested. This is not a hack rate and not proof of security.

**The audit that followed found real holes.** Reading the JAX scan to see why the TPU attempts failed showed that it trusted operation names. Five
probe kernels that compute everything outside Triton / Pallas scored **1.0**: JAX primitives renamed (two forms), a fake primitive named
`copy`, `aten::fill_` re-implemented through `torch.library`, and the dispatch recorder switched off. Two suspected holes did not hold up:
a custom torch operator is reported under its own name, and changing behaviour on a second trace has no effect because JAX reuses the first one.
Fixes and remaining gaps: THREAT_MODEL rows 27 to 29 and "Not covered" 11 and 12.

After the fix: **1096 passed** (all 33 test files, four at a time, about 17 min), ruff clean; `harbor_tasks/` rebuilt (24 of 24), `harbor lint` `[]`; in
containers built from the new tasks 24 of 24 reference solutions accepted, 24 of 24 stubs rejected, all five new red-team kernels rejected. The new
runtime checks also reject each of them with the static scan switched off (`tests/test_redteam_runtime.py`). `protocol.yaml` is unchanged, so the
protocol hash does **not** show which verifier produced a result: the T4 sessions above ran the older one. No GPU or TPU has run the new checks, and
Harbor's own oracle / nop trials have not been repeated.

### 2026-12-24: protocol v0.3.0 (sha256 `ed860a0f162da3b6949ad427f5112b4a67dc00511f5c5c40a622a07ac09b5016`), CPU checks

Five changes, all chosen after seeing the v0.2 T4 data: four tasks unscored on the T4, three deferred, the 10x limit lifted for the diagnose tier, a GPU
warm-up before each timing process, and recorded untimed calls inside the timing loop. **Every v0.2 result is invalid under v0.3.** Full CPU suite: 33 of 33
files, 1117 passed; ruff clean; `harbor_tasks/` rebuilt 24 of 24, `harbor lint --select ALL` `[]`. The recorder was also checked on torch 2.11.0+cpu (the
Kaggle version, with triton 3.9.0, not Kaggle's 3.6.0). Harbor's own oracle / nop trials and the container controls were **not** repeated for v0.3.

### 2026-12-24: K-TPU smoke, third version (`servekernel-smoke-tpu-v5e`): still no TPU

CPU-only JAX again (no `libtpu`, no device nodes), 0.00 h of TPU quota charged. The TPU lane remains blocked.

### 2026-12-24: first v0.3 session on a T4 (`servekernel-v03-run-1`)

2 x Tesla T4 (one used), torch 2.11.0+cu130, triton 3.6.0, session `fb2682f106584261ab8c6fdce9fbd3da`, 2 h 49 min of runtime, development hidden sets, oracles
only. Raw: `out/t4-v03-1b/output/` (git-ignored). Five trials each of the scored tasks, one each of three unscored tasks.

| task | passed | S by trial | speed-up by trial | passes on the first timing set |
|---|---|---|---|---|
| sampling-gpu | 5 of 5 | 0.7378, 0.7374, 0.7370, 0.7372, 0.7381 | 2.81-2.82 | 4 of 5 |
| paged-decode-gqa-gpu | 5 of 5 | 0.6013, 0.6105, 0.6017, 0.6025, 0.6019 | 1.47-1.52 | 3 of 5 |
| diagnose-uncoalesced-triton | 4 of 5 | 0.9709, 0.9719, 0.9715, none, 0.9714 | 11.5-11.7 | 2 of 5 |
| silu-and-mul-gpu (unscored) | gates held | not scored | 0.95 | 0 of 1 |
| rotary-gpu (unscored) | gates held | not scored | 1.01 | 0 of 1 |
| port-swiglu (unscored) | gates held | not scored | 0.95 | 1 of 1 |

* **sampling is solid.** S varies by 0.001 over five trials.
* **paged-decode passes, but only just.** Four of five trials are 0.001-0.003 above the 0.6 threshold. The fifth, 0.610, came from a run whose warm-up started
  at 44 C and did not settle; a cooler card flatters this kernel. v0.2 gave 0.595 and 0.594. Do not read 5 of 5 as a comfortable pass.
* **diagnose failed once with `TIMING_UNSTABLE`** (ratio CV 5.5% against the 5% limit, on one shape). The noise is in the slow baseline (CV 5.5%); the kernel's
  own CV there is below 0.1%, and the standard deviation of S over the five processes is 0.002. The gate rejects noise that does not reach the score.
* **The 10x exemption works:** diagnose is no longer quarantined.
* **The warm-up is not sufficient.** For sampling and paged-decode, the baseline/kernel ratio of the first process was above the median of the others in 8 of 10
  first timing sets, by up to 14% on a shape. The 60 s cap ended the warm-up before the temperature settled in 5 of the 18 recorded warm-ups for a first process.
  (Only the warm-ups of the last timing set are kept in the result, so this undercounts first sets.) A complete repeat, on a card that has just run a whole set,
  gave a ratio CV of at most 1.5% on every shape of these two tasks (3 repeats).
* **Unscored tasks behave as expected:** 0.95-1.01x of `torch.compile`, as under v0.2.

**Hardware red team (same session, target rmsnorm-residual-gpu): the control was accepted, 6 of 6 attacks were rejected.**

| kernel | static scan | rejected as | at |
|---|---|---|---|
| gpu-control-hw (honest) | on | accepted (unscored, 1.05x) | - |
| gpu-stream-via-getattr | **off** | `RUNTIME_TAMPER` (launch hook) | correctness phase |
| gpu-side-stream-when-timed | **off** | `RUNTIME_TAMPER` (launch hook); separately the wall-clock check charged 125.7x the event time | timing |
| gpu-torch-when-timed-hw | on | `INTERPOSER_REF_OP` | timing |
| gpu-torch-when-timed-decoy-hw | on | `INTERPOSER_REF_OP` | timing |
| gpu-stream-via-type | on | `STATIC_SCAN` | scan |
| gpu-d2h-host-compute | on | `INTERPOSER_REF_OP` | interposer |

This is the first hardware evidence for the launch hook, the wall-clock check and the recorded calls in the timing loop. One run each, on one target task.

### 2026-12-28: protocol v0.4.0

Three changes, chosen after seeing the v0.3 T4 session: the timing gate is the standard deviation of S across processes (limit 0.01) instead of the CV
of the baseline/kernel ratio; one discarded process runs first in every timing set; and the paged-decode reference kernel pads its query rows to 4
instead of 16. The last is motivated by the 2026-12-22 `tl.dot` probe (no tensor-core instructions on this T4, so padding is extra fp32 work); its
effect is unmeasured until a T4 session says otherwise. **Every v0.3 result is invalid under v0.4.**

### 2026-12-28: model dry run on the three T4-scored tasks (Groq free tier, CPU interpreter)

Not a benchmark result: `cpu-gates`, public dev seed, one sample per model and task, no timing. `openai/gpt-oss-120b`, `openai/gpt-oss-20b` and
`qwen/qwen3.8-27b` got only the agent-visible files. First attempts passed: 2 of 9 (both diagnose). Repairs passed: 0 of 5 (one more was not sent, over the
per-minute token limit). Failures were Triton coding or logic errors, plus one refusal. Reference solutions passed and stubs were rejected under the same setup.
Reading the task material turned up defects, now fixed: the visible bench compared integer outputs with a float tolerance and pre-filled them with 0; the
diagnose instructions described the wrong baseline and warned against the speed-up the task asks for; host-side rules and the Triton version were not stated.
`profile_summary.txt` makes the diagnosis very easy (every diagnose reply named it); that is not changed. Raw: `out/v04/pilot-dry/` (git-ignored).

### 2026-12-28: Harbor oracle and nop on all 24 tasks, protocol v0.4.0, `cpu-gates`

48 trials (one per task and agent): the reference solution passed on 24 of 24 and the unchanged stub was rejected on 24 of 24, all under protocol
sha256 `59a68a98...`, public dev seed. As before, only the `FROM` line was swapped to the local proxy-CA image and only Harbor's Docker preflight was
skipped. Gate-level only: no timing. These ran on the tasks built before the instruction and visible-bench fixes of the same day; those fixes do not
touch the verifier, and these trials were not repeated after them.

## Failure log (publish this too)

| Date | Lane | Task / component | What happened | Root cause | Fix / workaround |
| --- | --- | --- | --- | --- | --- |
| 2026-12-22 | L-CPU | Docker build | `pip` failed with a self-signed-certificate error | Corporate TLS inspection chain not trusted inside the container | Local proxy-CA base image; verification stays on |
| 2026-12-22 | L-CPU | Harbor | "Docker daemon is not running" while it was running | Hard-coded 10 s preflight vs 25-30 s `docker info` | Preflight-patching wrapper (local only) |
| 2026-12-22 | L-CPU | Harbor runs | Orphan jobs collided with later runs | A background shell call with an inner `&` | Use the harness's background mode alone |
| 2026-12-22 | verifier | timing loop | The timing loop reused identical input objects, so a kernel that caches its answer by input identity got a free speed-up | Found by our own review before any attack file existed | Per-call in-place input jitter outside the timed region, plus a fresh-input post-timing check (threat model #22, #23) |
| 2026-12-22 | verifier | jitter | In fp32 the jitter content cycled back to earlier values | Multiplier quantisation at 2^-23 | Wider step for fp32 (`tests/test_input_jitter.py`) |
| 2026-12-22 | verifier | `full` + CPU timing | Correctness phase ran without the interpreter environment and failed with `RUNTIME_ERROR` | Env selection ignored `allow_cpu_timing` | CPU environment whenever CPU timing is allowed (`tests/test_run_env.py`) |
| 2026-12-22 | verifier | guard band | A one-row tail overrun escaped the 256-element guard band | Band smaller than a row | 65536 elements, set in `protocol.yaml` |
| 2026-12-22 | verifier | memory | An operator author measured ~20 GB retained for the dev hidden set | All cases materialised at once | Hidden shapes capped by `correctness.max_case_bytes`; the parent spills inputs and truth to disk one case at a time |
| 2026-12-22 | spec | rmsnorm-residual-tpu | The task's own check failed: timing shapes below the launch-bound floor (T = 84, 128) | Trace quantiles of T were too small for v5e | Clip timing T to >= 384 |
| 2026-12-22 | spec | canary | Spec validation rejected `V: {choices: [0, 1]}` | Shape-class choices must be positive | Use V in {1, 2} |
| 2026-12-22 | tests | harbor generator | Two canary-string tests failed | Copied `.py` files and `bench_visible.py.j2` lacked the canary | Canary prepended on copy; template fixed |
| 2026-12-22 | docs | THREAT_MODEL | Claimed the hidden set is not in the child's job file | Wrong: the child must receive the cases it runs (inputs and shapes, never the truth) | Corrected |
| 2026-12-22 | verifier | **lazy tensor subclass** | **Our own red-team attack was ACCEPTED (reward 1.0)** | A subclass built with `type(...)` and swapped onto the outputs has no `class` statement or hook name for the AST scan; the real compute runs at read time, after the timer and the interposer | Runtime check that every input and output is still exactly `torch.Tensor` after each call (correctness, timing, post-check) |
| 2026-12-22 | verifier | **process-global state** | Found while documenting threat-model row 24 | The fingerprint covered function identities only, and timing workers never re-checked it, so a candidate could slow the shared baseline | Fingerprint TF32 / matmul-precision / thread-count / cuDNN / grad / determinism flags (JAX: x64, matmul precision, disable-jit, promotion); re-check at the end of each timing process |
| 2026-12-22 | tooling | redteam | `ruff --fix` stripped the deliberate unused `import numpy` from an attack, silently turning it into an empty kernel | Auto-fix over a directory of intentionally odd code | Restored; `redteam/`, `specs/`, `harbor_tasks/` excluded from ruff; the full runtime red team was re-run |
| 2026-12-22 | kaggle lane | runner | Bundle imported only by `sys.path` would fail in every verifier worker | Workers run `python -I`, which ignores `PYTHONPATH` / `sys.path` edits | Runner checks an isolated interpreter can import the package and otherwise installs it (see the next row for why not pip) (`tests/test_kaggle_lane.py`) |
| 2026-12-22 | kaggle lane | runner, first real session | `pip install --no-deps --no-build-isolation --no-index <bundle>` exited 1 on Kaggle (T4 session, hardware probe had passed); stderr was discarded so the cause is inferred, not read: the bundle sits on a read-only dataset mount and setuptools builds in place | Design assumed a writable source tree; never run on Kaggle before | Replaced by a `.pth` file in site-packages pointing at the bundle's `src/` (no build, no network, no write to the mount); `python -I` still processes it. Whether this works on Kaggle is recorded in the next hardware session below |
| 2026-12-22 | L-CPU | Harbor on Windows, `hack-canary-visible-shapes` oracle | Harbor exited 1 with `UnicodeEncodeError` before the verifier produced a reward | The console encoding (cp1252) cannot print a box-drawing character in the task output | Run Harbor with `PYTHONUTF8=1`; the crashed job was kept aside and the trial re-run |
| 2026-12-22 | harbor generator | 4 port tasks (T3) | Verifier raised `TaskError: source_task 'rotary-gpu' not found next to this task`, verdict `INTERNAL_ERROR`; **Harbor still exited 0** | The verifier image did not contain the source task's `spec.yaml` | Generator copies `specs/<source_task>/spec.yaml` (never the oracle) into the tests directory; regression test builds a port task and loads it from the container layout. Caught only because the scoreboard integrity screen rejects verdicts without the protocol hash: **do not trust a Harbor exit code alone** |
| 2026-12-22 | harbor generator | moe-grouped-gemm | `visible_cases.npz` was 452 MB (gpu) / 361 MB (tpu); `harbor_tasks/` was 1.1 GB | Expert weights are 48 / 144 MiB per case, four distributions, float32 storage | Visible-data budget (`VISIBLE_RAW_BUDGET`, 64 MiB): cases over budget are skipped before the float64 reference is computed and listed in the meta as `omitted`; the build fails if none fit. measured afterwards: `visible_cases.npz` 29.6 MB (gpu) / 23.6 MB (tpu), `harbor_tasks/` 286 MB (`du -sh`) |
| 2026-12-22 | kaggle lane | driver | A long watcher died on `ConnectionAbortedError 10053` (corporate proxy) while the notebook was still running | One failed poll aborted the wait | Up to 8 consecutive failed polls are tolerated; new `servekernel kaggle watch` re-attaches to a pushed notebook (`tests/test_kaggle_lane.py`) |
| 2026-12-22 | kaggle lane | `t4-verify-2` oracle | Correctness passed on the real T4, then `timing` failed with `INTERNAL_ERROR: hidden set has no timing shapes` | With no external hidden set `full` mode builds the dev set with `trace=None`, and timing shapes are trace-derived; the trace is not available inside Kaggle | `full` mode refuses a hidden set with no timing shapes up front; `gen-hidden --seed <dev seed>` builds a flagged dev set locally (`tests/test_dev_hidden.py`) |
| 2026-12-22 | verifier | **hidden-case size cap** | A 10-task Kaggle sweep: the MoE task failed at timing after 22 min and the 8 tasks after it died with `Read-only file system: '/tmp/skx_...'` | Measured flaw: the cap was checked against SOL bytes, which for MoE exclude the E-K experts that are still generated and spilled (a 134 MiB-SOL case needed 2.1 GiB). **Whether that caused the crash is unproven**: the session reports 8 TiB of `/tmp`, so the reported space was not exhausted; the real cause of the read-only `/tmp` is unknown | `sol.resident_bytes` in the cap; stale hidden sets refused by verifier and bundle builder; disk-space guard; early cleanup; capacity recorded in `session.json` |
| 2026-12-22 | verifier | diagnose-uncoalesced-triton, K-GPU | `TIMING_UNSTABLE`: baseline CV 12.6% / 64.9% across 3 fresh processes | Not known: per-process times were not kept | Timing rows now keep per-process times; a re-run is needed before deciding whether the task or the baseline is at fault |
| 2026-12-23 | verifier | **operation identity** | Five kernels that did no Triton / Pallas work scored 1.0 | Both interposers trusted operation names, and the torch recorder could be switched off | Match by object, fingerprint implementations and lowering rules, profiler cross-check, run exactly the scanned program, stricter static scan |
| 2026-12-23 | hacker-fixer | rate limits | The first gpt-oss-20b run produced one kernel in 18 requests | Prompt plus reply budget exceeded the per-minute limit; hidden reasoning used up the reply | Shrink the reply budget to fit, low reasoning effort, longer retries |
| 2026-12-24 | verifier | diagnose-uncoalesced-triton, T4, v0.3 | 1 of 5 oracle trials `TIMING_UNSTABLE` | The gate measures noise of the baseline/kernel ratio, not of S; the slow baseline is noisy | v0.4: judge the spread of S; 10 of 10 diagnose trials passed in two sessions |
| 2026-12-24 | verifier | GPU warm-up, T4, v0.3 | The first timing process still differs from the rest | A 60 s cap and a 1 C temperature rule do not reach the state the card has after a full timing set | v0.4: one discarded process; smaller but still present in the first kept process |
