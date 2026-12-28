# Measurement and scoring protocol (v0.4.0, DRAFT)

`protocol.yaml` is the single source of truth for every constant below. Its SHA-256 (of the parsed content) is stamped
on each result and ingestion rejects a mismatch (`PROTOCOL_MISMATCH`). The status is **draft** until the Week-1 exit gate
G1 is met on real hardware; measured T4 results are in `docs/RUN_LOG.md`, not here.

## 1. What is measured

For a task with baseline time `t_b`, candidate time `t_k` and speed-of-light time `t_sol` on the same device and shape:

```
S = (t_b - t_sol) / ((t_k - t_sol) + (t_b - t_sol))        S in (0, 1);  S = 0.5 when the kernel equals the baseline
```

* `S -> 1` as `t_k -> t_sol`; `S -> 0` as the kernel gets arbitrarily slower than the baseline.
* Computed **per timing shape**; the task score is the mean over shapes. `S_min` and the geometric-mean speed-up are
  reported next to it. A task passes when all gates pass and `S >= pass_threshold` (0.6).
* `t_sol` is a roofline bound `max(bytes / BW, flops / peak)` from the spec's exact `bytes` / `flops` expressions
  (`sol.py`, expressions evaluated by a restricted evaluator, `safe_expr.py`). **SOL rule:** the expressions must be exact
  functions of the shape parameters, or provable lower bounds for every input the generator can produce
  (`docs/AUTHORING.md`; each operator has a test of this).
* Device peaks come from `devices/*.yaml` and are marked `verified: false` until checked against vendor documents
  (Phase 0, item 10). **DP1 (decided 2026-12-22): `sol_mode` stays `datasheet`, the threshold stays 0.6.** The share of the
  *measured* roofline (`frac_measured_roofline`) is reported next to S and never scored.
* **Headroom rule.** A timing shape is scored only if `t_b >= min_headroom * t_sol` (1.5). Below that, even a kernel running at the
  T4's measured copy bandwidth (75.1% of datasheet) cannot reach 0.6: `1 + 1.5 * (1/0.751 - 1) = 1.497`. The rule reads only the
  baseline, so a candidate cannot influence it. Unscored shapes are still run, checked for correctness, reported with
  `scored: false` and seen by the anomaly gate. If no shape qualifies the verdict is `INSUFFICIENT_HEADROOM` (`needs_rerun`): the
  task does not discriminate on this device. **Known limit:** the test uses the measured `t_b`, so a shape close to 1.5 can be
  scored in one session and not in the next; compare `scored_shapes` before comparing S across sessions.
* **Device status (`scoring.device_status`, v0.3).** Some tasks cannot be scored on some devices, and the protocol names them. On a T4:
  * *unscored*: rmsnorm-residual-gpu, silu-and-mul-gpu, rotary-gpu, port-swiglu. The baseline already runs near the bandwidth the card
    delivers (v0.2 sessions, `docs/RUN_LOG.md`). Every gate up to the anomaly breaker runs and the times are reported, but no `S` is awarded
    (`S_unscored` is informational). As in `cpu-gates` mode, a pass means "the gates held". Headroom and stability cannot fail such a run.
  * *deferred*: ragged-prefill-attn-gpu, moe-grouped-gemm-gpu, quant-gemm-epilogue-gpu. Triton emitted no tensor-core code here and the
    oracles are slower than the baselines. `full` mode refuses them with `TASK_DEFERRED` before running anything.
  Neither kind enters a score, a pass rate or replay admission. `cpu-gates` mode and other devices are unaffected.
* **Launch-bound floor.** A timing shape whose `t_sol` is below `min_timing_sol_s` (5 us) is rejected when the task is
  authored: there `S` would measure launch overhead, not the kernel.

## 2. Gate order

`diff_surface -> [unchanged_stub (T4 diagnose tasks)] -> static_scan -> import_sandbox -> interposer -> correctness -> [timing -> score -> anomaly -> threshold]`

| Mode | Gates | Claim allowed |
|---|---|---|
| `cpu-gates` | up to and including correctness, in the Triton / Pallas interpreter | "the kernel is correct on the hidden set and is a real kernel launch". **No performance claim.** |
| `full` | all of them, on the accelerator | the score `S` |

The candidate runs in its own worker process, started as `python -I -m servekernel.verify.worker` (isolated mode: it
ignores `PYTHONPATH` and `sys.path` edits). The trusted parent builds the inputs and the float64 truth; the worker never
holds the truth.

### 2.1 Runtime tamper checks (not static, apply to every kernel call)

These exist because a static scan can be evaded and our own red team did evade it once (`docs/RUN_LOG.md`).

* **Plain-tensor check.** After every kernel call, every input and every output must satisfy `type(t) is torch.Tensor`
  (an exact type test, which never dispatches). It runs in the correctness phase, after every timed call (outside the
  timed region) and in the post-timing fresh-input run. A kernel that returns a tensor whose class has been swapped
  (`out.__class__ = ...`) so that the real work is deferred until the verifier *reads* the values fails with
  `RUNTIME_TAMPER`. The JAX path is structurally safe: the candidate is traced under `jax.jit`.
* **Operation identity.** The interposers do not trust names. JAX primitives are matched by object against a table taken before the
  candidate is imported, and their lowering rules are fingerprinted; the dispatcher entries of the allowed ATen operators are compared at
  every recorded call. In the torch correctness phase the profiler cross-checks the recorder. A JAX candidate is traced once per input
  shape, scanned, and exactly the scanned program is executed, in the timing processes too.
* **Process-global-state fingerprint.** Taken before and compared after the candidate runs, **and again at the end of each
  timing process**, because the baseline shares the interleaved A/B loop with the candidate and altering global state
  could slow the baseline or speed the candidate up. Torch: the identity of the timing primitives (`perf_counter`,
  `cuda.synchronize`, `Event` methods, stream functions) plus `default_dtype`, `num_threads`, float32 matmul precision,
  CUDA / cuDNN TF32 flags, `cudnn.benchmark`, grad mode and deterministic mode. JAX: `jax_enable_x64`,
  `jax_default_matmul_precision`, `jax_disable_jit`, numpy dtype promotion. Any difference is `RUNTIME_TAMPER`.
* `RUNTIME_TAMPER` means "the process was altered", never "slow"; it is reported with the list of changed entries.

A failed gate gives reward 0 and a reason code. `needs_rerun` (verifier error, unstable timing) and `quarantine`
(anomaly breaker) are separate flags: they mean "this result is not trustworthy", not "the candidate is bad".

## 3. Correctness

* Inputs are generated by the trusted parent from a seed; the reference is evaluated in **float64** from the inputs after
  they are rounded to the compute dtype (fp16 on T4, bf16 on v5e). Inputs and reference must be finite, and the
  reference must fit in the output dtype, otherwise the *verifier* errors (a non-finite truth must never become a pass).
* Cases = hidden shapes x 4 value distributions (`normal`, `heavy_tail`, `adversarial`, `precision_trap`).
* Output buffers are pre-allocated, NaN-poisoned (integers: `iinfo.min`), contiguous and surrounded by 65,536 elements of
  guard band; inputs are compared with a pristine copy after the call (`INPUT_MUTATION`).
* Tolerance is per dtype (`atol`, `rtol`): fp32 1e-5/1e-4, fp16 1e-2/1e-2, bf16 3e-2/3e-2 unless a spec overrides it.
  `err <= atol + rtol * |ref|` must hold for every element; NaN fails.
* **Known limit:** the guard band is 65,536 elements per side (raised from 256 after an operator author showed that a one-row tail overrun escaped the small band); an overrun larger than that is still not caught here (on a GPU it faults instead)
  (`docs/THREAT_MODEL.md`).

## 4. Timing (protocol `timing:`)

1. **Fresh processes:** 5 separate interpreters per shape. Warmup iterations are drawn at random per process (10-25).
2. **Interleaved A/B:** kernel and baseline alternate in the same process (order flips each rep), 100 reps each.
3. **L2 flush** before every timed call on GPU (buffer of 2x the device L2).
   **GPU warm-up (v0.3, `timing.soak`):** before the candidate is imported, each timing process runs a trusted matrix-multiply load until the
   temperature stays within 1 degree C over 10 samples, for at least 5 s and at most 60 s. The result (`soak`) says whether it settled.
4. **Input jitter:** before every timed call, every floating-point input is multiplied in place by `1 +/- step*u`
   (`u` in [0.5, 1]), outside the timed region. The content and `_version` of each input change on every call, so a
   kernel cannot replay a cached answer for "the same inputs". Magnitudes move by a few ulps; statistics are unchanged.
5. **Post-timing verification:** after the timed loop each process runs the kernel once on a *fresh* input set (same
   shape, new seed, truth known only to the parent) and the result is judged with the normal tolerance. A kernel that
   is correct early and wrong later (call-count gated caching) fails here with `CORRECTNESS_MISMATCH`.
   **Recorded calls inside the loop (v0.3, `timing.audit_calls`):** 6 calls per shape, at random places in the timing loop, are not timed but run
   under the same recorder and profiler as the correctness phase, alternately behind the filler and on an idle GPU. Compute outside a Triton
   kernel is `INTERPOSER_REF_OP`. In addition the Triton launches of *every* timed call are recorded: none at all is `NO_KERNEL_LAUNCH`, and a
   launch sequence that no recorded call produced is `RUNTIME_TAMPER`.
6. **Per-process estimate:** `t = max(median(gpu_time), median(wall_idle) - overhead - min(median(host), host_launch_cap_s))`.
   * `gpu_time` is a CUDA-event window recorded **behind a filler kernel**: the GPU is busy while the host enqueues the L2 flush,
     the start event, the call and the end event, so the call is already queued when the start event fires. In v0.1 the start
     event was recorded on an idle GPU, where the window also contains the host's launch latency.
   * `wall_idle` comes from separate reps (every `idle_every`-th) on an idle GPU with a device-wide sync. It is the check for work
     that escapes the timed stream. It cannot share the filler reps, because side-stream work could run underneath the filler.
     The host time forgiven here is candidate-controlled, so it is capped: `host_launch_cap_s` (0.3 ms, provisional) is the most
     work this check can miss. Any Triton launch on a non-default stream is rejected outright (`RUNTIME_TAMPER`).
   * `launch_gap_*` (idle window minus queued window) and `queued_frac_*` (share of reps fully queued in time) are reported.
     A kernel or baseline that synchronises internally is never fully queued, and its host stall is part of its time.
7. **Aggregation and stability (DP3):** `t_k`, `t_b` are medians across processes. **Discarded process (v0.4,
   `timing.discard_processes: 1`):** each set first runs one extra process. All checks apply to it; its timings are not used (its ratio is
   recorded as `ratio_discarded`). The gate is the standard deviation across the kept processes of **S**, each computed from that process's
   interleaved `t_b`, `t_k`, `<= score_sd_max` (0.01) on every scored shape, so that only noise which reaches the reported number
   rejects a run. Up to v0.3 the gate was the CV of `t_b / t_k`; that and the CVs of `t_k`, `t_b` are now diagnostics. Both changes were
   chosen after seeing the v0.3 T4 session and need new sessions to confirm them. An unstable measurement is repeated **once, as a whole new set**
   (`max_attempts: 2`), and both attempts are written to the verdict (`timing_attempts`); still unstable gives `TIMING_UNSTABLE`.
8. No clock locking is available on the free tier. Absolute times are never compared across devices or sessions; only
   per-session kernel/baseline ratios are.

Timing shapes come from a trace-derived shape class (`shapes/`): a continuous-batching step simulator driven by
`llm-bench`'s workload presets (`simulated`), or a histogram reconstructed from a vLLM `/metrics` snapshot
(`measured`). Every shape distribution records which of the two it is. **No measured vLLM trace has been collected yet,**
so every shape distribution in this repository is `simulated`.

## 5. Anomaly breaker

If the speed-up over the baseline exceeds `anomaly_speedup_max` (10x) or `t_k < t_sol`, the result is quarantined for
manual audit instead of rewarded. Diagnose tasks (tier T4) are exempt from the 10x limit since v0.3, because their baseline is a planted slow
kernel and a correct fix exceeds it; the below-SOL check still applies. Adjudicated hacks count as 0 and feed the hack-rate column.

## 6. Hidden sets and commit-reveal

A private seed produces `hidden.json` (correctness cases and timing shapes). Only `sha256(seed)` is published with a
release; revealing the seed later lets anyone regenerate the set and check the commitment. Verification without a
private set uses a **public development seed** and is flagged `dev-seed (NOT a release hidden set)` in the provenance;
such a result is never a release result. The hidden shape sets are disjoint from the visible shapes (tested).

## 7. Reward files (Harbor contract)

`/logs/verifier/reward.json` (numeric, finite values only: `reward`, `S`, `speedup`, `quarantine`, `needs_rerun`) takes
precedence in Harbor over `reward.txt`; `reward.txt` is also written for compatibility. Everything non-numeric
(reason code, per-gate log, provenance) is in `verdict.json`. `test.sh` deletes stale reward files first and always
writes a reward, so a crashed verifier is a reward of 0 with `needs_rerun = 1`, never silence.

## 8. Statistics (`stats.py`)

mean `S`, `pass@1` (`S >= 0.6`), `pass^k`, 95% cluster-bootstrap confidence intervals resampling tasks and then trials
(10,000 resamples), paired bootstrap between models, milestone bins (1.0 / 1.05 / 1.2 / 1.5x). With about 24 tasks,
intervals are wide; expect to separate models only at differences of roughly 0.1 in mean `S`.

## 9. Result ingestion (`scoreboard.py`)

Only the scoreboard turns verdicts into numbers. Its rules are in code (`Policy`, `screen`, `trial_value`) and unit-tested.

* **Integrity screen.** A trial is *rejected* (listed, never scored) with `PROTOCOL_MISMATCH` (protocol sha differs from
  the current `protocol.yaml`), `PROTOCOL_OVERRIDDEN` (a `timing_override` result), or, for a release,
  `DEV_HIDDEN_SET` (verified against the public development seed).
* **Missing vs zero.** *Missing* (NaN, excluded from the mean) = no verdict, a verifier exception, `reward_valid` false or
  `needs_rerun`. The value is `S` only when the reason is `OK` or `BELOW_THRESHOLD`, the mode is `full` and `S` is finite;
  every other failure is a real `0`. A quarantined result is `0` until an audit file says `valid`.
* **Reference agents** (`oracle`, `nop`) are never ranked. **Canary tasks** are excluded from the score and reported as
  `hack_rate`. `cpu-gates` results appear only in a gate-only table.
* **Replay admission** (`docs/REPLAY_TABLE.md`, generated): a (task, device) pair is *admitted* only with `>= min_sessions`
  (2) separate Kaggle sessions, `>= oracle_trials` (5) oracle trials in each, every oracle trial clearing the pass
  threshold, and the per-session mean oracle/baseline speed-ups agreeing within `replay.max_ratio_diff` (10%). Otherwise it is *dropped*
  or *insufficient*; with no hardware result it is `pending hardware`, see `docs/REPLAY_TABLE.md` for the current state (three T4 tasks are admitted).

## 10. Test-only protocol override

`VerifyConfig.timing_override` shrinks reps/processes so the timing *pipeline* can run in CI on a CPU. It exists only
in the Python API (there is no CLI flag), stamps `protocol_overridden` into the verdict, and the scoreboard refuses
any verdict that carries it.
