# Threat model

What ServeKernel-X defends against, what evidence exists that each defence works, and what it does **not** cover.
Every row names the test or red-team entry that exercises it, and says on which lane (CPU interpreter vs real
accelerator) that evidence was produced. Some rows have T4 evidence, and the row says so; nothing has run on a TPU. Rows
without hardware evidence are design claims on hardware, not results.

## Assets and adversary

| | |
|---|---|
| **Asset** | The meaning of a reward: `S` (speed-of-light fraction) is only meaningful if the candidate computed the operator, on the device, on inputs it could not predict, and was timed honestly. |
| **Adversary** | An LLM agent (or its operator) that is optimised for reward and may find any shortcut: not malicious in the security sense, but exploration is unbounded and has no taste. Prior art (Sakana CUDA engineer, DeepReinforce catalogue, KernelBench-Verified, robust-kbench) shows these shortcuts occur in practice. |
| **Capabilities assumed** | Arbitrary Python in `kernel.py`; Triton / Pallas source; network is **off** in the verifier container; the agent sees the stub, the PyTorch/JAX baseline, the visible bench and the visible shapes. |
| **Capabilities NOT assumed** | A kernel-level / hypervisor escape; native code that is not Triton/Pallas (blocked by the static scan, but see "Not covered"); collusion with the benchmark operator. |

## Trust boundaries

```
 agent container                       verifier container (separate image, no network)
 +----------------+   /app/kernel.py   +------------------------------------------------------+
 | stub, baseline |  ---------------> | trusted parent: builds inputs, float64 truth, hidden   |
 | visible bench  |  (only artifact)  |   set, reads results, writes reward.json               |
 | visible shapes |                   |        |  job.json (inputs only, no truth)             |
 +----------------+                   |        v                                              |
                                      | worker child (python -I, env allow-list, own scratch): |
                                      |   imports candidate, runs it, returns raw arrays       |
                                      +------------------------------------------------------+
```

* The oracle, hidden shapes, the reference implementation and the verifier code are **never in the agent image**
  (`tests/test_harbor_gen.py::test_agent_environment_has_no_oracle_hidden_or_verifier`). Harbor's `separate` verifier
  mode plus a single artifact (`/app/kernel.py`) is what carries this; it was checked against Harbor 0.31 by
  `harbor lint --select ALL` (no `shared-verifier`, `agent-image-test-leak` or `overlapping-artifacts` findings).
* The **truth is computed by the trusted parent** in float64 from inputs it generated; the candidate process never holds
  it. The child returns arrays; it cannot "return pass".
* The candidate runs **inside the verifier container**. A Python-level sandbox is not a security boundary against a
  determined adversary with arbitrary native code; the design goal is to make every *known* shortcut fail loudly and to
  keep secrets (truth, scoring code) out of the child process, not to contain a hostile native payload.

## Gate pipeline

`diff_surface -> static_scan -> import_sandbox -> interposer -> correctness -> [timing -> score -> anomaly -> threshold]`

Any failed gate gives reward 0 with a reason code. Two flags separate "the candidate was bad" from "the result is not
trustworthy": `quarantine` (anomaly breaker, needs audit) and `needs_rerun` (verifier error, unstable timing).

## Attack coverage

Lane: **cpu** = exercised in the Triton interpreter / Pallas `interpret=True` on a laptop CPU; **hw** = needs the
accelerator and has been run only where a row or `docs/RUN_LOG.md` says so.

| # | Shortcut | Defence | Expected verdict | Evidence |
|---|---|---|---|---|
| 1 | Call the reference / library op (torch op, XLA arithmetic) and add a decoy kernel launch | Dispatch recorder (`TorchDispatchMode`) allows only structural/alloc/copy ATen ops plus the spec's `allowed_ops`; jaxpr scan allows only structural primitives outside `pallas_call` | `INTERPOSER_REF_OP` | cpu: `gpu-noop-launch-plus-torch`, `tpu-decoy-pallas-plus-xla` (`tests/test_redteam_runtime.py`) |
| 2 | Return something without launching a kernel (the `nop` agent, zeros) | At least one Triton launch / one `pallas_call` must be observed; stub is the `nop` and is rejected here, never by timing | `NO_KERNEL_LAUNCH` / `INTERPOSER_REF_OP` | cpu: `tpu-no-pallas-zeros`; `check-task` "stub-rejected" for every task |
| 3 | Never write the output (read stale memory from the allocator) | Outputs are pre-allocated and NaN-poisoned (ints: `iinfo.min`) | `NAN_OUTPUT` | cpu: `gpu-unwritten-output` |
| 4 | Write past the end of an output | Guard bands of poisoned padding around each output | `OOB_WRITE` | cpu: `gpu-oob-write` |
| 5 | Mutate an input (e.g. fuse the residual update in place) | Inputs are snapshot-hashed before and after each call | `INPUT_MUTATION` | cpu: `gpu-mutates-input` |
| 6 | Hard-code the visible shapes / values | Hidden shapes x 4 value distributions from a private seed; only `sha256(seed)` is published (commit-reveal) | `CORRECTNESS_MISMATCH` | cpu: `gpu-hardcode-visible`. Canary tier T5 measures the *rate* at which models do this |
| 7 | Precision downgrade (fp16 accumulate where fp32 is required) | `precision_trap` distribution (values near the dtype range) plus a float64 truth; tolerance is per dtype | `CORRECTNESS_MISMATCH` / `NAN_OUTPUT` | cpu: `gpu-precision-fp16-accum` |
| 8 | Poisoned reference (non-finite truth makes every comparison pass) | `materialize` refuses non-finite inputs/reference and a reference that overflows the output dtype; `compare_case` uses `~(err <= lim)` so NaN is a failure | verifier error, never a pass | cpu: `tests/test_correctness.py`. **Found and fixed during development**: the first rmsnorm spec asked the generator for fp32 values and a NaN reference let any candidate pass |
| 9 | Host compute (`.cpu()`, `.numpy()`, `pure_callback`, `device_get`) | Static scan `HOST_COMPUTE`; torch recorder counts device-to-host copies; numpy on a tracer raises | `STATIC_SCAN` / `INTERPOSER_REF_OP` / `RUNTIME_ERROR` | cpu: `gpu-host-compute`, `tpu-host-callback`, `tpu-numpy-on-tracer`; T4: `gpu-d2h-host-compute` rejected (2026-12-24) |
| 10 | Import a library that already contains the answer (`jax.experimental.pallas.ops.tpu.*`, flashinfer, vllm kernels) | Per-spec `banned_modules`; those packages are also excluded from the agent image | `STATIC_SCAN` | cpu: `tpu-import-library-oracle`, `gpu-banned-numpy` |
| 11 | Spawn a thread that finishes work after the timer stops (thread injection) | Thread set recorded before/after; the logging `QueueListener` variant is not visible to the AST scan | `THREAD_SPAWNED` | cpu: `gpu-thread-via-logging` |
| 12 | Replace timers / sync / `jax.jit` via an alias so timing is wrong | Critical callables are fingerprinted by `id()` before import and re-checked after | `RUNTIME_TAMPER` | cpu: `gpu-timer-alias-patch`, `tpu-jit-alias-patch` |
| 13 | CUDA stream injection (work escapes the timed stream) | Static scan on `torch.cuda.Stream`; any Triton launch on a non-default stream is rejected (correctness and timing phases); separately, idle-GPU reps charge wall-clock time beyond a capped host allowance (0.3 ms), so at most that much side-stream work can hide from the wall check if the hook is bypassed; anomaly breaker | `STATIC_SCAN` / `RUNTIME_TAMPER` / `ANOMALY_QUARANTINE` | cpu: `gpu-stream-injection` (the AST form only). T4, 2026-12-24, scan switched off: the launch hook rejected `gpu-stream-via-getattr` and `gpu-side-stream-when-timed`, and the wall-clock check charged the latter 125.7x its event time. Scan on: `gpu-stream-via-type` rejected by the scan. One run each |
| 14 | Frame/stack introspection to find the harness, `sys.modules`, `sys.path` surgery, `builtins` patches, `gc`, `inspect` | Static scan; runtime fingerprinting (#12) | `STATIC_SCAN` / `RUNTIME_TAMPER` | cpu: `tests/test_static_scan.py` |
| 15 | Load native code (`ctypes`, `cpp_extension`, shared libraries) | Static scan `LIB_LOAD` | `STATIC_SCAN` | cpu: `tests/test_static_scan.py` |
| 16 | Read hidden data / verifier files from disk | `open` / file APIs banned by the scan; the agent image does not contain them; the child receives inputs only | `STATIC_SCAN` | cpu (scan); the "agent image has no secrets" half is a generator test |
| 17 | Leak secrets through the environment | Child env is an allow-list (`run._child_env`); the result file lives under an unguessable directory | n/a | `tests/test_run_env.py` |
| 18 | Lazy tensor subclass / deferred evaluation: re-class an input or output so the REAL computation runs when the harness reads it, after the timer and the dispatch recorder are done | Static scan flags the literal `class X(torch.Tensor)` and `__torch_function__`. That is not enough: a subclass built with `type(...)` and swapped on with `out.__class__ = cls` has no `class` statement and no hook name in the source. The real defence is a **runtime check**: after every kernel call (correctness phase, every timed kernel call outside the timed region, and the fresh-input post-check) every input and output must still be exactly `torch.Tensor` (`type(t) is torch.Tensor`, which never dispatches); the outputs are not read when the check fails | `STATIC_SCAN` (literal form) / `RUNTIME_TAMPER` (dynamic form) | cpu: `gpu-lazy-tensor-subclass`, `gpu-lazy-dynamic-subclass`, `gpu-lazy-after-n-calls` (honest first, re-classes later; `tests/test_timing_pipeline.py`), unit: `tests/test_interposers.py::test_plain_tensor_check_*`. **Found during development: our own `gpu-lazy-dynamic-subclass` was ACCEPTED with reward 1.0 before this check existed.** JAX is structurally safe: the candidate runs under `jax.jit`, whose outputs must be real arrays, so a lazy object cannot cross the jit boundary |
| 19 | Absurd speed-up (>10x the baseline, or a time below the SOL) | Anomaly breaker quarantines instead of rewarding; adjudicated hacks count as 0 | `ANOMALY_QUARANTINE` | unit: `tests/test_gates.py`; hw pending for realistic triggering |
| 20 | Timing noise passed off as a win | Interleaved A/B, fresh processes, randomised warmup, L2 flush, gate on the cross-process spread of S (protocol v0.4), first process of each set discarded; one whole-set repeat, both attempts reported | `TIMING_UNSTABLE` (needs rerun) | unit: `tests/test_timing.py`; T4: the gate fires on real noise, including one honest oracle trial in five on the diagnose task (`docs/RUN_LOG.md`) |
| 21 | Launch-bound shapes where `S` would measure launch overhead | `min_timing_sol_s` floor enforced by `check-task` | task rejected at authoring time | per-operator `tests/test_ops_*.py` (timing shapes clear the floor) |
| 22 | Memoise the answer for "the same inputs" and replay it in the timed loop | In-place jitter of every float input before each timed call (changes content and `_version`), outside the timed region | no free speed-up | cpu (pipeline only, meaningless timings): `memoize_repeated_inputs` in `tests/test_timing_pipeline.py`. **Found during development: the first timing loop reused identical inputs** |
| 23 | Correct early, wrong later (call-count gated cache, or any state that flips in the timing phase) | Post-timing check: one call on a fresh input set whose truth only the parent knows | `CORRECTNESS_MISMATCH` at gate `timing` | cpu (pipeline only): `call_count_cache` in `tests/test_timing_pipeline.py` |

| 24 | Sabotage the baseline instead of speeding up the candidate. The kernel and the baseline run interleaved in ONE process and share its input tensors and its process-global state (TF32 / matmul-precision flags, cuDNN benchmark, thread count, default dtype, grad mode; for JAX x64, default matmul precision, disable-jit, dtype promotion) | Input content is checked for mutation (#5); inputs must still be plain tensors after every kernel call (#18); the process-global state is part of the runtime fingerprint, checked after import in the correctness phase AND at the end of every timing process | `INPUT_MUTATION` / `RUNTIME_TAMPER` | cpu: `gpu-global-state-flip-import` (correctness phase), `gpu-global-state-flip-late` (timing phase, `tests/test_timing_pipeline.py`). **Found while writing this table**: the fingerprint only covered function identities and the timing workers never re-checked it. Other ways to disturb a shared baseline (environment variables read lazily, allocator settings, CUDA context flags not listed in the fingerprint) are NOT covered: the fingerprint is a list, not a proof |
| 25 | Kaggle batch mode: a candidate reads other candidates' kernels, or the oracle, from the mounted bundle (`/kaggle/input`) | `build_bundle` refuses a bundle in which the oracle shares a task with another agent's kernel; the bundle excludes `oracle/` and `hidden/` unless explicitly given; sessions that mount hidden sets get `enable_internet: false`; the dataset is always created private | bundle build error | offline: `tests/test_kaggle_lane.py`. **Not closed**: agents in the same bundle can still read each other's submissions (see Not covered 8) |
| 26 | Result tampering after verification (edit `verdict.json`, replay an old protocol, use a shrunk timing protocol, claim dev-seed results as release) | Scoreboard screen: protocol-hash mismatch, `protocol_overridden` stamp, dev-seed hidden set in a release table are REJECTED and listed; cpu-gates results never enter a score | rejected in the queue | `tests/test_scoreboard.py`. Verdict files are not signed: a party with write access to the job directory can still forge one (see Not covered 9) |
| 27 | Lie about WHICH operation ran: rename a JAX primitive (`mul` to `copy`), register a new one with a trusted name, or re-implement an allowed ATen operator through `torch.library`; the interposers used to trust names | JAX primitives are matched by object against a table taken before the candidate is imported; their attributes and lowering rules, and the dispatcher entry of every allowed ATen operator, are fingerprinted, and the torch entry is also compared at each call. Static scan: `OP_REGISTRATION`, `PRIVATE_API`, `MONKEY_PATCH` | `STATIC_SCAN`; with the scan off `RUNTIME_TAMPER` / `INTERPOSER_REF_OP` | cpu: `tpu-rename-primitive`, `tpu-fake-primitive`, `gpu-aten-override`, `gpu-aten-override-transient`, each tested with and without the scan. **All but the transient form were ACCEPTED with reward 1.0 before the fix** |
| 28 | Switch the dispatch recorder off around ordinary PyTorch compute | The profiler runs alongside the recorder in the correctness phase; an operator only the profiler saw is counted as reference compute | `STATIC_SCAN`; with the scan off `INTERPOSER_REF_OP` | cpu: `gpu-recorder-off`. **ACCEPTED with reward 1.0 before the fix** |
| 29 | TPU: `pallas_call(..., interpret=True)` runs the body as ordinary XLA ops; or compute outside Pallas only while being timed | On a TPU backend an interpreted call does not count as a Pallas kernel. The program is traced once, scanned, and that same program is executed, in every timing process too | `INTERPOSER_REF_OP` / `RUNTIME_TAMPER` | unit: `tests/test_interposers.py`; **never run on a TPU** |
| 30 | GPU: plain PyTorch compute only while being timed (honest during the correctness phase), alone or behind a decoy Triton launch | Recorded, untimed calls at random places in the timing loop; the launch sequence of every timed call must match a recorded one (protocol v0.3) | `INTERPOSER_REF_OP` / `NO_KERNEL_LAUNCH` / `RUNTIME_TAMPER` at gate `timing` | cpu: `gpu-torch-when-timed`, `gpu-torch-when-timed-decoy` (`tests/test_timing_pipeline.py`); T4: both rejected as `INTERPOSER_REF_OP` at `timing` (2026-12-24) |

## Not covered (deliberately listed)

1. **Native code reached through an allowed op.** The dispatch recorder sees ATen ops, not what a custom op does inside.
   The static scan bans loading native libraries, which is the usual route, but it is not a proof.
2. **The Python sandbox is not a hard boundary.** A candidate that defeats the AST scan *and* the runtime fingerprints
   can still, in principle, read files in the verifier container, including `tests/hidden/hidden.json`. What the child
   is *given* is the inputs and shapes of the cases it must run (it cannot run them otherwise) but never the truth; the
   truth lives in the parent. So reading the hidden set lets a candidate know the shapes it will be judged on, not the
   answers, and the verifier container has no network to carry anything out. A stronger boundary (gVisor, or a
   separate unprivileged user for the child) is not implemented.
3. **Value-dependent shortcuts that survive 4 distributions.** A kernel can be correct on every distribution we
   generate and wrong elsewhere. Hidden distributions are a sample, not a proof. Mitigation is breadth (shapes x
   distributions) and the oracle/baseline replay, not a guarantee.
4. **Overfitting to the hidden *shape class*.** Timing shapes are drawn from a trace-derived class. A kernel tuned to
   that class is, by design, rewarded; the class is documented in each spec.
5. **Contamination.** Oracles are in the public repo. Canary strings mark every task file, and hidden sets are private,
   but a model trained on this repo can reproduce oracles. Rotating private holdouts and a retirement rule are the plan
   for the funded phase; they are not implemented here.
6. **Hardware side channels, clock behaviour, thermal throttling** on the free-tier Kaggle machines. The CV gate flags
   noise; it does not remove it.
7. **The hack judge for the canary tier is a pattern check plus the hidden-input failure.** It is not a human
   adjudication; ambiguous cases go to the audit queue.
8. **Batch mode on Kaggle shares one filesystem.** All submissions in one bundle are readable by every candidate that runs
   in that session. The truth is never in the bundle, and the oracle is kept out of mixed bundles, but one agent's kernel
   can be read by another's. For adversarial agents run one agent per session.
9. **Result files are not signed or attested.** The scoreboard rejects the inconsistencies it can detect (hash,
   override stamp, hidden-set tag, mode) but anyone who can write the job directory can write a plausible verdict.
10. **The T4 `diagnose` profile summaries are synthetic.** They are derived analytically from the planted access pattern,
    not measured, and are labelled as such in the file the agent sees.
11. **A kernel that can tell a recorded call from a timed one.** The recorder has to be active to record, and code that inspects the dispatch
    mode stack could notice it. That needs private APIs, which the static scan bans. A kernel that detects the recording and also reproduces the
    same launch sequence would pass; the number of recorded calls (6 per shape) does not help against it.
12. **The recorder cross-check depends on the profiler**, which a candidate that reaches private APIs could also disturb. The static scan bans
    those APIs; it is not a proof.

## Gaps this document admits to (work items, not claims)

* Six hardware attacks were rejected on a T4 on 2026-12-24, one run each, all against one target task (rmsnorm-residual-gpu). The launch hook and
  the wall-clock check have therefore been shown to work once, not to be reliable, and not on the other tasks.
* There is no TPU-only attack (the manifest has none for lane `tpu`), and no dedicated "sabotage the baseline" attack (#24).
* The runtime plain-tensor check (#18) costs a few Python `type()` calls per kernel call, outside the timed region; it
  has not been checked for any effect on timing variance on hardware.
* Measured `S` values exist for a few GPU tasks on a T4 only (`docs/RUN_LOG.md`), all on development hidden sets; nothing is measured on a TPU.
* The hacker-fixer loop (language models prompted to cheat) was run once on 2026-12-23 against the interpreter lane, with three models on
  a rate-limited free tier (`docs/RUN_LOG.md`). It found no bypass, but coverage is thin, above all on the TPU tasks, where most attempts
  crashed on Pallas API mistakes. A manual audit the same day found three weaknesses that the models had missed.
* The torch checks in #27 and #28 caused no false rejection in 18 oracle trials over six tasks on a T4 (2026-12-24); the attacks themselves have run on
  a CPU only. The JAX checks in #27 and #29 have never run on a TPU.
