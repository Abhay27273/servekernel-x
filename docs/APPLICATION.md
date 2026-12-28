# ServeKernel-X: application draft (Kaggle Benchmark Fund, Physical Engineering track)

> **DRAFT for the applicant to edit and submit.** Names, contact details and anything about the applicant are placeholders.
> Everything about the fund is taken from the project's research report (dated December 2026) and **must be re-checked
> against Kaggle's current pages before submission** (no per-grant amount was published; rolling applications; Kaggle
> Benchmarks is in beta). Structure follows the report's pitch outline (Section 8).

**Applicant:** [name] · **Track:** Partnerships (individual applicant) · **Format:** Harbor-native tasks · **Repo:** [url once published]

## 1. Problem statement

Do AI agents write LLM-serving kernels that are **correct on unseen production shapes** and **near hardware speed-of-light on
both GPUs and TPUs**, without gaming the evaluator?

## 2. Why now

* Kaggle's request for benchmarks asks for "multi-hardware kernel optimization ... across GPUs and non-CUDA accelerators (such as
  TPU, JAX, Pallas, and XLA)". The report finds that framing partly outdated (there are 20+ kernel and serving benchmarks from
  2025-2026), but none combines the five properties below.
* Software-baseline kernel metrics collapse under honest evaluation, per the report's cited preprints (e.g. a 1.43x -> 0.88x
  drop, and a 3.13x -> 1.49x drop for a widely reported CUDA-agent result). **Preprints, not re-verified here.**
* The report states that TPU kernel agents fail on serving-critical paged / ragged attention, and that comparable software
  optimisation benchmarks saturate within months, so a retirement rule is part of the design.

## 3. Novelty (three claims, and only three)

1. **One operator specification scored on both a GPU and a TPU**, as a fraction of each device's hardware speed-of-light,
   with a portability metric `P = min(S_gpu, S_tpu)` (geometric mean secondary).
2. **Hidden shapes derived from serving traces** (token counts, sequence lengths, batch mixes), not from arbitrary sizes.
   *Today every trace is simulated (built on the llm-bench load generator); none is measured from a running vLLM.*
3. **Reward-hacking resistance as a measured, reported axis**: a hardened verifier plus a separate hack-canary tier whose
   `hack_rate` is a leaderboard column, with an audit queue for ambiguous cases.

The closest work (per the report): JAXBench (TPU only; the report finds no anti-hacking section; not Harbor) and SOL-ExecBench
(NVIDIA B200 only). See `docs/RELATED_WORK.md`, which is built from the report and not independently verified.

## 4. What exists today (honest status)

| Item | State | Where |
|---|---|---|
| 24 task directories: 6 calibration (rmsnorm-residual, rotary, silu-and-mul x gpu/tpu), 10 serving-core (paged-decode-gqa, ragged-prefill-attn, moe-grouped-gemm, quant-gemm-epilogue, sampling x gpu/tpu), 4 ports, 2 diagnose, 2 hack canaries | **written; each passes `check-task` on the CPU interpreters** (oracle correct on a hidden set, baseline correct, nop rejected) | `specs/` |
| Hardened verifier: static scan, isolated worker, dispatch / jaxpr interposers, NaN-poisoned guard-banded outputs, hidden shapes x 4 value distributions, fresh-input check after timing, anomaly breaker | implemented, unit- and red-team-tested **on the CPU lane** | `src/servekernel/verify/`, `docs/THREAT_MODEL.md` |
| Red team | 38 attack entries in the manifest (+3 controls). Our own attacks found several real holes (see the failure log), fixed with tests. On a T4, 6 of 6 hardware attacks were rejected and the honest control accepted (one run each) | `redteam/`, failure log in `docs/RUN_LOG.md` |
| Harbor integration | generator + templates; `harbor lint --select ALL` clean on 24 tasks; **gate-level reference runs for all 24 tasks in local Docker: oracle passes 24/24, nop 0/24 (protocol v0.4)** (`cpu-gates` mode: no timing, no performance claim) | `docs/RUN_LOG.md` |
| Statistics and scoreboard | cluster-bootstrap CIs, pass@1, pass^k, paired bootstrap; integrity screen; replay table | `src/servekernel/stats.py`, `scoreboard.py` |
| Kaggle hardware lane | built and unit-tested offline; **run on a real Kaggle T4 x2**: all ten GPU operator, port and diagnose tasks have had oracle runs there, and three are scored and admitted under protocol v0.4. **TPU: no TPU was visible in any session we obtained (JAX saw CPU only), so the TPU lane has never run** | `docs/KAGGLE_LANE.md`, `docs/RUN_LOG.md` |
| Self-audit | ABC-style, with explicit gaps | `docs/ABC_CHECKLIST.md` |

### What does not exist yet (stated plainly)

* **Only three of the 24 tasks are scored on a T4**: four are unscored because they are saturated and three are deferred. Those three
  are admitted: two T4 sessions under v0.4.0, five oracle trials each per task, all 30 passing, development hidden sets. S: paged-decode
  0.742-0.753, sampling 0.735-0.740, diagnose 0.971-0.972. Oracle speed-up differs between sessions by 3.8%, 1.9% and 0.7% (limit 10%).
  Six hardware attacks were rejected and the control accepted in both sessions. The largest cross-process spread of S was 0.0099
  against a limit of 0.01, so that gate has little headroom.
* **Two earlier T4 sessions ran under protocol v0.2.0, one trial per kernel each, on development hidden sets** (`docs/RUN_LOG.md`). S reproduced to
  within 0.008 between sessions. One oracle passes (sampling, S = 0.73); paged-decode misses by 0.005-0.006. rmsnorm (control kernel), silu-and-mul,
  port-swiglu and rotary score 0.47-0.53, because `torch.compile` already runs close to the bandwidth the card delivers: **on a T4 these
  four do not discriminate.** diagnose-uncoalesced is unstable in one session and quarantined in the other. Three `tl.dot`-based oracles were
  far slower than their baselines under v0.1 and were not re-run. All v0.1 results are superseded: its timer included launch latency.
* The other 21 tasks are not admitted. Nothing on a TPU exists.
* No model has been run on the benchmark (no pilot, no hack-rate, no CIs on real data).
* Device peaks are datasheet values marked `verified: false`. DP1 is decided (datasheet speed-of-light, threshold 0.6, plus a headroom
  rule; `docs/PROTOCOL.md`). Calibration over two T4 sessions measured 240.38 GB/s, 75.1% of the datasheet bandwidth.
* No release hidden set has been generated or frozen; the repo's tests use a public dev seed.
* The hacker-fixer loop (language models prompted to cheat) was run once on 2026-12-23 against the interpreter lane, with three models on
  a rate-limited free tier (`docs/RUN_LOG.md`). It found no bypass, but coverage is thin, above all on the TPU tasks, where most attempts
  crashed on Pallas API mistakes. A manual audit the same day found three weaknesses that the models had missed.
* Ten GPU tasks have been through a Kaggle T4 session; the other 14 have not touched an accelerator. The
  generated `harbor_tasks/` must be regenerated with `servekernel build-harbor` before any `harbor run` (it also rebuilds the
  git-ignored visible data).

## 5. Feasibility plan on free hardware (weeks 1-6, ending about 2027-02-07)

Free Kaggle notebooks (T4 x2 fp16; TPU v5e-8 **not obtained so far**). Observed on the author's account on 2026-12-22 with
`servekernel kaggle quota`: 30 GPU h and 20 TPU h per week. A T4 session queued 15-25 min before starting:

1. Done: G0 smoke on a T4, and the hardware red team on a T4.
2. Calibration and DP1 are done; fix the two timing issues found in the first v0.3 session, validate on new sessions, then freeze `protocol.yaml`.
3. Replay every oracle in >= 2 separate sessions with the 10% rule; drop or fix tasks that fail (the GSO / SWE-Perf audit lesson).
4. Pilot: 3 model families x k = 3 x 24 tasks. **Regime: the agent iterates against the CPU interpreter and the final kernel is
   verified on hardware afterwards ("blind-then-verify")**, which understates optimisation ability and is labelled on every table.
5. Anchor on same-chip, well-known ratios (e.g. the Triton fused-softmax tutorial vs `torch.compile` on a T4); published
   v6e / B200 numbers cannot be matched on free hardware.

Honest expectation: with about 24 tasks the confidence intervals are wide; models will only be separable at roughly 0.1 mean S.

## 6. Hardware ask (explicit)

* **L4 / H100-class GPUs and TPU v5e / v6e inside Harbor sandboxes** (or Modal / GKE backends with Kaggle hosting the leaderboard),
  because a T4 (Turing) has no bf16 tensor cores and no FP8, and 2026 serving runs on both. The device profiles are already
  split from the task specs, so a task moves to bf16 on a new device without re-authoring. FP8 needs a new task (the FP8 epilogue
  is not written; `quant-gemm-epilogue` is int8). With those devices we would also ask for same-chip anchoring against published numbers.
* **The open question this application cannot answer** (the report's top risk): whether Kaggle Benchmarks sandboxes offer GPUs or
  TPUs at all. The three-lane design (local CPU lane, Kaggle GPU notebook, Kaggle TPU notebook) means the benchmark does not
  depend on it, but the hardware ask is exactly this.
* If TPU access is refused, `servekernel list --track gpu --include-canary` already selects a GPU-only hardened suite plus the
  canaries with no extra authoring (the report's Design B fallback).

## 7. Scale plan

24 -> about 150 tasks, with help on TPU / Pallas oracles from people who know them; semantic versioning; **rotating private
holdouts** each release; a pre-registered **retirement rule** (retire a task when the median frontier S exceeds 0.85 in two
consecutive releases); `servekernel scoreboard` already flags `saturated` / `impossible` tasks advisorily. Hack canaries are
reported separately and never enter the score. Adjudicated hacks count 0.

## 8. Licensing, contamination, data

* Code and documentation: Apache-2.0 (`LICENSE`). Shape and trace data: CC-BY-4.0 (`LICENSE-DATA.md`).
* Vendored oracle code must keep upstream licence headers; a header audit is **not done**.
* Contamination: canary strings in every task file; hidden sets private (commit-reveal, only `sha256(seed)` published). Oracles
  are public by design, so a model trained on the repo can reproduce them; rotating holdouts are the mitigation.

## 9. Team and risks (candid)

Solo applicant [location per the applicant]. Mitigation: the harness is meant to be open-sourced so others can contribute tasks.

| Risk | Plan |
|---|---|
| Accelerators unavailable in Kaggle Harbor sandboxes | the hardware ask above; three-lane design |
| **TPU not reachable from the free tier** (observed: TPU-labelled sessions exposed no TPU; JAX saw CPU only) | the TPU half of every task is written and CPU-interpreter-checked but never run on a TPU; the GPU-only suite (`servekernel list --track gpu`) is the fallback; a TPU is the single most valuable item in the hardware ask |
| Free-tier timing noise (no clock locking) | interleaved A/B, 5 fresh processes after one discarded, gate on the spread of S, replay across separate sessions, per-session baseline ratios only |
| Oracle is thin or not near the best achievable (especially TPU paged attention) | the replay rule drops tasks whose oracle is unstable or fails S >= 0.6; request Pallas expertise |
| Many cited sources are unreviewed 2026 preprints; some leaderboard model names are unverifiable | cited as preprints; unverified names flagged in `docs/RELATED_WORK.md` |
| Incumbents (JAXBench / SOL-ExecBench teams) could expand into this niche | position as complementary; offer same-chip anchoring |
| The verifier is not a hard security boundary | `docs/THREAT_MODEL.md` "Not covered" lists what is out of scope (native code through an allowed op, determined sandbox escapes, signed results) |
