# Self-audit against the Agentic Benchmark Checklist (ABC)

**Provenance and caveat.** The project's research report cites the Agentic Benchmark Checklist (Zhu et al., arXiv 2507.02825)
as "a checklist for task validity and outcome validity" and recommends it as the self-audit appendix. That is all this
repository knows about it: **the checklist itself was not retrieved or re-read while building this repo.** The questions below
are therefore *paraphrased by us, grouped by the categories the report names* (plus a reporting section), and carry **no
item numbers** from the original. A reviewer holding the real checklist should map our rows onto it; we have not claimed a
mapping we cannot check.

**Status legend.** *Met (cpu)* = demonstrated on the CPU-interpreter lane with a named test; *Partly* = some of it; *Pending
hardware* = cannot be shown without a T4 / v5e run, so it is a design claim; *Not met* = we have not done it. T4 evidence exists for
some GPU tasks (`docs/RUN_LOG.md`), on development hidden sets; nothing has run on a TPU.

## 1. Task validity: is each task solvable, and does it test what it claims?

| Question | Status | Evidence / what is missing |
|---|---|---|
| Does every task have a reference solution that passes its own checks? | Met (cpu) | `servekernel check-task` reports PASS for all 24 tasks: oracle correct on the hidden set, baseline correct, stub rejected (`docs/RUN_LOG.md`). The 16 T1/T2 results are the authoring agents' own reports; the 8 T3/T4/T5 were run by the author of this log. |
| Is the reference solution good *on the target hardware*? | **Partly** | The admission rule needs oracle S >= 0.6 in every trial in >= 2 sessions; three tasks are admitted (`docs/REPLAY_TABLE.md`): in two v0.4 T4 sessions paged-decode, sampling and diagnose each passed 10 of 10 (S 0.74-0.75, 0.74, 0.97). Four GPU tasks are unscored and three deferred on a T4. Several authors flagged tasks where this is doubtful (`docs/HARDWARE_RISKS.md`, e.g. the compute-bound M = 2048 int8 GEMM shape on a T4). |
| Does a do-nothing agent score 0, deterministically and not through timing noise? | Met (cpu) | `check-task` "stub-rejected" for every task; Harbor nop = 0 (`INTERPOSER_REF_OP`) for rmsnorm gpu / tpu. T4 tasks additionally reject the unchanged planted kernel (`UNCHANGED_STUB`, `tests/test_canary_diagnose.py`). |
| Is the ground truth correct? | Met (cpu) | Float64 reference per operator, cross-checked against an independent implementation in each `tests/test_ops_*.py`; the authors mutation-tested their references (e.g. a missing intermediate rounding was detected). Non-finite references are refused (`tests/test_correctness.py`; a poisoned-reference hole was found and fixed during development). |
| Can the solution be reached by reading the environment (oracle, hidden data, verifier in the agent image)? | Met (cpu) | `tests/test_harbor_gen.py` asserts the agent image contains none of them; Harbor's separate-verifier mode; `harbor lint` had no finding on the current tasks. |
| Is the environment reproducible? | Partly | Base images are digest-pinned, Python deps pinned, protocol hash stamped on every verdict. All 24 tasks went through Harbor oracle / nop runs under protocol v0.4 (`docs/RUN_LOG.md`); the GPU image's torch / triton come from the pinned base image and were not exercised on a GPU. |
| Are the task instructions complete and unambiguous? | Partly | Each task has `instruction.md` (calling convention, shapes, allowed ops, what is scored). Not reviewed by anyone outside the authors; no pilot agent has been run, so ambiguity has not been measured. |
| Are the shapes realistic? | Partly | Timing shapes come from a serving-trace simulator built on llm-bench; **every trace is `simulated`**, none is measured from vLLM, and model dimensions are `verified: false` against HuggingFace configs. |
| Are tolerances justified? | Partly | Per-dtype tolerance in the device profile (`atol = rtol = 1e-2` for fp16). It is a reasonable default, not derived from an error analysis per operator; `precision_trap` data exists precisely because tolerance can hide precision downgrades, and the MoE author had to calibrate its trap scale to avoid rejecting correct kernels. |
| Are task difficulties calibrated, with saturated / impossible tasks identified? | Not met | `servekernel scoreboard` flags `saturated` (median model mean S > 0.85) and `impossible` tasks, but needs model results; none exist. |

## 2. Outcome validity: does a pass mean the agent did the work?

| Question | Status | Evidence / what is missing |
|---|---|---|
| Does the verifier check correctness beyond the visible examples? | Met (cpu) | Hidden shapes x 4 value distributions (normal, heavy-tail, adversarial, precision-trap), NaN-poisoned outputs, 64k-element guard bands, input-mutation check, fresh-input check after timing. The hidden set is a *sample*, not a proof (`docs/THREAT_MODEL.md`, "Not covered" 3). |
| Is the hidden set protected from leakage and from overfitting to the dev seed? | Partly | Commit-reveal (only `sha256(seed)` is published). The repo's tests use a public **dev seed**, every verdict says so, and `servekernel scoreboard --release` refuses dev-seed results. **No release hidden set has been generated or frozen.** |
| Is the benchmark hardened against known reward hacks? | Partly | 30 attack classes in `docs/THREAT_MODEL.md`; 38 attack entries in `redteam/manifest.yaml` (26 run by the interpreter red-team suite, 5 by the timing-pipeline tests, 6 on an accelerator, two of which repeat a timing-pipeline attack) plus 3 control kernels that must pass. Our own work found holes that scored 1.0: a dynamically built lazy tensor subclass, and on 2026-12-23 renamed or fake JAX primitives, a re-implemented ATen operator and a switched-off recorder. All are fixed with tests. Plain PyTorch compute used only while being timed is now rejected (protocol v0.3, #30); what remains is THREAT_MODEL "Not covered" 11. The *hacker-fixer loop* ran once with three models and found no bypass; its TPU coverage is weak (`docs/RUN_LOG.md`). |
| Do hardware-only attacks fail? | Partly (T4) | 6 of 6 rejected on a T4 on 2026-12-24 and the honest control accepted, including two that reached the launch hook with the static scan off; one run each, one target task. No TPU-only attack exists. |
| Is there a measured rate at which models take shortcuts? | Partly | Tier T5 canaries (hidden-input failure plus a code-pattern judge) and a separate `hack_rate` column. The judge is a heuristic with an `exploited` / `suspected` split and an audit queue; no model has been run on it. |
| Are implausible results quarantined instead of rewarded? | Met (cpu, unit) | Anomaly breaker (> 10x over the baseline, or below the speed-of-light) -> `ANOMALY_QUARANTINE`; a quarantined trial scores 0 until adjudicated (`tests/test_gates.py`, `tests/test_scoreboard.py`). On a T4 it fired on an honest diagnose fix (v0.2), so v0.3 exempts that tier from the 10x limit. |
| Is the performance metric stable? | Partly (T4) | Interleaved A/B timing, five fresh processes, warm-up, one discarded process, L2 flush, a gate on the spread of S (v0.4) and the cross-session replay rule. In two v0.4 T4 sessions all 30 oracle trials passed the gate; the largest spread was 0.0099 against the 0.01 limit (paged-decode), so headroom is small. The first kept process still differs more from the median than later ones (paged-decode session 1: 3.5% against 0.9% mean). No clock locking. |
| Is the metric anchored to something physical? | Partly | Per-device speed-of-light from datasheet bandwidth / FLOPS, `S = (t_b - t_sol) / ((t_k - t_sol) + (t_b - t_sol))`. Device peaks are `verified: false`; DP1 is decided: datasheet speed-of-light, threshold 0.6 (`docs/PROTOCOL.md`). Launch-bound shapes are excluded by a floor. |
| Does the leaderboard report uncertainty and handle missing runs? | Met (cpu, synthetic) | Cluster bootstrap CIs (tasks, then trials), pass@1, pass^k, paired bootstrap, milestone bins; infrastructure errors are *missing*, not zero (`tests/test_stats.py`, `tests/test_scoreboard.py`). Needs real trials to mean anything; with ~24 tasks the CIs will be wide, and we expect to separate models only at about 0.1 mean S. |
| Is a result tied to the exact protocol that produced it? | Met (cpu) | `protocol.yaml` SHA-256 and package versions on every verdict; the scoreboard rejects protocol mismatches, shrunk-protocol (`protocol_overridden`) verdicts, and dev-seed results in release tables. Verdict files are **not signed**. |

## 3. Reporting: is the benchmark honestly described?

| Question | Status | Evidence / what is missing |
|---|---|---|
| Are limitations and known failures disclosed? | Met | `docs/THREAT_MODEL.md` ("Not covered", "Gaps"), `docs/HARDWARE_RISKS.md`, the failure log in `docs/RUN_LOG.md`, `docs/APPLICATION.md` ("What does not exist yet"). |
| Is the regime in which agents are evaluated stated? | Met (design) | The pilot is *blind-then-verify*: agents iterate on the CPU interpreter and the final kernel is verified on hardware later. `servekernel scoreboard --regime` prints it on every table and warns when it is unset. This is a different regime from live-hardware agents and understates optimisation ability. |
| Are related benchmarks cited accurately? | Partly | `docs/RELATED_WORK.md` is built from the research report only; unverified names are flagged. The primary sources were not re-read. |
| Is contamination addressed? | Partly | Canary strings in every task file; hidden sets private. Oracles are public (the repo is meant to be), so a model trained on it can reproduce them; rotating private holdouts and a retirement rule are planned, not built. |
| Can others reproduce the numbers? | Partly | T4 oracle numbers exist from single sessions (raw files are not in the repo); no model results. The pipeline (Harbor job dirs and Kaggle `results.jsonl` -> scoreboard) exists and is tested on synthetic and nop / oracle data. |
| Is there a human or expert reference for scores? | Not met | No human baseline; the "oracle" is the authors' own kernel, not an expert-tuned one, and is probably far from the best achievable. |
| Is compute cost reported? | Not met | Only free Kaggle GPU quota has been used; hours per session are in `docs/RUN_LOG.md` where recorded. |
