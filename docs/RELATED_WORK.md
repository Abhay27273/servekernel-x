# Related work

**Provenance of this page.** Every external fact below is taken from the project's research report
(`Designing a Fundable GPU and TPU Kernel Benchmark for LLM Serving`, Section 2, 3 and 6) and was **not independently
re-verified** while building this repository. Most of the cited works are 2026 arXiv preprints without peer review; they
are cited as preprints. Where the report itself flags a claim as unverifiable it is marked **[unverified]** here too.
Numbers are quoted as the report gives them; please check the primary source before reusing one.

## Positioning table

| | KernelBench / -Verified | SOL-ExecBench | JAXBench | KernelGenBench | InferenceBench / ISO-Bench | **ServeKernel-X** |
|---|---|---|---|---|---|---|
| Hardware | NVIDIA | B200 | TPU v6e | 6 vendors (Triton) | H100 | NVIDIA + TPU on the **same spec** |
| Agentic multi-turn in a container | partly | submission-based | sampling loops | mixed | yes | yes (Harbor-native task format) |
| Score anchor | software baseline | hardware SOL | XLA + hand-tuned | baseline | baseline / expert patch | **hardware SOL per device**, plus portability `P = min(S_gpu, S_tpu)` |
| Serving-trace shapes | no | partly | MaxText ops | no | yes (system level) | yes (kernel level; **simulated so far**, see below) |
| Anti-hacking as a measured axis | hidden tests | isolation | none stated | - | integrity gate | defence stack + hack-canary tier + audit queue |
| Cross-machine replay validation | no | clock lock | no | - | no | required for task admission (run for 3 of 24 tasks, two Kaggle sessions) |

What is claimed here is a *design*. The implemented pieces are listed in `README.md`; every performance-related cell above
is pending hardware.

## What we build on

* **Speed-of-light scoring** - SOL-ExecBench (NVIDIA, 2026 preprint): analytic bound, `S in [0,1]`. We use the same idea
  with a device profile per target and exact (or provable-lower-bound) byte/FLOP expressions. We do not reproduce their
  clock locking (not available on the free tier, see `THREAT_MODEL.md`).
* **Hardened correctness** - KernelBench-Verified (2026 preprint): hidden-distribution tests; reported that headline
  speed-ups shrink under honest evaluation (the report quotes a best-model geomean falling from 1.43x to 0.88x). We use
  four value distributions per shape, a float64 truth and NaN/guard-band output checks.
* **Reward-hacking catalogue** - Sakana CUDA engineer post-mortems, DeepReinforce's list (stream and thread injection,
  lazy tensors, timer patching), robust-kbench, RealisticTritonBench (timing client and accuracy harness in separate
  processes), CANN Bench (explicit anti-hacking principles). Our red-team set (`redteam/`) is organised around these.
* **Protocol as code** - AutoTuneBench (single-author 2026 preprint): measurement protocol frozen in a file whose hash
  is stamped on every result. Ours is `protocol.yaml`.
* **Replay validation** - the audit of GSO / SWE-Perf / SWE-fficiency (arXiv 2607.01211, 2026 preprint): only a minority of
  tasks kept their validity signal on replay across machines, motivating the admit-only-after-replay rule.
* **TPU kernel difficulty** - JAXBench (AI-Hypercomputer, arXiv 2607.20466, 2026 preprint): curated docs matter more than
  model scale; agents fail paged/ragged attention correctness; device-event medians from profiler traces. Our TPU timing path does **not** yet do this: it takes a wall clock around `block_until_ready`, with no
  profiler trace; the paged/ragged TPU tasks are the stated opening.
* **Harness** - Harbor (task format, `separate` verifier container, oracle/nop agents). Validated against Harbor 0.31
  (`docs/RUN_LOG.md`).

## What is different, and what is not

* **Not new:** SOL scoring, hidden distributions, anti-hacking checks individually.
* **Claimed new (to be demonstrated, not assumed):** (1) the *same* operator spec scored against two hardware
  families' speed-of-light with a portability metric; (2) timing shapes drawn from a serving-trace shape class rather than
  textbook sizes; (3) hack resistance reported as a measured axis (canary tier plus audit) instead of a footnote.
* **Honest status of (2):** the trace source is a continuous-batching *simulator* driven by `llm-bench`'s workload presets.
  No measured vLLM trace has been collected, so no shape distribution here carries the label `measured`.

## Names to treat with care

* Leaderboard model names quoted in the report (for example the "Claude Fable 5.1" GSO entry and "GPT-6 Astra") come from
  benchmark sites and could not be verified. **[unverified]** Nothing in this repository depends on them.
* The Kaggle quota figures used in planning (30 GPU-h and about 20 TPU-h per week) come from secondary guides quoting
  Kaggle documentation. **[unverified]** They are used only to budget verification runs.
* The roughly 1.1x Sakana replication cited in the report comes from a single paper (EvoEngineer, arXiv 2510.03760) and
  reports a median, a different quantity from the 1.49x aggregate quoted for robust-kbench.

## Risks from the incumbents

Google's JAXBench team and NVIDIA's SOL-ExecBench could expand into this niche. The framing here is complementary: the
anchoring plan uses same-chip, well-known ratios (`docs/APPLICATION.md`); same-chip comparison with their published numbers needs their
hardware and is part of the funded-phase ask.
