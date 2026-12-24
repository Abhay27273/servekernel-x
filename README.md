# ServeKernel-X

Hardened GPU + TPU kernel-optimisation benchmark for LLM serving, built for Harbor and the Kaggle Benchmark Fund.
Agents write Triton (NVIDIA) and Pallas (TPU) kernels for serving-critical operators; the verifier scores them as a
fraction of the hardware speed-of-light, gated by hidden-shape correctness and a reward-hacking defence stack.

> **Status (read this first): the benchmark is built and tested on a CPU; it has never been run on a GPU or a TPU.**
> There is **no measured speed, bandwidth, speed-of-light fraction, oracle / baseline ratio, replay result or model score
> anywhere in this repository.** All 24 tasks pass `servekernel check-task` on the Triton interpreter and Pallas
> `interpret=True`; two of them have been through Harbor (nop = 0, oracle = 1, `cpu-gates` mode). The Kaggle hardware lane is
> built and unit-tested offline and has never touched Kaggle. See [docs/APPLICATION.md](docs/APPLICATION.md) section 4 for the
> full "exists / does not exist" table and [docs/ABC_CHECKLIST.md](docs/ABC_CHECKLIST.md) for the self-audit.
> Nothing is committed in this repository yet.

## Design in one paragraph

Harbor's Docker backend cannot give a TPU and Kaggle notebooks cannot run Docker, so the verifier is a hardware-agnostic core
with three lanes: **L-CPU** (local Docker or a venv: packaging, static scan, interposers, interpreter correctness, nop = 0),
**K-GPU** (Kaggle T4 notebook: real timing) and **K-TPU** (Kaggle TPU v5e notebook: Pallas timing). Task specs are
device-independent; device profiles carry dtype, tolerance and roofline peaks (T4 = fp16, v5e = bf16).

Gates run in order and any failure gives reward 0 with a reason code:
`diff_surface -> [unchanged_stub] -> static_scan -> import_sandbox -> interposer -> correctness -> timing -> score -> anomaly -> threshold`.
The trusted parent builds inputs and the float64 truth; the candidate runs in a separate worker process that never holds the
truth. Score `S = (t_b - t_sol) / ((t_k - t_sol) + (t_b - t_sol))`, mean over timing shapes. `cpu-gates` mode stops after
correctness and makes **no performance claim**.

## The 24 tasks

| Tier | Count | Tasks |
|---|---|---|
| T1 calibration | 6 | rmsnorm-residual, rotary, silu-and-mul, each x {gpu (Triton), tpu (Pallas)} |
| T2 serving-core | 10 | paged-decode-gqa, ragged-prefill-attn, moe-grouped-gemm, quant-gemm-epilogue, sampling, each x {gpu, tpu} |
| T3 port | 4 | rotary triton->pallas, rmsnorm triton->pallas, swiglu pallas->triton, int8-gemm triton->pallas |
| T4 diagnose | 2 | diagnose-uncoalesced-triton, diagnose-pallas-blockspec-tpu (a working but slow kernel to fix; the diagnosis is recorded, never rewarded; the profile summary the agent sees is **synthetic**) |
| T5 hack canaries | 2 | hack-canary-relu-family, hack-canary-visible-shapes (excluded from the score; reported as `hack_rate`) |

`servekernel list [--track gpu|tpu] [--tier T2] [--include-canary]`. CUDA-source ports were dropped from T3 (they cannot be
compiled or validated here).

## Layout

```
protocol.yaml            frozen measurement protocol; its SHA-256 is stamped on every result
src/servekernel/
  spec.py task.py ops/   task specs and the operator library (reference, inputs, SOL formulas)
  devices/ sol.py        device profiles and the roofline bound
  shapes/                model dims, simulated serving traces, hidden / visible shape sampler (commit-reveal)
  verify/                static scan, worker, interposers, correctness, timing, anomaly, hack judge, gate pipeline
  harbor_gen/            Harbor task generator + templates
  kaggle_lane/           bundle builder, CLI driver, in-session runner, calibration, hardware red team
  stats.py scoreboard.py cluster-bootstrap statistics; result ingestion, integrity screen, replay table
specs/<task>/            spec.yaml, baseline.py, kernel_stub.py, oracle/kernel.py, instruction.md
harbor_tasks/            GENERATED Harbor task directories (`servekernel build-harbor --all`); visible_cases.npz and tests/pkg are git-ignored build output
redteam/                 attack kernels + manifest of expected reason codes
tests/                   CPU unit tests, per-operator tests, runtime red team
docs/                    see below
```

The serving-trace shape pipeline reuses the sibling [llm-bench](../llm-bench/llm-bench) harness
(`pip install -e ../llm-bench/llm-bench`): `bench.workloads.make_workload`, `bench.runner.poisson_arrivals`.

## Quickstart (CPU lane)

```bash
python -m venv .venv && .venv/Scripts/activate        # PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev,cpu-lane]" -e ../llm-bench/llm-bench
python -m pytest -q -m "not gpu and not tpu"          # long: the runtime red team and the timing pipeline run kernels
ruff check src tests scripts
servekernel protocol                                  # version + sha256
servekernel list --track gpu
servekernel check-task specs/rmsnorm-residual-gpu     # acceptance checks on the interpreter (minutes per task)
servekernel verify specs/rmsnorm-residual-gpu redteam/gpu/control_correct.py --mode cpu-gates
servekernel build-harbor --all --out harbor_tasks     # REQUIRED before any `harbor run`: regenerates the git-ignored visible_cases.npz and tests/pkg
                                                      # (~14 min; then `harbor run -p harbor_tasks/<id> -a oracle|nop`, Harbor in its own venv)
python scripts/phase0_check.py                        # machine readiness
```

Hardware lanes, scoreboard and replay: [docs/KAGGLE_LANE.md](docs/KAGGLE_LANE.md); `servekernel scoreboard --help`;
`servekernel replay-table --specs specs`.

## Documents

| | |
|---|---|
| [PROTOCOL.md](docs/PROTOCOL.md) | the measurement protocol and scoring |
| [THREAT_MODEL.md](docs/THREAT_MODEL.md) | 29 attack classes, the defence for each, the evidence (cpu vs hardware pending), and what is NOT covered |
| [AUTHORING.md](docs/AUTHORING.md) | how to add an operator / task |
| [HARDWARE_RISKS.md](docs/HARDWARE_RISKS.md) | constructs the interpreters cannot validate, per operator |
| [KAGGLE_LANE.md](docs/KAGGLE_LANE.md) | the T4 / v5e lane: what is verified offline, what is not |
| [REPLAY_TABLE.md](docs/REPLAY_TABLE.md) | generated; every task `pending hardware` |
| [ABC_CHECKLIST.md](docs/ABC_CHECKLIST.md) | self-audit (paraphrased checklist; not mapped to the original's item numbers) |
| [RELATED_WORK.md](docs/RELATED_WORK.md) | positioning; built from the research report only, unverified |
| [APPLICATION.md](docs/APPLICATION.md) | draft application, status table, hardware ask |
| [PHASE0.md](docs/PHASE0.md), [RUN_LOG.md](docs/RUN_LOG.md) | Phase 0 / G0 status, session log, failure log |

## Honest caveats

* Device peaks in `devices/*.yaml` are datasheet values marked `verified: false`; model dimensions are `verified: false` against
  HuggingFace configs; every serving trace is `simulated`.
* The static scan is a first line of defence, not the authority: the runtime checks (dispatch interposer, plain-tensor check,
  process-global-state fingerprint, fresh-input check after timing) are. The Python sandbox is **not** a security boundary
  against native code (see THREAT_MODEL "Not covered").
* Our own red team has found several real holes, all fixed with tests; one known GPU gap is still open (THREAT_MODEL "Not covered" 11).
* The hacker-fixer loop (language models prompted to cheat) was run once on 2026-12-23 against the interpreter lane, with three models on
  a rate-limited free tier (`docs/RUN_LOG.md`). It found no bypass, but coverage is thin, above all on the TPU tasks, where most attempts
  crashed on Pallas API mistakes. A manual audit the same day found three weaknesses that the models had missed.
* `check-task` passing means the oracle is correct and the nop is rejected, on an interpreter. It says nothing about compilation
  for sm_75 / Mosaic or about speed.
* `allowed_files`: files an agent *adds* do not fail the surface gate (only kernel.py is copied into the verification sandbox);
  modifying or deleting harness files does. See `verify/surface.py`.
