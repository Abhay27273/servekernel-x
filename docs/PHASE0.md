# Phase 0: de-risk and scaffold (Dec 22-27, 2026)

Exit gate **G0**: a hello-world Harbor task passes oracle and nop locally, and a trivial Triton kernel (Kaggle T4) and a
trivial Pallas kernel (Kaggle TPU v5e) both run from the `kaggle` CLI with results pulled back.

Run `python scripts/phase0_check.py` for the current machine state. The `kaggle` CLI authenticates from its own config; this
project never reads the token.

## G0 status (honest)

| Half of G0 | Status | Evidence |
|---|---|---|
| Harbor: nop = 0, oracle = 1, locally in Docker | **Met** for `rmsnorm-residual-{gpu,tpu}` in `cpu-gates` mode | `docs/RUN_LOG.md`, "Harbor end-to-end" |
| Kaggle: trivial Triton kernel on a T4, trivial Pallas kernel on a v5e, driven by CLI | **Half met.** T4: **met** (pushed by CLI, ran on 2 x Tesla T4, Triton kernel correct, output pulled back). v5e: **not met**: the session exposed no TPU (CPU-only JAX, no libtpu, no `/dev/accel*`; 0.00 h of TPU quota charged). Next step needs a look at the Kaggle web UI | `docs/KAGGLE_LANE.md` "G0 results" |

## Checklist

| # | Item | Who | Status |
|---|---|---|---|
| 1 | New repo `servekernel-x`, standalone `git init` (the home dir is itself a git repo) | done | done, committed by the author |
| 2 | `llm-bench/pyproject.toml` so `bench` is `pip install -e`-able | done | done, uncommitted |
| 3 | Repo scaffold: pyproject, protocol v0.1, device profiles, spec schema | done | done |
| 4 | CPU verifier: static scan, surface gate, interposers, worker isolation, correctness, timing pipeline, anomaly, scoring | done | done, unit- and red-team-tested on the CPU lane |
| 5 | Docker Desktop running | done | daemon 29.4.2 |
| 6 | Harbor installed and pinned | done | **0.31.0** in a separate `.venv-harbor` (its dependencies conflict with the verifier's) |
| 7 | `task.toml` schema and reward contract verified against the installed Harbor | done | see "Harbor schema" below |
| 8 | Kaggle API token present | **you** | token file exists at `~/.kaggle/access_token`; **never read by this project's code** (`tests/test_kaggle_lane.py::test_driver_never_reads_credential_files`) |
| 9 | Kaggle CLI installed | done | 2.2.6; flags and accelerator ids checked against its own `--help` / source |
| 10 | Push a trivial Triton and Pallas kernel by CLI (T4 x2, v5e-8) | done / blocked | T4 done 2026-12-22; v5e pushed 3 times, **no TPU visible in the session** (see KAGGLE_LANE.md) |
| 11 | Check weekly GPU / TPU quota on the account | done | 30 h GPU / 20 h TPU per week, reset 2026-12-26 (read from the service) |
| 12 | Verify device peaks against vendor docs; flip `verified: true` in `devices/*.yaml` | you / me | open |
| 13 | Verify `model_dims` against live HuggingFace configs | me (network) | Qwen2.5-7B and Qwen3-30B-A3B **match** the live config.json (2026-12-22, `verified=True`); Llama-3.1-8B is gated: set `HF_TOKEN` and re-run `verify_against_hf` |
| 14 | Read: robust-kbench, DeepReinforce hack catalogue, KernelBench-Verified, SOL-ExecBench, AutoTuneBench | you | open; `docs/RELATED_WORK.md` is built from the report only |

## Harbor schema (checked against Harbor 0.31.0, 2026-12-22)

The earlier plan listed these as unconfirmed. They are now read from the installed package and exercised by real runs.

- `task.toml` schema version **1.4**; a top-level `artifacts` list (how `/app/kernel.py` is carried out of the agent container).
- `[verifier] environment_mode = "separate"` gives the verifier its own container (this is what keeps the oracle, hidden
  set and scoring code out of the agent image); `network_mode` is a `[verifier]` / `[environment]` key (we set no network
  for the verifier).
- `[environment]` accepts `gpus`, `gpu_types` and `tpu`. **Possible correction to the plan, read from the installed source
  and NOT exercised** (this machine has no GPU): Harbor 0.31.0's Docker backend appears to support GPU allocation, whereas
  the research report quotes Harbor's skills repo as saying "DockerEnvironment does not". A TPU appears to be possible only
  through the GKE backend, and **Kaggle is not a Harbor backend**, so the free-tier hardware lane has to be driven
  separately regardless of how that GPU question resolves.
- Reward contract: `verifier/reward.json` (numeric values only) takes precedence over `reward.txt`. We write both plus a
  `verdict.json` with everything non-numeric.
- Harbor's Docker preflight uses a hard-coded 10 s timeout on `docker info`, which takes 25-30 s on the development
  machine, so it reports "Docker daemon is not running" falsely. Workaround used for the runs in `RUN_LOG.md`: a wrapper
  that patches only `DockerEnvironment.preflight`. Nothing in the committed task directories depends on it.
- `harbor lint --select ALL` on the generated tasks: `root-agent` fixed (agent runs as uid 1000), images are digest-pinned;
  later runs, including after the v0.4 rebuild, were clean (`docs/RUN_LOG.md`).

## Kaggle accelerator question (report risk R1)

Question: do Kaggle Benchmarks sandboxes offer accelerators?

* **Not answered.** The only evidence collected is indirect and weak: the installed `kaggle` CLI (2.2.6) has a
  `benchmarks` command group (`tasks push/run/list/status/download`, `leaderboard`, `quota`); none of its task commands has an
  accelerator option, and its `quota` is a *model-proxy (inference) dollar budget*, not GPU/TPU hours. Notebook
  (`kernels`) pushes DO take `--accelerator` (`NvidiaTeslaT4`, `TpuV5E8`) and there is a separate weekly GPU/TPU `quota`.
  Absence of a flag in a client is not proof that the service has no accelerators.
* The three-lane design makes the benchmark independent of the answer; `docs/APPLICATION.md` states the hardware ask.

## What changes if a Phase 0 answer is bad

| Finding | Consequence |
|---|---|
| Kaggle notebooks cannot be driven by CLI with an accelerator | Notebook runs become manual push-from-UI; batch verification of the pilot gets slower (R2). |
| T4 or v5e unavailable on the account | Drop that track's free-tier prototype; Design B fallback (GPU-only subset) needs no new work. |
| The accelerator-name regexes in `kaggle_lane/accelerators.py` do not match what the session reports | The runner aborts before running anything (by design); fix the regex and set `verified=True` there. |
