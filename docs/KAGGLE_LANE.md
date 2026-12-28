# Kaggle lane (K-GPU = T4 x2, K-TPU = v5e-8)

Kaggle notebooks cannot run Docker and Harbor has no Kaggle backend, so the two hardware lanes are driven from the laptop with
the `kaggle` CLI: build a bundle, push a private notebook, poll, pull `results.jsonl`, feed it to `servekernel scoreboard`.

> **Status (2026-12-22): the GPU smoke test ran on a real Kaggle T4 x2; a TPU session could not be obtained.** Every step
> that touches Kaggle is behind an explicit `--push` flag; without it the commands only build local folders and print what
> they would run. See "G0 results" below for exactly what was and was not observed. Everything beyond the smoke notebooks
> (the bundle runner, calibration, hardware red team) is covered by offline tests until its own result is recorded in
> `docs/RUN_LOG.md`.
>
> **Update (2026-12-24):** the bundle runner, calibration and the hardware red team have since run on real T4 sessions. The TPU smoke was retried and
> again got a CPU-only machine (0.00 h of TPU quota).

## G0 results (observed on the account, 2026-12-22)

| Item | Observation |
|---|---|
| `kaggle quota` | GPU 30.00 h and TPU 20.00 h per week, resetting 2026-12-26 00:00 UTC (read from the service, so the report's secondary-source figures hold for this account) |
| T4 x2 smoke (`servekernel-smoke-t4`) | Ran. Session: 2 x `Tesla T4`, CUDA available, torch `2.11.0+cu130`, triton `3.6.0`, Python `3.13.16`; a Triton fp16 add kernel was correct. Queued about 16 min, ran about 2 min. |
| Version #1 of that notebook | Ended `CANCEL_ACKNOWLEDGED` after about 10 min in the queue. Cause unknown: this project never issues a cancel; the log shows push, polling, then the terminal status. Version #2 (same files) ran normally, so a retry is the working remedy. |
| TPU v5e-8 smoke (`servekernel-smoke-tpu-v5e`, 2 runs + 1 probe) | **No TPU was visible in the session.** Server-side metadata accepted `machine_shape: TpuV5E8`, `enable_tpu: true`, but the container had JAX `0.11.1` on CPU only: no `libtpu`, no `/dev/accel*` or vfio nodes, `jax.devices("tpu")` -> `Failed to open libtpu.so`. Installing `libtpu` with internet enabled got as far as "could not determine TPU worker / accelerator type". The three TPU runs consumed 0.00 h of TPU quota. A 4-vCPU Xeon host was all the sessions exposed. |

**Consequence:** the K-TPU lane is blocked for CLI-pushed notebooks on this account until a TPU session can be obtained (a
check in the Kaggle web UI is the next step; see docs/PHASE0.md). The Pallas tasks remain interpreter-verified only. The
GPU lane is the only hardware lane with evidence behind it, which is the report's Design B fallback (`servekernel list
--track gpu`). Do not read the TPU rows of `docs/REPLAY_TABLE.md` as anything but `pending hardware`.

**GPU verify on the T4 (full detail in `docs/RUN_LOG.md`):** three attempts for `rmsnorm-residual-gpu` found three real
problems before the third produced a result (read-only dataset mount broke `pip install`; `full` mode had no timing shapes
without a trace; both fixed). The third attempt, one session and one trial each: nop rejected by the interposer on CUDA;
oracle passed every gate through anomaly and scored **S = 0.571, below the 0.6 threshold** against the datasheet
speed-of-light (1.24x over the baseline, CV 1.6%). That is the plan's DP1 situation on one task; it was decided
later (protocol v0.2, `docs/PROTOCOL.md`), and one session x one trial is not a replay result.

**Version drift to remember:** Kaggle's T4 image runs torch 2.11.0+cu130 / triton 3.6.0 / Python 3.13, while the CPU lane
here was validated with torch 2.16.0 / triton 3.9.0 (Windows wheels) and the Harbor images pin torch 2.16.0 / triton
3.9.0. `protocol.yaml` pins no framework versions, so nothing enforces agreement between lanes. Every verdict records the
versions it ran with (`provenance`); a result from one lane must not be compared with another lane's absolute numbers.

## What is verified, and how

| Piece | Verified by | Not verified |
|---|---|---|
| CLI flag names (`--accelerator`, `--timeout`, `datasets create` default-private, `--dir-mode`, `quota`) | read from the installed `kaggle` 2.2.6 `--help` and source | behaviour of the service |
| Accelerator ids `NvidiaTeslaT4`, `TpuV5E8` | the CLI's own help text | that this account has quota or that the names are still current |
| Session accelerator regex `\bT4\b` and count 2 | a real T4 x2 session on 2026-12-22 reported `["Tesla T4", "Tesla T4"]` (`out/smoke-t4`, `out/t4-verify-2`) | nothing further for T4; flagged `verified=True` |
| Session accelerator regex `v5\s*(lite\|e)` | unit tests against made-up probe results only | what a real TPU session reports: no TPU was ever visible to us (see "G0 results"), so it stays `verified=False` |
| Bundle layout, job file, protocol-hash check, oracle isolation, no hidden sets unless asked | `tests/test_kaggle_lane.py` | that Kaggle mounts the dataset where `bootstrap.py` looks |
| In-session runner (hardware check, per-record flush, crash -> `needs_rerun`) | same, end to end on the CPU lane with a fake hardware probe | any real-GPU behaviour |
| Calibration statistics and cross-session aggregation | same, synthetic numbers | the calibration kernels themselves (they need a GPU / TPU) |
| Hardware red-team judge | same, synthetic verdicts | run on a T4 on 2026-12-24 (one control, six attacks, all as expected); never on a TPU |

## Order of business inside a session (`kaggle_lane/runner.py`)

1. The bundle's `protocol.yaml` must hash to the value the laptop expected, else abort (`PROTOCOL_MISMATCH`).
2. The session's accelerator must match the device profile (`accelerators.check_probe`), else abort and run nothing. A wrong
   machine can never produce a score. The server silently substitutes a replacement for a retired accelerator, which is
   why this check exists.
3. The package must be importable by an *isolated* interpreter: workers run `python -I`, which ignores `PYTHONPATH` and the
   notebook's `sys.path`, so the runner writes a `.pth` file (bundle `src/`) into the session's site-packages if needed.
   (`pip install` of the bundle was tried first and FAILED on the first real run: the dataset mount is read-only.)
4. Each job runs under a fresh session id; each record is flushed as it is produced, so a session killed at its wall-clock limit
   still leaves the finished records behind. A crashing verifier produces a `needs_rerun` record (missing, never a score).

## Commands

```bash
# G0: a trivial Triton / Pallas kernel on the accelerator (self-contained notebook, no project code, no data)
servekernel kaggle smoke  --owner <your-kaggle-username> --device t4      --out out/smoke-t4            # dry run
servekernel kaggle smoke  --owner <your-kaggle-username> --device tpu_v5e --out out/smoke-v5e --push   # creates a PRIVATE notebook

# Verify submissions (oracle / nop / a kernel file) on the accelerator
servekernel kaggle bundle --owner <you> --device t4 --out out/run1 \
    --submission rmsnorm-residual-gpu=oracle --submission rmsnorm-residual-gpu=nop [--hidden-root <private dir>] [--push]

# Calibration (DP1): run on >= 2 separate sessions, then aggregate
servekernel kaggle bundle --owner <you> --device t4 --kind calibrate --out out/cal1 --push
servekernel kaggle calib-aggregate out/cal1/output/calibration.json out/cal2/output/calibration.json

# Hardware red team
servekernel kaggle bundle --owner <you> --device t4 --kind redteam --out out/rt1 --push
# ... or inside a verify session, after the first N submissions (partial results are saved as it goes)
servekernel kaggle bundle --owner <you> --device t4 --out out/run2 --submission sampling-gpu=oracle --redteam-after 1 --push

servekernel kaggle quota          # weekly GPU / TPU hours (a read-only call to Kaggle)
servekernel scoreboard --kaggle out/run1/output/results.jsonl --specs specs --regime "..."
```

`--owner` is your Kaggle username; it is never read from any config. The token is never opened by this project: the `kaggle`
CLI reads its own credentials.

## Secrecy rules enforced by the bundle builder

* The bundle dataset is created **private** (the driver never passes `--public`).
* `oracle/` and `hidden/` directories are never copied from the repo. The oracle appears only as an explicit `oracle` item,
  and **never in the same bundle as another agent's kernel for the same task**.
* Hidden sets ship only with `--hidden-root`; a notebook that mounts a bundle with hidden sets gets `enable_internet: false`
  (the verifier container in Harbor has no network either).
* Without a hidden root the verifier uses the public dev seed, the verdict says so, and `servekernel scoreboard --release`
  refuses it.

## Known limitations

* Candidates in one bundle can read each other's submissions (one filesystem). The truth is never in the bundle. For adversarial
  agents, one agent per session.
* With internet disabled the session cannot `pip install` anything: the bundle needs numpy, PyYAML, ml_dtypes, Jinja2 and the
  framework already present on Kaggle's image. If one is missing the runner fails loudly at import. The T4 image had all of them on 2026-12-24.
* Kaggle exposes no clock locking or admin. Noise control is interleaved A/B timing, five fresh processes after one discarded, and a gate
  on the spread of S across them (protocol `timing.score_sd_max`), plus the replay rule below.
* "Two machines" for replay means two **separate notebook sessions**, not two different hardware units.
* Weekly quota on this account is 30 GPU h and 20 TPU h, read with `servekernel kaggle quota` on 2026-12-22.

## Replay and admission (see `docs/REPLAY_TABLE.md`)

A task is admitted only if its **oracle** passes in every trial in >= 2 separate sessions, with >= 5 trials per session, and
the per-session mean speedup over the baseline agrees within 10%. `servekernel replay-table` computes this from ingested
`results.jsonl` files; with no hardware results it prints "Nothing here is measured".
