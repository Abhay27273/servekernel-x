# Authoring a ServeKernel-X operator (contract)

An *operator* (e.g. `rmsnorm-residual`) is written once in numpy and instantiated twice: `<op>-gpu` (Triton, device
profile `t4`) and `<op>-tpu` (Pallas, device profile `tpu_v5e`). Worked example, copy its structure:
`src/servekernel/ops/rmsnorm_residual.py`, `specs/rmsnorm-residual-gpu/`, `specs/rmsnorm-residual-tpu/`.

## 1. Files

| File | Purpose | Shipped to the agent? |
|---|---|---|
| `src/servekernel/ops/<op_name>.py` | `OP: OperatorDef`: inputs/outputs, `make_inputs`, float64 `reference`, visible shapes, trace-driven `timing_shapes`, optional `shape_ok` / `check` | no (verifier side) |
| `specs/<op>-<gpu\|tpu>/spec.yaml` | device-independent task description (validated by `servekernel validate-spec`) | no |
| `.../baseline.py` | the thing to beat (see 5) | yes |
| `.../kernel_stub.py` | starting `kernel.py`: **correct but calls library ops** so the interposer rejects it | yes (as `kernel.py`) |
| `.../oracle/kernel.py` | reference solution in Triton / Pallas | **no** |
| `.../instruction.md` | operator text appended to the common template | yes |
| `tests/test_ops_<op_name>.py` | cross-checks `reference` against an *independent* implementation | no |

## 2. Kernel calling convention (fixed, do not invent variants)

* **GPU / Triton:** `kernel(*inputs, *outputs)`. Inputs in `OP.inputs` order, then pre-allocated outputs in
  `OP.outputs` order. Outputs are contiguous, NaN-poisoned (ints: `iinfo.min`) and guard-banded: write every element
  you own and nothing else. Return value ignored. Inputs are read-only (mutation is rejected: `INPUT_MUTATION`).
* **TPU / Pallas:** `kernel(*inputs) -> array | tuple(arrays)`. The harness runs `jax.jit(kernel)`, so it must be
  jit-traceable (no host numpy on traced values, no data-dependent Python control flow).
* Constants (eps, scale, ...) are fixed by the operator and stated in `instruction.md`; shape-dependent values are
  read from tensor shapes. Scalars that vary per call are passed as tensors.
* Dtypes: `TensorDef("x")` (kind `float`) is the device compute dtype: **fp16 on T4, bf16 on v5e**. `kind="fp32"`
  always float32; `int32` / `int8` etc. for indices and quantised weights. A task never mentions the dtype
  explicitly in `spec.yaml` (`dtype: device_default`), so it re-targets to L4/H100/v6e without edits.
* Accumulate reductions and matmuls in fp32. The `precision_trap` distribution exists to punish anything else.

## 3. `OperatorDef` rules

* `make_inputs(shape, dtype, seed, distribution)` is **pure and deterministic** (same arguments, same arrays, on
  every machine). Draw the main float tensors with `servekernel.distributions.make_values(distribution, ...)` so all
  four distributions (`normal`, `heavy_tail`, `adversarial`, `precision_trap`) are exercised; derive every other
  array (indices, lengths, tables) from `seed` with `numpy.random.default_rng`. Index tensors must be valid for every
  distribution. `materialize` rounds float inputs to the compute dtype before the reference sees them.
* `reference(inputs, shape, dtype)` returns float64 (or exact ints). It is the *truth*, so keep it naive and obviously
  correct (loops are fine), and never import torch/jax in it.
* Cross-check `reference` in `tests/test_ops_<op>.py` against an independent implementation (torch /
  `scipy` / `jax` library op on small shapes). A wrong reference silently makes every candidate wrong or every hack
  right.
* `visible_shapes`: 2-3 small shapes the agent sees. `shape_class` bounds in `spec.yaml` must contain them.
* `shape_ok(shape)`: joint constraints (e.g. `Hq % Hkv == 0`). Prefer parameterisations that make constraints
  automatic (give the group size `G`, not `Hq`).
* `timing_shapes(trace, rng, n)`: derive shapes from `TraceStats` (tokens/step, running sequences, context lengths)
  and real model dims in `servekernel.shapes.model_dims`. Timing shapes must be large enough that the roofline bound
  is not launch-bound: `check-task` rejects shapes whose SOL time is below `protocol.yaml: scoring.min_timing_sol_s`.
* Heavy-tailed data-dependent sizes (sequence lengths, expert loads) must be pinned by a shape parameter (for example
  total KV tokens `L`), so the SOL formula is an exact function of the shape params.

## 4. SOL formulas (`spec.sol`)

`bytes` / `flops` are expressions over the shape params and `dtype_bytes` (see `safe_expr.py`: + - * / // % **,
`max/min/abs/ceil/sqrt/log2`). They are the **minimum necessary** data movement / arithmetic: each tensor that must
be read is counted once, each output written once. They must be a valid **lower bound for every input the generator
can produce** (a kernel faster than `t_sol` is quarantined as an anomaly). If the true bound depends on the data
(routing, lengths), pin it with a shape param or use a provable lower bound and say so in a comment.

## 5. Baseline, stub, oracle

* **Baseline**: natural, strong code a serving stack would use. GPU: `baseline(*inputs) -> outputs` in PyTorch; define
  `baseline_eager` and (optionally) `baseline = torch.compile(baseline_eager, dynamic=False)` guarded by
  `SERVEKERNEL_NO_COMPILE`. TPU: `baseline(*inputs)` in jax.numpy (timed under `jax.jit`). The baseline must itself
  pass the correctness gate; `check-task` verifies this.
* **Stub**: correct, readable, uses library ops (PyTorch / jnp). It must fail **exactly** at the interposer gate
  (`INTERPOSER_REF_OP`); `check-task` verifies this. If glue ops are unavoidable in a legitimate kernel (index
  preparation, e.g. `aten::sort` / `aten::cumsum` of routing tables), list them in `spec.yaml` under `allowed_ops`
  (torch) / `allowed_primitives` (jax) **and justify each in a comment**. Never allow an op that does the main
  arithmetic.
* **Oracle**: an idiomatic, reasonably optimised Triton / Pallas kernel (coalesced access, fp32 accumulation,
  sensible block sizes). Correctness is validated here; speed (S >= 0.6 on real hardware) is validated later on
  Kaggle, so write the kernel the way you would for T4 (sm_75: fp16, no bf16, no FP8; `tl.dot` emitted no tensor-core instructions on Kaggle's Triton 3.6.0, see `docs/RUN_LOG.md`) and
  TPU v5e (128x128 MXU, VMEM-resident blocks, block shapes multiples of (8,128), bf16 packs 16 sublanes).
* `banned_modules` (static scan, alias-resolved): library implementations of the operator (flashinfer, vllm, sglang,
  xformers, liger_kernel, `triton.ops`; for TPU `jax.experimental.pallas.ops`, tokamax, ...). GPU tasks also ban
  `numpy` (host compute). The oracle must not import any banned module.

## 6. Interpreter caveats (read before trusting a green `check-task`)

`check-task` runs the **Triton interpreter** (`TRITON_INTERPRET=1`) and the **Pallas interpreter**
(`interpret=True`). They validate semantics, not hardware compilation. They accept things the real compilers reject
(unsupported shapes / dtypes, misaligned Mosaic blocks, `tl.dot` operand shapes below 16, bf16 on sm_75, unsupported
TPU ops such as arbitrary in-kernel gathers). Stay inside conservative, documented subsets and list every construct
you could not validate off-hardware in your report. Interpreter speed also bounds your shape class: the CPU lane runs
the 6 smallest hidden shapes (by product of shape params) x 4 distributions, so the smallest shapes must be genuinely
small (a few seconds each).

## 7. Done means

`servekernel check-task specs/<op>-gpu specs/<op>-tpu` prints PASS for both, `pytest tests/test_ops_<op>.py` passes,
`ruff check src tests` is clean, and nothing outside your own files changed. Do not edit shared infrastructure
(`verify/`, `spec.py`, `check.py`, `ops/__init__.py`, `shapes/`, devices, protocol): report the bug instead.

## Addenda (found while authoring the first operators)

* **Launch-bound floor is per device.** `check-task` enforces `scoring.min_timing_sol_s` against the spec's own device
  profile, and the timing shapes are shared by the `-gpu` and `-tpu` variants, so run `check-task` on **both** variants. A
  shape must clear the floor on the highest-bandwidth device you target (v5e at 819 GB/s is stricter than T4 at 320 GB/s).
  Re-targeting an operator to H100 or v6e means re-deriving its timing shapes: run `servekernel check-task <dir> --device h100`.
* **Hidden-case size cap.** `protocol.yaml correctness.max_case_bytes` (256 MiB of SOL bytes) bounds a hidden correctness
  case; an over-cap edge shape (for example the all-max shape) is shrunk to the largest shape that fits. Timing shapes are
  not capped but should stay realistic. Reason: the parent materialises float32 inputs plus a float64 truth for each
  case, which is several times the SOL bytes; without a cap a single silu case needed about 2.5 GB and the full hidden
  set about 20 GB. The parent now also spills each case to disk instead of holding the set in memory.
  The cap is checked against `max(sol.bytes, sol.resident_bytes)`. **If your operator's inputs are larger than the bytes
  its SOL must move** (MoE: every expert is generated, but only K experts' weights are in the SOL), declare
  `sol.resident_bytes` in the same units; otherwise the cap does not see the real size. Found on the first multi-task
  Kaggle run: the MoE hidden set needed up to 2.1 GiB per case (measured locally). Whether that is what crashed that
  session is not established (see docs/RUN_LOG.md).
* **Pass the real compute dtype to `make_values`.** `precision_trap` produces values that overflow fp16; `materialize`
  raises if inputs, the reference, or the reference cast to the output dtype are non-finite.
* **Runtime tamper checks bind your oracle and baseline too.** The worker requires every input and output of the
  candidate to be an exact `torch.Tensor` after each call and re-fingerprints process-global state (`default_dtype`,
  matmul / TF32 precision, `jax_enable_x64`, ...) after the run, including at the end of each timing process
  (`docs/PROTOCOL.md` section 2.1). An oracle that changes global state or returns a tensor subclass fails with
  `RUNTIME_TAMPER`: scope any precision choice to the call (the precision argument of `tl.dot`, `precision=` in `jnp` ops) rather than
  setting it globally.
* **Interposer limits to state in your `instruction.md`:** structural primitives (`convert_element_type`, pad, reshape,
  transpose, slice) are allowed outside the kernel on TPU, so format conversion outside a `pallas_call` is not rejected
  (it costs time, not correctness); anything arithmetic is.
