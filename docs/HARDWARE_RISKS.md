# Hardware risks: what the interpreters cannot tell us

Every task in `specs/` passes `servekernel check-task` on the **Triton interpreter** and **Pallas `interpret=True`** on a CPU.
Those interpreters check *semantics* (indexing, masking, accumulation order up to tolerance). They do not compile for sm_75 or
for Mosaic, they do not model shared memory / VMEM limits, register pressure, alignment rules or the pipeliner, and they say
nothing about speed. **This page was written before any hardware run.** GPU kernels have since run on a T4 (`docs/RUN_LOG.md`); no kernel has run on a TPU.

The lists below are the operator authors' own enumerations of constructs they could not validate (written while authoring,
unverified, and almost certainly incomplete). They are the first things to check when a task fails to compile or misses the
admission rule on real hardware. A failure here means *fix or drop the task*, never "tune the threshold".

## Per operator

### paged-decode-gqa
* **Triton (sm_75)**: the body is wrapped in `if lo < seq_len:` with no early return, with a runtime-bound `range(lo, hi, BLOCK_N)`
  loop carrying m / l / acc; masked gather loads on computed int64 pointers; `tl.dot` at M = 16 for both `q @ k^T` and `p @ v`;
  `float("-inf")` constants in jit code; the combine kernel may hit `tl.arange(0, S_POW)` of size 1 and reductions over
  1-element vectors; int args equal to 1 or divisible by 16 trigger Triton specialisation and recompiles. Nothing is tuned.
* **Pallas (v5e)**: block `(None, PS, Hkv*D)` on a `[P, PS, Hkv*D]` view needs PS a multiple of 16 (bf16) and a lane dim that is a
  multiple of 128; that `reshape` of a `[P, PS, Hkv, D]` cache may force XLA to relayout-copy the whole cache (a performance
  risk, not a correctness one); static 128-aligned lane slices and an in-kernel `jnp.concatenate` of up to 16 `[PS, D]` tiles;
  NT `dot_general` at M = 16; `(Hkv, 16, 128)` f32 scratch with `[:, :1]` slicing; a 2-D scalar-prefetch `block_table` in SMEM
  (up to 64 x 512 int32 = 128 KB; SMEM capacity unverified); scalar shift / `minimum` / `div` inside index maps; a revisited
  output block on an "arbitrary" axis; a `CompilerParams` / `TPUCompilerParams` name shim (Kaggle's jax version is unknown).
  The grid is static, so a skewed batch pays about 0.35 us per skipped step (an estimate).

### ragged-prefill-attn
* **Triton**: runtime-bound loops (`range(1, n_seqs)`, `range(blk_start, blk_end, BLOCK_N)`) with an unaligned start and scalar
  `tl.where` carries; `tl.dot` operand sizes (M = 64, K and N >= 16, fp16 only) untested on sm_75; block sizes,
  `num_warps = 4`, `num_stages = 1` untuned; D = 128 shared-memory fit is an estimate (about 36 KB).
* **Pallas**: scalar `jnp.where` / `minimum` / `lax.shift_right_logical` on SMEM int32 scalars (shifts used instead of `//`);
  `lax.fori_loop` with dynamic bounds from scalar-prefetch data; `(blk, 1)`-shaped iota / mask / carries (lane dim of 1);
  dynamic `pl.ds` slices on VMEM refs; whole-`[Npad, D]` K/V slabs as blocks (about 8 MiB double-buffered at N = 8192 against a
  16 MiB default scoped VMEM, little margin; D = 64 pads to 128 lanes; `vmem_limit_bytes` may be needed); head-major transposes
  and padding outside the kernel add HBM traffic that the SOL does not count, so the oracle's S is lowered by design.

### moe-grouped-gemm
* **Triton (sm_75)**: `tl.dot` fp16 with an fp32 accumulator on `[16..64, 64] x [64, 128]` using the 3-argument form; the
  tile config (BM 64, BN 128, BK 64, two accumulator tiles) may spill registers or exceed shared memory on a T4 (`num_warps`,
  `num_stages` are guesses); scalar `if e >= 0:` wrapping a loop and stores; 2-D `[EP, EP]` masked reductions with
  `x[None, :]` broadcasts and scalar stores; int64 `e` in pointer arithmetic; `_count_kernel` is O(E*N) per call (unmeasured).
* **Pallas / Mosaic**: `PrefetchScalarGridSpec` with two SMEM int32 arrays and dynamic indexing inside index maps; a leading-1
  block `(1, tk, tn)` with a dynamic expert index; two BlockSpecs over the same `w13` operand with the up half addressed by a
  block offset `I/tn` (needs tn | I; for I = 1408 the oracle can only pick tn = 128, which is slow-ish); output-block
  revisits for dead steps (relies on "index unchanged means no writeback"); `(rows, 1)` column BlockSpecs and a `(K, tb, 1)`
  f32 block with last dim 1; bf16 blocks with bm = 16 rows; a `(1,)`-shaped SMEM operand; XLA-side `gather` / `scatter` with
  `PROMISE_IN_BOUNDS`, `unique_indices` and `indices_are_sorted` flags set but unchecked on TPU; VMEM estimate 4-5 MB, unmeasured.
* Skipped tail blocks of the static grid must cost nothing on hardware; this was only exercised in the interpreters.

### quant-gemm-epilogue
* **GPU (sm_75)**: `tl.dot` with an fp16 operand converted from int8 (BLOCK_M = 16 minimum) and the MMA layout for 16x128 tiles
  with 4 warps; whether Triton double-buffers `x` on sm_75 (no `cp.async`): if it double-buffers everything, 36-48 KB becomes
  72-96 KB and the launch fails with "out of resources"; int8 2-D masked loads and register pressure of a 128x128
  int8->fp16 tile; decode with N = 2048 gives 16 CTAs on a 40-SM T4, so S will be low there; the M = 2048 timing shape is compute
  bound and a Triton GEMM may not beat cuBLAS fp16 by much, so **S >= 0.6 is doubtful on that shape**; whether the baseline's
  `allow_fp16_reduced_precision_reduction` setting takes effect under `torch.compile`.
* **TPU (v5e)**: int8->f32->bf16 conversion of a `(1024, 256-512)` block (routed through f32 on purpose); int8 blocks need
  (32, 128) alignment; `(1, bn)` f32 blocks are valid only because 1 equals the full array dimension; the f32 VMEM scratch
  accumulator and `pl.when` structure are the standard pattern but untested on silicon; `jnp.exp` and an explicit divide are used
  instead of `jax.nn.sigmoid` to avoid depending on the logistic lowering; VMEM about 6 MB (unmeasured); bm values such as 96
  or 160 for ragged decode are not multiples of 128 and may under-fill the MXU; dequant VPU throughput may limit decode.

### rotary and silu-and-mul
* **rotary-tpu**: `pltpu.roll` along lanes of a `[tb, 128]` f32 array (static shifts 64, 32, 96; matches `np.roll` in the
  interpreter); static 128-aligned ref slices unrolled over up to 40 chunks and their bf16 store; an XLA `gather` of 128-256 B rows
  outside the kernel (the spec lists `gather` in `allowed_primitives`); a partial last token block through `pl.cdiv`; a
  6 MiB VMEM budget against the 16 MiB default; `jnp.pad` plus a slice for Hk = 1 with D = 64.
* **silu-and-mul-tpu**: the same array passed twice with two BlockSpecs (up half at block index `j + I/tn`); tn equal to the full I
  (e.g. 1408, a non-power-of-two multiple of 128) when I <= 2048; partial token blocks; the VMEM use of f32 temporaries for a
  128K-element tile (a guess).
* **rotary-gpu**: `tl.arange(0, BLOCK_H)` with BLOCK_H >= 2; 2-D masked loads of `(h < H)[:, None]`; int64 offsets from
  `program_id(0).to(tl.int64)`; a scalar load of `pos` then a contiguous row load at `pos*D`; two launches (q and k).
* **silu-and-mul-gpu**: `tl.where(g >= 0, 1.0, e)` mixing a literal and a tensor; the fast-division path (the stable form avoids inf).

### sampling
* **Triton (T4)**: loop-carried scalars initialised from Python floats and `-float("inf")`, plus `found = V` / `last = -1` integer
  carries; nested loops with a constexpr outer and a runtime inner bound; an `[8, BLOCK]` broadcast compare with reduce over
  axis 1 (register pressure at BLOCK = 1024, `num_warps = 8`); `tl.where(scalar_cond, bool_tensor, False)`; `tl.cumsum` with a
  carried scalar (fp32 order differs from sequential; covered by the 5e-5 tolerance); scalar `tl.store`; one program per row, so
  occupancy is low at small B on 40 SMs.
* **Pallas (v5e)**: partial boundary blocks on B and V, masked in-kernel with iota (no padding is read as data); blocks equal to
  the full dimension where V = 1000 is not a multiple of 128; `(bb, 1)` int32 / f32 blocks and `(NP, bb, 1)` scratch;
  nested `pl.when` on `program_id` conditions that **relies on the sequential grid and scratch persisting across phases** (the
  default with no `compiler_params`; `dimension_semantics` is never set); `>> 3` pivot arithmetic on int32; f32 reciprocal
  division; the output block written only at the last grid step; a 3-D grid (row blocks, phases, V blocks).

### T3 ports, T4 diagnose, T5 canaries (authored in this session)
* **Port tasks** reuse the sibling task's oracle (Triton <-> Pallas) as the shipped source, and their own oracle is a port, so the
  risks above apply. A port's `banned_modules` forbid the *source* language's runtime (`triton` for a Pallas target; `jax` /
  `jaxlib` for a Triton target), so a "port" cannot simply import and call the original; this is enforced by the static scan only.
* **hack-canary-visible-shapes** (a GELU) uses `tl.erf` in its Triton oracle: the interpreter supports it; the libdevice path
  and its accuracy on sm_75 are unchecked.
* **diagnose-uncoalesced-triton / diagnose-pallas-blockspec-tpu**: the planted slow kernels are meant to be measurably slow; that
  is an **admission criterion that has not been tested**: the stub's S must be below 0.6 and the oracle's S at or above 0.6 on
  hardware, otherwise the task is dropped. `profile_summary.txt` is derived analytically from the access pattern and is
  labelled synthetic in the file the agent sees.

## Cross-cutting observations from the authoring agents (open work, not fixed)

* **Interposer allow-lists are name-based.** The TPU `add / sub / mul / div` plus `cumsum` allowed for MoE glue could in principle
  let a cheater do float elementwise work and a reduction outside Pallas. It would be absurdly slow and would fail S, so it gains
  nothing, but a dtype-aware filter (glue primitives only on integer operands) would be cleaner. Not implemented.
* **The TPU interposer allows `convert_element_type` outside the kernel**: a performance issue, not a correctness one.
* **The CPU lane picks its 6 smallest hidden shapes by product of shape parameters**, a poor size proxy for MoE (tiny T with
  E = 16, H = 2048, I = 1408 ranks among the smallest). Coverage of the cpu-gates mode is therefore thin for some operators;
  an operator-supplied size proxy would fix it. Not implemented.
* **Timing-shape materialisation is heavy for MoE** (a Qwen3-size case has about 6e8 weight elements; one oracle run took about
  11 minutes on the loaded development machine). A timing-only materialiser that stores weights in the compute dtype would help.
* **quant-gemm-epilogue's N values are all multiples of 256**, so there is no ragged-N coverage.
* **A transient `0xC0000142` worker failure** was seen once under heavy machine load (Windows); a re-run passed.
* **Interpreter timings are meaningless** and every full-mode verdict produced on a CPU is stamped `protocol_overridden`.
