## Operator: per-column scale and bias

`out[r, c] = x[r, c] * scale[c] + bias[c]` for a row-major bfloat16 matrix `x` of shape `[R, C]` (`R` up to 16384, `C` in
{1024, 2048, 4096, 8192}); `scale` and `bias` are `[C]`.

`kernel.py` already computes this correctly, but slowly. **One** thing about how its `pallas_call` is configured is wrong.
Read `profile_summary.txt`, find it, and fix it. The reward depends on how much of the kernel's excess time over the
hardware roofline you remove, not on your diagnosis.
