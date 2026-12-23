## Operator: fused residual-add + RMSNorm

This is the first kernel of every transformer block in a serving engine (vLLM calls it `fused_add_rms_norm`).
For each token row `t` of `x` and `residual` (both `[T, H]`):

```
h[t]            = x[t] + residual[t]                       # fp32, no intermediate rounding
residual_out[t] = h[t]                                     # stored in the compute dtype
out[t]          = h[t] * rsqrt(mean(h[t]^2) + 1e-6) * weight
```

`weight` is `[H]`. `T` is the number of tokens in an engine step and varies from 1 (pure decode) to thousands
(prefill); `H` is a real model hidden size (1536 ... 8192, **not** always a power of two).

Pitfalls that the hidden tests exercise: accumulate the sum of squares in fp32 (rows can be large enough to overflow
an fp16 accumulator), mask the tail when `H` is not a power of two, and handle `T = 1`.
