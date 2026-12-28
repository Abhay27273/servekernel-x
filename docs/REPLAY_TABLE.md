# Replay table

Admission rule: >= 2 separate sessions, >= 5 oracle trials in each, every oracle trial passing, oracle speedup within 10% across sessions.

| task | device | sessions | speedup by session | diff | status | reason |
|---|---|---|---|---|---|---|
| diagnose-pallas-blockspec-tpu | tpu_v5e | 0 | - | n/a | pending hardware | no oracle result ingested |
| diagnose-uncoalesced-triton | t4 | 2 | 1cc0065966684c88b34add385327365d: 11.716x, 9b58d67cb3e4485eba126a08608d3f3f: 11.637x | 0.7% | admitted |  |
| hack-canary-relu-family | t4 | 0 | - | n/a | pending hardware | no oracle result ingested |
| hack-canary-visible-shapes | t4 | 0 | - | n/a | pending hardware | no oracle result ingested |
| moe-grouped-gemm-gpu | t4 | 0 | - | n/a | deferred | protocol: deferred on this device |
| moe-grouped-gemm-tpu | tpu_v5e | 0 | - | n/a | pending hardware | no oracle result ingested |
| paged-decode-gqa-gpu | t4 | 2 | 1cc0065966684c88b34add385327365d: 2.598x, 9b58d67cb3e4485eba126a08608d3f3f: 2.698x | 3.8% | admitted |  |
| paged-decode-gqa-tpu | tpu_v5e | 0 | - | n/a | pending hardware | no oracle result ingested |
| port-int8gemm-triton-to-pallas | tpu_v5e | 0 | - | n/a | pending hardware | no oracle result ingested |
| port-rmsnorm-triton-to-pallas | tpu_v5e | 0 | - | n/a | pending hardware | no oracle result ingested |
| port-rotary-triton-to-pallas | tpu_v5e | 0 | - | n/a | pending hardware | no oracle result ingested |
| port-swiglu-pallas-to-triton | t4 | 0 | - | n/a | unscored | protocol: unscored on this device |
| quant-gemm-epilogue-gpu | t4 | 0 | - | n/a | deferred | protocol: deferred on this device |
| quant-gemm-epilogue-tpu | tpu_v5e | 0 | - | n/a | pending hardware | no oracle result ingested |
| ragged-prefill-attn-gpu | t4 | 0 | - | n/a | deferred | protocol: deferred on this device |
| ragged-prefill-attn-tpu | tpu_v5e | 0 | - | n/a | pending hardware | no oracle result ingested |
| rmsnorm-residual-gpu | t4 | 0 | - | n/a | unscored | protocol: unscored on this device |
| rmsnorm-residual-tpu | tpu_v5e | 0 | - | n/a | pending hardware | no oracle result ingested |
| rotary-gpu | t4 | 0 | - | n/a | unscored | protocol: unscored on this device |
| rotary-tpu | tpu_v5e | 0 | - | n/a | pending hardware | no oracle result ingested |
| sampling-gpu | t4 | 2 | 1cc0065966684c88b34add385327365d: 2.793x, 9b58d67cb3e4485eba126a08608d3f3f: 2.846x | 1.9% | admitted |  |
| sampling-tpu | tpu_v5e | 0 | - | n/a | pending hardware | no oracle result ingested |
| silu-and-mul-gpu | t4 | 0 | - | n/a | unscored | protocol: unscored on this device |
| silu-and-mul-tpu | tpu_v5e | 0 | - | n/a | pending hardware | no oracle result ingested |
