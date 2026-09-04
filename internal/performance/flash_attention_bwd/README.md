# FlashAttention Backward Performance Matrix

This directory records the complete fixed-dispatch backward matrix measured on
2026-08-20. It is the performance baseline for the grouped-head D128 dispatch
correction in `1fac8099`.

## Coverage

The source of truth for regression shapes is
[`benchmarks/flash_attention_bwd_shape_list.json`](../../../benchmarks/flash_attention_bwd_shape_list.json).
It expands to exactly 160 cases:

- heads: H7/HKV7 and H4/HKV1
- sequence: 2K, 4K, 8K, 16K, 32K with `SQ == SKV`
- head dimension: D128 and D256
- dtype: BF16 and FP16
- mask: causal and noncausal
- mode: deterministic and nondeterministic

The benchmark CLI consumes this file directly:

```bash
python benchmarks/bench_flash_attn_bwd.py \
  --shape-list benchmarks/flash_attention_bwd_shape_list.json
```

This runs all listed cases. Do not replace the full manifest with a one-shape
local default when recording a regression baseline.

## Measured Stack

| Component | Identity |
| --- | --- |
| MATE source | `c66105975f24b4dd68eb47489e734a275081182a` |
| TileLang MUSA | `1feb38c36de19c7a90f1bf6e0af483edf20bd72e` |
| TVM FFI | `0.1.12.dev1+g76a395be4.d20260726` |
| MTCC | `b44bdffa7be6ad513ae27d3485a30ef7a3a57b6e` |
| `mcc` SHA256 | `29f028ff84669dda9ebd299ce885d5300697bcd75268c26f23d08c52e45007b6` |
| Shape-list SHA256 | `7a1300d9c7861159fba86d73c2e2dd5ffa54397b252868cfc6afb71353cb3647` |

All 160 cases completed without runner failure. Sampling used 20 warmups with a
minimum 0.5-second preheat, 100 interface-event samples, and seven profiled
calls per case.

## Results

- [`results-authoritative.csv`](results-authoritative.csv): 160 rows with E2E
  percentiles and every classified kernel duration.
- [`performance-report.md`](performance-report.md): readable summary, 8K/32K
  overview, and full per-kernel tables.

Artifact checksums:

| File | SHA256 |
| --- | --- |
| `results-authoritative.csv` | `798ac92e3a66e5474e3d2c8e7c3368541387e714b255f5133b0121c24b5204fb` |
| `performance-report.md` | `c7377d1b17e382711f4bd8b2126b5f267263bc6f27c6c41b8228da2966def988` |

All 20 H4/HKV1 D128 nondeterministic rows use the unified `unsplit` plan. The
highest repeated main-kernel result in this matrix is 298.95T at H7/HKV7, S16K,
D128, BF16, noncausal, nondeterministic. The historical approximately 320T
point was not reproduced by this full repeat.

The report's `Logical T` uses a five-GEMM algorithmic denominator. `Main T`
uses the generated path's work and therefore uses seven GEMMs for separate
dK/dV plus dQ plans. Kernel profiles are separate profiler runs, so their sum
can differ from the interface-event median.
