# Sparse MLA Decode

## 结论

- V4/Model1 B128 产品 impl 在 top-k512、top-k2048 分别改善 `5.31%`、
  `11.23%`。
- V3.2 B128 impl 分别回退 `3.66%`、`1.62%`；它与 V4 的 layout、shape
  和调度不同，不能用 V4 的收益覆盖该结论。
- V4 B56 产品实现比固定 specialization 的 tagged TileLang 慢
  `2.27%--7.64%`，比手写 ASM 慢 `22.16%--24.93%`。

## 理论数据

Decode 的主要计算量为：

```text
FLOPs = 2 * B * H * TOPK * (D_QK + D_V)
```

top-k512 更容易受 metadata、launch 和固定调度开销影响；top-k2048 更能
反映 steady-state pipeline。V4/Model1 和 V3.2 的 ABI、cache layout 与
specialization 不同，跨 layout 只比较绝对差距。

## 产品实测

环境：MUSA `mp_31`，`B128,Q1,H64,KV8192,MP56`，repeat20；impl 为
split/combine kernel 时间。

| Layout | Top-k | 原始 impl us / TFLOPS | 当前 impl us / TFLOPS | Change |
| --- | ---: | ---: | ---: | ---: |
| V4, D512 | 512 | 92.3 / 83.6 | 87.4 / 88.3 | +5.31% |
| V4, D512 | 2048 | 251.1 / 122.9 | 222.9 / 138.5 | +11.23% |
| V3.2, D576 | 512 | 92.9 / 88.2 | 96.3 / 85.1 | -3.66% |
| V3.2, D576 | 2048 | 247.1 / 132.8 | 251.1 / 130.6 | -1.62% |

V4 profiler 的 split/combine 从 `80.3/12.1 us` 降至 `75.3/12.1 us`
（top-k512），从 `234.7/16.3 us` 降至 `206.1/16.8 us`
（top-k2048）。

## V4 固定 shape 对比

共同 shape：`B56,Q1,H64,D512,KV8192,page64`、full top-k、无 sink。
MATE 为动态产品 ABI；ComputeAsmKern 为固定 specialization。

| Top-k | MATE impl us / TFLOPS | Tagged TileLang us | ASM fused us | MATE vs tagged | MATE vs ASM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 43.1 / 87.2 | 40.040 | 34.50 | -7.64% | -24.93% |
| 2048 | 115.2 / 130.5 | 112.640 | 94.30 | -2.27% | -22.16% |

### 改善量对比

| 证据 | Top-k512 | Top-k2048 |
| --- | ---: | ---: |
| MATE B128 original -> migrated impl | +5.31% | +11.23% |
| ComputeAsmKern B56 tagged previous -> current | +3.19% | -0.20% |
| ComputeAsmKern B56 ASM default -> fused | +0.87% | +1.17% |

三组实验的 shape 和改动集合不同。MATE B128 的收益不能归因于 ASM 的
ready-wait-fused 单项。

## 实现差距

MATE Model1 decode 已启用 `if-convert`、`opt-level`、
`high-latency-schedule`、`load-store-opt` 和 `load-store-2d`。差距不来自
缺少单个 MTCC flag，主要边界是固定 top-k、fixed no-split、compact
scheduler、三 V buffer 以及手写 producer/consumer ABI。
