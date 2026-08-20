# Sparse MLA Decode

## 结论

- 2026-08-19 最终验收覆盖 V4 B56 的 10 个 H/TOPK TileLang-vs-ASM
  单元和同 shape V4/V32（V3.2）current-product 的 10 个配对单元；最终表格见
  “2026-08-19 最终验收”。
- 独立 Compute TileLang/ASM main-kernel baseline 中，H64/K128 达到 ASM
  吞吐的 `98.17%`；其余单元为 `87.86%--91.70%`。MATE 产品 impl、graph
  和 E2E 是不同边界，不能替代该 main-kernel 比较。
- V3.2 没有独立 ComputeAsmKern TileLang/ASM 对照；本文只在同一 MATE
  product harness 下并列 V4/V3.2 绝对值。
- V4/Model1 B128 产品 impl 在 top-k512、top-k2048 分别改善 `5.31%`、
  `11.23%`；这是此前 internal 记录，不是 2026-08-19 B56 最终矩阵。
- V3.2 B128 impl 分别回退 `3.66%`、`1.62%`；它与 V4 的 layout、shape
  和调度不同，不能用 V4 的收益覆盖该结论。
- V4 B56 产品实现比固定 specialization 的 tagged TileLang 慢
  `2.27%--7.64%`，比手写 ASM 慢 `22.16%--24.93%`；这是旧的两个
  representative TOPK，最终验收现已覆盖全部 10 个单元。

## 理论数据

Decode 的主要计算量为：

```text
FLOPs = 2 * B * H * TOPK * (D_QK + D_V)
```

top-k512 更容易受 metadata、launch 和固定调度开销影响；top-k2048 更能
反映 steady-state pipeline。V4/Model1 和 V3.2 的 ABI、cache layout 与
specialization 不同，跨 layout 只比较绝对差距。

## 历史产品实测（此前记录）

本节原始采集日期未在旧表中记录；2026-08-19 审计时仅作为历史 B128
结果保留，不作为最终 B56 验收代表值。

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

## 历史 V4 固定 shape 对比（此前记录）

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

## 2026-08-19 最终验收

验收来源为 `2026-08-19-computeasm-sparse-mla-baseline.md`、
`2026-08-19-computeasm-sparse-mla-migration.md` 和
`2026-08-19-computeasm-sparse-mla-complete-matrix.json`。运行环境为物理
GPU 7（MTT S5000，56 MP）、TileLang `0.1.12+musa.2.gitefdd349c`、
MTCC 5.3.0；表中只搬运来源中已接受的数据。

### V4 MATE 迁移前/后

共同 shape 为 `B=56,Q=1,P=56,S_KV=8192,D_QK=D_V=512,page64`，full
TOPK、无 sink。`before` 是从 MATE HEAD 内存加载的旧实现，`after` 是最终
迁移实现；同一进程交替运行，warmup 3、repeat 10、至少 3 个独立进程，
统计量为各进程 event 中位数的中位数。该事件包含 dynamic split、combine
和 launch gap，单位为 us；不能与下一表的 fixed-shape main-kernel event
直接作严格 A/B。

| H | TOPK | MATE before | MATE after |
| ---: | ---: | ---: | ---: |
| 64 | 128 | 29.000 | 28.720 |
| 64 | 512 | 46.020 | 45.540 |
| 64 | 1024 | 68.100 | 67.360 |
| 64 | 2048 | 113.640 | 111.980 |
| 64 | 4096 | 204.420 | 200.920 |
| 128 | 128 | 42.260 | 42.000 |
| 128 | 512 | 74.540 | 73.980 |
| 128 | 1024 | 117.600 | 117.840 |
| 128 | 2048 | 205.520 | 205.240 |
| 128 | 4096 | 380.120 | 380.440 |

### V4 Compute TileLang/ASM paired main-kernel baseline

shape 与上表相同。Compute TileLang Case04 `tagged_immediate` 与 orthogonal
ASM 使用 fixed TOPK/no-split/compact scheduler，测量 main-kernel event；
3 个独立进程、warmup 25、repeat 100，统计量为各进程 event 中位数的
中位数，双方 process span 均不超过 5%。这是 V4-vs-ASM 的 10/10 完整
基线，单位为 us。

| H | TOPK | Compute TL main us / TFLOPS | ASM main us / TFLOPS | TL / ASM throughput |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 128 | 19.720 / 47.643 | 19.360 / 48.529 | 98.17% |
| 64 | 512 | 37.120 / 101.242 | 34.040 / 110.402 | 91.70% |
| 64 | 1024 | 59.520 / 126.280 | 54.120 / 138.880 | 90.93% |
| 64 | 2048 | 103.740 / 144.904 | 93.380 / 160.981 | 90.01% |
| 64 | 4096 | 189.021 / 159.055 | 171.100 / 175.715 | 90.52% |
| 128 | 128 | 33.221 / 56.563 | 29.680 / 63.310 | 89.34% |
| 128 | 512 | 66.440 / 113.127 | 58.880 / 127.653 | 88.62% |
| 128 | 1024 | 109.781 / 136.931 | 97.440 / 154.273 | 88.76% |
| 128 | 2048 | 195.861 / 153.500 | 175.020 / 171.779 | 89.36% |
| 128 | 4096 | 370.661 / 162.222 | 325.680 / 184.628 | 87.86% |

### V4/V32（V3.2）current-product 完整矩阵

这是同一个正式 MATE product harness 的 fresh run：3 个独立进程、warmup 3、
repeat 10，值为各进程中位数的中位数。共同 shape 为
`B=56,Q=1,S_KV=8192,page64`、full TOPK、无 sink；V4 使用
`D_QK=D_V=512`，V3.2 使用 `D_QK=576,D_V=512`。单位为 us。`impl`
是产品 implementation call，`graph` 是 captured dispatch/device sequence，
`E2E` 重建 metadata 和 output state；`max span` 是三项的最大 process span。
初次未过 5% gate 的单元改用 JSON 中的 accepted recapture，其余单元使用
初次已接受的行；所有最终代表行均不超过 5%。

| H | TOPK | V4 impl | V4 graph | V4 E2E | V4 max span | V3.2 impl | V3.2 graph | V3.2 E2E | V3.2 max span |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 128 | 17.9 | 51.5 | 145.0 | 3.93% | 22.4 | 51.9 | 138.4 | 0.96% |
| 64 | 512 | 36.4 | 68.1 | 169.2 | 3.78% | 40.1 | 71.5 | 149.8 | 3.81% |
| 64 | 1024 | 56.4 | 90.7 | 144.2 | 3.74% | 64.7 | 97.4 | 143.8 | 3.59% |
| 64 | 2048 | 101.5 | 134.3 | 166.6 | 4.20% | 116.0 | 147.1 | 179.0 | 1.84% |
| 64 | 4096 | 189.8 | 222.8 | 252.0 | 0.22% | 218.7 | 251.8 | 279.5 | 2.18% |
| 128 | 128 | 31.4 | 62.2 | 162.9 | 3.13% | 33.7 | 64.4 | 149.7 | 3.26% |
| 128 | 512 | 63.1 | 92.1 | 181.4 | 3.04% | 70.3 | 101.1 | 145.6 | 2.54% |
| 128 | 1024 | 106.5 | 135.4 | 167.2 | 3.77% | 120.9 | 153.4 | 166.0 | 1.37% |
| 128 | 2048 | 192.9 | 225.1 | 237.5 | 1.69% | 219.4 | 253.5 | 264.9 | 4.02% |
| 128 | 4096 | 367.2 | 397.7 | 408.1 | 4.05% | 425.7 | 453.9 | 463.9 | 2.97% |

V3.2/V4 impl 原始 latency 比为 `1.073x--1.251x`，中位数 `1.140x`。
V3.2 每个 cache record 为 656 B，V4 为 584 B，字节比 `1.123x`；除
短 kernel 固定开销外，矩阵 mainloop cells 的 `1.102x--1.159x` 横跨该
字节比，剩余差异来自额外计算、调度和固定开销。
H64/K128 的 `1.251x` 单独保留为短 TOPK 调度差距，不能用布局归一化掩盖。

### 最终 runtime-ABI 提交代表点

最终代码在正式 B128/H64 quantized-cache repeat-20 中，V4/V3.2 impl 分别为：

| TOPK | V4 impl us | V3.2 impl us | V3.2 / V4 |
| ---: | ---: | ---: | ---: |
| 512 | 89.2 | 89.9 | 1.008x |
| 2048 | 232.0 | 252.4 | 1.088x |

这两个产品代表点没有出现相对完整 B56 矩阵的新回退；它们不替换上面的
ASM-aligned B56/H64/H128 完整表。

## 实现差距

MATE Model1 decode 已启用 `if-convert`、`opt-level`、
`high-latency-schedule`、`load-store-opt` 和 `load-store-2d`。差距不来自
缺少单个 MTCC flag，主要边界是固定 top-k、fixed no-split、compact
scheduler、三 V buffer 以及手写 producer/consumer ABI。
