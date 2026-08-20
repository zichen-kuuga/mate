# Sparse MLA Prefill

## 结论

- 2026-08-19 最终验收覆盖 V4 Q8960 的 8 个 H/TOPK 单元和同 shape
  V4/V32（V3.2）current-product 的 8 个配对单元；最终表格见“2026-08-19
  最终验收”。
- V4 migration-after 相对同 harness 的 migration-before 全部改善；独立
  Compute TileLang/ASM paired baseline 中，TileLang 达到 ASM 吞吐的
  `90.50%--97.56%`。
- V3.2 没有独立的 ComputeAsmKern TileLang/ASM 对照：ComputeAsmKern 的
  V3.2 loader 回用 MATE，因此本文只列同一 product harness 下的 V4/V3.2
  绝对值，不构造 V3.2 ASM 比值。
- V4/Model1 Case04 在产品 shape 上，top-k512 和 top-k2048 的
  implementation latency 分别改善 `4.15%` 和 `4.19%`；这是此前 internal
  记录，不能替代 2026-08-19 最终矩阵。
- V3.2 在相同迁移下基本持平：top-k512 `-0.30%`，top-k2048 `+0.20%`。
- V4 的严格 Q112 shape 已接近手写 ASM；下文原 Q8960/P60 表是历史口径，
  已由 Q8960/P56 最终验收表取代。
- V3.2 prefill 必须关闭 `-mtgpu-load-store-opt=1`：flag-on `60/60` 失败，
  flag-off `60/60` 通过。

## 理论数据

稀疏 prefill 的主要计算量为：

```text
FLOPs = 2 * S_Q * H * TOPK * (D_QK + D_V)
```

V4/Model1 使用 `D_QK=D_V=512`；V3.2 使用 `D_QK=576,D_V=512`。
实际性能还受 persistent CTA 数、稀疏索引、attention sink、softmax 和
producer/consumer 重叠影响。

## 历史产品实测（此前记录）

本节原始采集日期未在旧表中记录；2026-08-19 审计时仅作为历史结果保留，
不作为最终验收代表值。

环境：MUSA `mp_31`，Torch `2.9.1.post1+musa5.2.0`，TileLang
`0.1.12+musa.2.gitefdd349c`，56 个 persistent CTA，repeat20。

| Layout | Shape | Top-k | 原始 impl us / TFLOPS | 当前 impl us / TFLOPS | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| V4 | `S_Q4096,H64,D512,KV8192` | 512 | 1847.7 / 144.4 | 1771.1 / 150.6 | +4.15% |
| V4 | `S_Q4096,H64,D512,KV8192` | 2048 | 6189.7 / 172.4 | 5930.4 / 179.9 | +4.19% |
| V3.2 | `S_Q4096,H64,D576,KV8192` | 512 | 1920.6 / 147.6 | 1926.3 / 147.2 | -0.30% |
| V3.2 | `S_Q4096,H64,D576,KV8192` | 2048 | 6471.2 / 175.2 | 6458.0 / 175.6 | +0.20% |

V4 的 path 改善为 `4.99%/5.02%`；V3.2 为 `3.91%/0.52%`。短路径
e2e 易受 wrapper 噪声影响，调度效果以 impl 为主。

## 历史对比测试（此前记录）

### V4 Q112 严格 shape

共同条件：`S_Q112,H64,D512,KV8192,P56`、full top-k、attention sink。

| Top-k | 原始 MATE ms / TFLOPS | 当前 MATE ms / TFLOPS | 手写 ASM ms / TFLOPS |
| ---: | ---: | ---: | ---: |
| 512 | 0.062216 / 120.808 | 0.0601 / 125.1 | 0.053880 / 139.499 |
| 2048 | 0.186361 / 161.326 | 0.1650 / 182.3 | 0.160320 / 187.530 |

当前 MATE 与 ASM 使用不同 harness，这组数据用于同 shape 差距判断，不用于
同 binary A/B。

### V4 Q8960 大 shape

共同条件：`S_Q8960,D512,KV8192,P60`、full top-k、attention sink。

| H | Top-k | 当前 MATE ms / TFLOPS | 手写 ASM ms / TFLOPS | ASM/MATE latency |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 512 | 7.1974 / 83.543 | 3.663000 / 164.154 | 50.893% |
| 64 | 1024 | 13.0635 / 92.057 | 6.177120 / 194.685 | 47.285% |
| 64 | 2048 | 24.5312 / 98.046 | 11.076500 / 217.143 | 45.153% |
| 64 | 4096 | 47.6846 / 100.879 | 20.928180 / 229.851 | 43.889% |
| 128 | 512 | 13.4423 / 89.463 | 6.710000 / 179.224 | 49.917% |
| 128 | 1024 | 24.8941 / 96.617 | 11.314240 / 212.580 | 45.449% |
| 128 | 2048 | 47.8622 / 100.504 | 20.627719 / 233.199 | 43.098% |
| 128 | 4096 | 93.8692 / 102.491 | 39.606980 / 242.905 | 42.194% |

该表的 MATE 产品 harness 使用 P60，ASM 使用另一 harness；它只保留历史
方向信息，不能作为同 binary A/B，也不是本文最终代表值。

## 2026-08-19 最终验收

验收来源为 `2026-08-19-computeasm-sparse-mla-baseline.md`、
`2026-08-19-computeasm-sparse-mla-migration.md` 和
`2026-08-19-computeasm-sparse-mla-complete-matrix.json`。运行环境为物理
GPU 7（MTT S5000，56 MP）、TileLang `0.1.12+musa.2.gitefdd349c`、
MTCC 5.3.0；表中只搬运来源中已接受的数据。

### V4 MATE 迁移前/后

共同 shape 为 `S_Q=8960,S_KV=8192,D_QK=D_V=512,P56`，full TOPK、
attention sink。`before` 是从 MATE HEAD 内存加载的旧 kernel，`after` 是
最终迁移 kernel；二者在同一进程交替运行。warmup 3、repeat 10、至少 3 个
独立进程，统计量为各进程 event 中位数的中位数；全部单元 process span
不超过 5%。单位为 ms。

| H | TOPK | MATE before | MATE after |
| ---: | ---: | ---: | ---: |
| 64 | 512 | 4.060740 | 3.833740 |
| 64 | 1024 | 7.264100 | 6.817300 |
| 64 | 2048 | 13.693079 | 12.987240 |
| 64 | 4096 | 26.530640 | 25.290960 |
| 128 | 512 | 7.339960 | 7.009780 |
| 128 | 1024 | 13.722720 | 13.133880 |
| 128 | 2048 | 26.390718 | 25.277100 |
| 128 | 4096 | 51.201721 | 49.372440 |

### V4 Compute TileLang/ASM paired baseline

shape 与上表相同。Compute TileLang `model1-asm-aligned` 与 Case08 handwritten
ASM 在同一 GPU 上交替 paired；3 个独立进程、warmup 3、repeat 10，统计量
为各进程 event 中位数的中位数，双方 process span 均不超过 5%。该表是
V4-vs-ASM 的 8/8 完整基线；它与上一表是独立 harness，不作无条件的
单变量归因。

| H | TOPK | Compute TL ms / TFLOPS | ASM ms / TFLOPS | TL / ASM throughput |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 512 | 4.433600 / 135.622 | 4.012520 / 149.855 | 90.50% |
| 64 | 1024 | 7.456620 / 161.278 | 6.979180 / 172.311 | 93.60% |
| 64 | 2048 | 13.493600 / 178.246 | 12.850320 / 187.169 | 95.23% |
| 64 | 4096 | 25.263300 / 190.409 | 24.464200 / 196.629 | 96.84% |
| 128 | 512 | 7.822920 / 153.727 | 7.632180 / 157.568 | 97.56% |
| 128 | 1024 | 13.640600 / 176.325 | 13.231000 / 181.784 | 97.00% |
| 128 | 2048 | 25.395799 / 189.416 | 24.299560 / 197.961 | 95.68% |
| 128 | 4096 | 49.178720 / 195.628 | 46.966841 / 204.841 | 95.50% |

### V4/V32（V3.2）current-product 完整矩阵

这是同一个正式 MATE product harness 的 fresh run：3 个独立进程、warmup 3、
repeat 10，值为各进程中位数的中位数。共同 shape 为
`S_Q=8960,S_KV=8192,P56`、full TOPK、attention sink；V4 使用
`D_QK=D_V=512`，V3.2 使用 `D_QK=576,D_V=512`。单位为 us；`max span`
是该 layout 行内 impl/E2E 的最大 process span。prefill 的全部原始采集行
均通过 5% gate。

| H | TOPK | V4 impl | V4 E2E | V4 max span | V3.2 impl | V3.2 E2E | V3.2 max span |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 512 | 3746.2 | 3757.1 | 0.59% | 4259.6 | 4232.1 | 2.01% |
| 64 | 1024 | 6726.6 | 6671.6 | 1.34% | 7600.6 | 7548.3 | 0.78% |
| 64 | 2048 | 12646.8 | 12625.1 | 0.99% | 14257.5 | 14257.5 | 0.68% |
| 64 | 4096 | 24566.9 | 24585.2 | 0.87% | 27939.5 | 27925.9 | 0.68% |
| 128 | 512 | 7002.1 | 6973.7 | 0.66% | 8409.6 | 8323.8 | 1.24% |
| 128 | 1024 | 12978.1 | 12917.8 | 1.47% | 15026.2 | 14908.3 | 0.98% |
| 128 | 2048 | 24834.3 | 24826.7 | 0.15% | 28332.2 | 28302.6 | 0.61% |
| 128 | 4096 | 48848.7 | 48934.5 | 1.20% | 55311.0 | 55566.8 | 0.65% |

V3.2/V4 impl 原始 latency 比为 `1.127x--1.201x`，中位数 `1.137x`。
H64 四个 steady cells 为 `1.127x--1.137x`；H128/K512 的 `1.201x` 是
矩阵中的最大差距，不能由 `D_QK+D_V` 从 1024 增至 1088（`1.0625x`）
完全解释，因此作为短 TOPK/高 head 固定开销保留观察，而不是隐藏或归一化
掉。其余 H128 cells 为 `1.132x--1.158x`。

### 最终 runtime-ABI 提交代表点

在 runtime `topk`/`sm_scale`/persistent-block ABI 和 barrier 修复完成后，
正式 benchmark 对 `S_Q=4096,H64,S_KV=8192,TOPK=512` 做了 repeat-20
确认：V4 impl `1712.5 us`，V3.2 impl `1961.1 us`，原始比值
`1.145x`。该结果与上面的完整矩阵量级一致，没有出现新的 pipeline
数量级回退；它是最终代码代表点，不替换不同 Q 长度的 Q8960 完整矩阵。

## 正确性与编译约束

| 检查 | 结果 |
| --- | --- |
| sparse MLA 完整历史回归 | 217 passed |
| V3.2 `load-store-opt` flag-on | 60/60 输出失败 |
| V3.2 `load-store-opt` flag-off | 60/60 通过 |
| Model1 prefill flag-on 范围检查 | 21/21 通过 |
| 生成代码资源 | Model1 170、V3.2 135 个临时寄存器；无 private memory |

V3.2 的正确性证据优先于编译选项的潜在性能收益；共享 prefill flag 保持
关闭。
