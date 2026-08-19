# Sparse MLA Prefill

## 结论

- V4/Model1 Case04 在产品 shape 上，top-k512 和 top-k2048 的
  implementation latency 分别改善 `4.15%` 和 `4.19%`。
- V3.2 在相同迁移下基本持平：top-k512 `-0.30%`，top-k2048 `+0.20%`。
- V4 的严格 Q112 shape 已接近手写 ASM；Q8960 大 shape 仍有明显差距。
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

## 产品实测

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

## 对比测试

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
