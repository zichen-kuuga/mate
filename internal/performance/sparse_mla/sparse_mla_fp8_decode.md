# Sparse MLA FP8 Decode

## 结论

- 当前产品 `B128,Q1,H64,KV8192` 的 impl latency 为 top-k2048
  `209.4 us`、top-k512 `77.1 us`，均优于旧 feature 记录。
- 576 B FP8 cache 相比 V3.2 的 656 B cache 减少 `12.2%` KV 字节；两者
  ABI 不同，不能直接拼接性能百分比。
- 已保留的主要调度收益包括 stable ordering、PV boundary、Consumer0
  row release、finite-sentinel pre-only mask 和 Q-before-index-wait。
- 当前 steady-state 主要差距在 V stage/publish、rowmax、softmax/rowsum
  及左侧 PV rescale，不在 SQMMA floor。

## 理论数据

每个 KV token 为 576 B：512 个 E4M3 NoPE 元素和 64 个 E4M3 RoPE
元素。QK 使用 FP8 SQMMA，V 转为 BF16 后执行 PV，累加为 FP32。

```text
FLOPs = 2 * B * H * TOPK * (D_QK + D_V)
```

固定开销对 top-k512 影响更大；top-k2048 更适合观察 mainloop slope。
实际带宽还受索引有效率、metadata、输出和 LSE 写回影响。

## 当前产品实测

环境：GPU3，MUSA `mp_31`，Torch `2.9.1.post1+musa5.2.0`，TileLang
`0.1.12+musa.2.gitefdd349c`。Shape 为
`B128,Q1,H64,D_QK576,D_V512,KV8192,page64`，repeat5。

| Top-k | Auto e2e us | Reused e2e us | Kernel path us | Impl us / TFLOPS | 旧 feature impl us | Impl change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 289.4 | 209.0 | 206.6 | 209.4 / 156.7 | 281.2--281.6 | +25.5% |
| 512 | 158.2 | 76.7 | 78.0 | 77.1 / 106.3 | 101.9--102.2 | +24.4% |

产品 kernel 与旧 feature reference 的 SHA256 相同。旧记录来自不同
runtime/TileLang，因此表中 change 证明没有观察到回退，不作为同 toolchain
优化归因。

## 调度 A/B

以下数据来自 `B896,H64,KV8192` 的同进程实验，输出与 LSE bitwise。

### Stable ordering 与 PV boundary

| Top-k | Baseline us / TFLOPS | Candidate us / TFLOPS | Saved | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 419.560 / 152.273 | 409.860 / 155.877 | 9.700 us | 1.0237x |
| 1024 | 673.460 / 189.730 | 652.760 / 195.746 | 20.700 us | 1.0317x |
| 2048 | 1243.840 / 205.453 | 1197.520 / 213.400 | 46.320 us | 1.0387x |

PV boundary 的独立收益为 top-k512/1024/2048
`2.600/3.900/8.860 us`。

### Consumer0 row release

| Top-k | CTA-wide fence us | C0 release us | Saved | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 382.340 | 344.000 | 38.340 us | 1.1115x |
| 1024 | 666.920 | 614.280 | 52.640 us | 1.0857x |
| 2048 | 1224.340 | 1154.740 | 69.600 us | 1.0603x |

C0 是 preloaded index row 的最后共享读取者；release 只由 C0 发布，Producer
在覆盖下一行前等待。Consumer1 不参与该 ownership edge。

### Mask 与 Q preload

| 改动 | Baseline us | Candidate us | Delta | 结果 |
| --- | ---: | ---: | ---: | --- |
| finite-sentinel redundant -> pre-only | 1198.800 | 1172.860 | -25.940 us | mixed-invalid bitwise |
| Q-before-index-wait | 1176.300 | 1162.300 | -14.000 us (-1.190%) | 5/5 rounds 更快，bitwise |

Pre-only mask 移除每 tile 16 个 score unpack MOV 和 16 个 masked
`INT.BYP.TZ.MOVC`，临时寄存器由 180 降至 170。Q preload 在索引请求发出
后、首次 index wait 前发起 Q TMA，从而覆盖一部分 index completion latency。

## 理论与实测瓶颈

| 项目 | Stable ASM cycles/tile | MATE cycles/tile | 差距 |
| --- | ---: | ---: | ---: |
| 9 SQMMA + barrier floor | 2070.221 | 2034.462 | MATE 无回退 |
| Full steady mainloop | 2875.349 | 3608.789 | +733.440 |
| Rowmax | 0.145 | 173.496 | +173.351 |
| Alpha/EXP | 272.237 | 379.570 | +107.333 |
| Rowsum | 196.033 | 274.746 | +78.713 |
| V-L + V-R stage/publish | combined | 641.699 | 最大可见块 |

MATE producer-only slope 为 `1699.961 cycles/tile`，快于 stable ASM 的
`1933.289`；因此当前不是裸带宽瓶颈，重点是 producer/consumer 工作的
重叠位置。产品生成代码为 192 个临时寄存器、0.25 waves/MP，限制了延迟
隐藏能力。

## 对比实验结论

| 候选 | Top-k2048 结果 | 结论 |
| --- | ---: | --- |
| Pre-QK `-inf`，fast-math off | `1157.400 -> 1167.960 us` | 慢 0.912%，拒绝 |
| Four-slice score EXP/rescale | `1146.720 -> 1156.460 us` | EXP issue 翻倍，拒绝 |
| Physical K128 Q/K split | `1145.900 -> 1167.820 us` | Q TME 和 shared register 增加，拒绝 |
| Five-flight V-L | `1147.100 -> 1173.720 us` | 相比产品变慢，拒绝 |
| Packed rowmax + packed alpha | `1136.560 -> 1137.540 us` | 破坏 cross-head ILP，拒绝 |
| Rowmax `batch=2` | `1138.940 -> 1139.760 us` | 尾部已被隐藏，拒绝 |

## 正确性

| 检查 | 结果 |
| --- | --- |
| full-valid、mixed-invalid、causal、all-invalid | 输出和 LSE bitwise |
| preloaded 与 non-preloaded 路径 | 通过 focused reference gate |
| runtime length 1 persistent launch | 1000/1000 bitwise 且 finite |
| Q-before-index-wait persistent launch | 1000/1000 bitwise 且 finite |
| 当前仓库默认 sparse MLA UT | 通过；长压测默认跳过 |
