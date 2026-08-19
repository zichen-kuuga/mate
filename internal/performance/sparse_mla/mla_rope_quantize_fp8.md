# MLA RoPE Quantize FP8

## 结论

- 4096/8192 token 的融合量化分别达到 D2D 带宽的 `89.69%` 和 `86.77%`，
  均通过 85% gate。
- 相比旧记录，latency 分别慢 `0.37%` 和 `0.80%`；运行时和采样环境不同，
  该幅度视为波动，不判定为回退。

## 理论数据

算子融合 RoPE 和 FP8 E4M3 量化：

1. Q/K RoPE 使用 position、cos 和 sin cache 完成旋转。
2. NoPE 与 RoPE 分别应用量化 scale，逆尺度向上取二的幂。
3. Q/K 直接写入 576 B row-strided FP8 输出，避免中间 BF16 layout 回写。

带宽模型按 BF16 输入读和 FP8 输出写计算，每个逻辑元素 3 B。D2D 对照
使用相同读写字节数，因此 quant/D2D 表示融合计算相对 payload-matched
D2D 的有效带宽，不是 DDR counter。

## 实测与对比

环境：GPU3，MUSA `mp_31`，Torch `2.9.1.post1+musa5.2.0`，TileLang
`0.1.12+musa.2.gitefdd349c`，H128，warmup10/repeat30。

| Tokens | Quant us | Quant GB/s | D2D us | D2D GB/s | Quant/D2D | 旧 quant us | Latency change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 751.140 | 1215.549 | 673.720 | 1355.233 | 89.69% | 748.340 | -0.37% |
| 8192 | 1530.440 | 1193.183 | 1327.980 | 1375.092 | 86.77% | 1518.360 | -0.80% |

旧数据使用 TileLang 0.1.8；当前结果用于 acceptance gate，跨环境差值不作
严格优化归因。
