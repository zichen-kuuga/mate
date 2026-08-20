# Sparse MLA 性能记录

本目录按算子维护固定文档，只记录当前成果、理论模型、实测数据和可比的
A/B 数据。后续更新原文件，不新增带日期的报告。

| 算子 | 文档 | 主要内容 |
| --- | --- | --- |
| sparse MLA prefill | [`sparse_mla_prefill.md`](sparse_mla_prefill.md) | 完整 V4/ASM 与 V4/V3.2 H64/H128 产品矩阵 |
| sparse MLA decode | [`sparse_mla_decode.md`](sparse_mla_decode.md) | 完整 V4/ASM 与 V4/V3.2 H64/H128 产品矩阵 |
| FP8 sparse MLA decode | [`sparse_mla_fp8_decode.md`](sparse_mla_fp8_decode.md) | 与 decode 矩阵对齐的 576 B FP8 产品性能 |
| RoPE FP8 quant | [`mla_rope_quantize_fp8.md`](mla_rope_quantize_fp8.md) | 前置融合量化 latency、有效带宽和 D2D 对比 |
| Review 规范 | [`review_guidelines.md`](review_guidelines.md) | 接口、TileLang、测试和文档检查项 |

## 数据口径

- latency 使用 MUSA event 中位数；首次 JIT 不计入样本。
- `impl` 是 split/combine kernel 时间，`path` 包含 kernel 路径开销，
  `e2e` 还包含 metadata 和接口开销。
- change 为正表示变快，负表示变慢。
- 不同 shape、布局、编译器或 harness 的数据只用于差距分析，不作为严格
  A/B 归因。
- V4/ASM 固定 specialization、MATE product impl、graph path 和 fresh-metadata
  E2E 必须分列；不把不同边界的 latency 直接计算为优化收益。
- FP8 quant 有效带宽按实际 BF16 输入读与 FP8 输出写 payload 计算，并同时
  报告等字节 D2D 对照；该值不是硬件 DDR counter。
