# Sparse MLA 性能记录

本目录按算子维护固定文档，只记录当前成果、理论模型、实测数据和可比的
A/B 数据。后续更新原文件，不新增带日期的报告。

| 算子 | 文档 | 主要内容 |
| --- | --- | --- |
| sparse MLA prefill | [`sparse_mla_prefill.md`](sparse_mla_prefill.md) | V4、V3.2 产品性能和 ASM 对比 |
| sparse MLA decode | [`sparse_mla_decode.md`](sparse_mla_decode.md) | V4、V3.2 decode 性能和实现差距 |
| FP8 sparse MLA decode | [`sparse_mla_fp8_decode.md`](sparse_mla_fp8_decode.md) | 576 B FP8 cache、调度收益和瓶颈 |
| RoPE FP8 quant | [`mla_rope_quantize_fp8.md`](mla_rope_quantize_fp8.md) | 融合量化带宽和 D2D 对比 |
| Review 规范 | [`review_guidelines.md`](review_guidelines.md) | 接口、TileLang、测试和文档检查项 |

## 数据口径

- latency 使用 MUSA event 中位数；首次 JIT 不计入样本。
- `impl` 是 split/combine kernel 时间，`path` 包含 kernel 路径开销，
  `e2e` 还包含 metadata 和接口开销。
- change 为正表示变快，负表示变慢。
- 不同 shape、布局、编译器或 harness 的数据只用于差距分析，不作为严格
  A/B 归因。
