# MSA 性能记录

本目录按算子维护固定文档，记录当前成果、资源模型、可比实验和已证伪方向。
后续更新原文件，不新增带日期的报告。

| 算子 | 文档 | 主要内容 |
| --- | --- | --- |
| MSA max-score | [`max_score.md`](max_score.md) | MUTLASS 调度、occupancy 和优化结论 |

## 数据口径

- latency 使用 MUSA event 中位数，首次 JIT 不计入样本。
- 直接 kernel、低层 wrapper、public plan path 分开计时，不混用数据。
- max-score TFLOPS 默认用 `2 * Q * KV * H * D` 的 dense-equivalent
  口径；causal 跳过的不可见 tile 不从分子中扣除。
- 性能结论优先采用同进程、同输入、预分配输出的交替 A/B；不同
  shape、输入分布或 harness 的数据只用于定位差距。
