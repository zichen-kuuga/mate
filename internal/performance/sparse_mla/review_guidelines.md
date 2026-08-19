# Sparse MLA Review 规范

适用于 Sparse MLA 合入后的格式、接口、测试和文档整理。格式 MR 应保持最小
等效改动；需要改变算法、调度或资源策略时，拆成独立变更。

## 代码与接口

- 名称描述实际对象和职责：测试按算子命名，MATE 原生 API 不沿用
  `FlashInfer`、`TRTLLM` 等外部实现名。
- 原生 API 与兼容层分开。自定义 API 只保留真实输入；仅兼容入口保留外部
  placeholder，并在文档中标明 ignored，不增加判断、转换或成组 `del`。
- 不重复传递可由 tensor shape 或已有状态可靠推导的参数。
- 名称必须反映所有权和生命周期：scheduler metadata 只保存调度数据；每次
  调用的 output、LSE 和 scratch 不得伪装成 metadata 或跨并发调用共享。确需
  复用的 buffer 应明确命名为 workspace/state，并证明 shape 和 stream 安全。
- kernel 能直接产生目标布局时，不在接口层追加 `permute`、`copy_` 等转换。
- 只抽取真正通用的实现；共享模块使用 `sparse_mla_*_common` 等可定位名称，
  避免同一 combine/reference 逻辑多份存在。

## TileLang 写法

- `tilelang.language` 已提供等效接口时统一使用 `T.*`，不额外导入
  `tvm.tirx` 别名。
- 布局名使用统一维度缩写并写清映射，例如 `BHN`、`BNH`；不要混用冗长
  字符串和多套缩写。
- 处理 warning 前先确认来源。优先等效改写；禁止为静默 warning 引入无关
  `disable_*`、改变 copy/同步语义或扩大 pass 配置。无法安全消除时保留并说明。

## 测试与 Benchmark

- UT 文件和测试名描述实际算子，不使用 `test_flashinfer` 之类过大的范围名。
  主测试保持短小、参数化；数据构造、reference 和公共断言放在
  `mate.testing`。
- 覆盖代表性官方 shape 和有效数值路径，避免为 ignored 参数、默认 backend
  等低价值接口分支增加测试。长压测显式开启，默认 CI/daily 跳过。
- API 改动必须同步 UT、benchmark、wrapper、示例和文档，确认 benchmark
  仍可运行；CI 需要时先 dry-run 编译，再执行实际测试。

## 文档与验收

- 公共 API 使用统一导出/注册方式，参数、返回值、ignored 兼容项及约束写入
  API 文档和索引。
- Internal 文档按算子维护固定文件，不使用日期文件名；正文优先记录结论、
  理论、实测和可比 A/B 数据，压缩过程描述。
- 原有正确性测试必须通过。性能只用同环境、同命令、低负载下的修改前后 A/B
  判断，并注明基线来源；不可用单次结果或不可比历史数据宣称无回退。
- 交付前检查编译/运行 warning、attention 与 RoPE FP8 性能以及 pre-commit；
  格式清理不得引入功能或性能回退。
