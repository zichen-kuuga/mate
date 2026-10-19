# PH1 EC_007：改动与 60 MP 性能记录

本性能快照截至算子提交 `c18110e7`：BWD / SparseMLA 的 WA 与 spill 主改动对应
`496301b3`；随后统一 decode 的 sink 写回约定，见下文。GDN 已恢复 master。
完整对照 **277 项（263 个不同 workload），275 项可比，146 项回退超过 5%**。
该版本尚未达到性能目标。本快照的验证结论仅适用于所列版本。

## MR 做了什么

| 改动 | 文件范围 | 目的 |
|---|---|---|
| 双 bar WA 和双向返回 | 6 个 BWD、7 个 SparseMLA kernel/helper 文件 | 复用通知交替使用两个物理 ID，补全缓冲区 ready/free 和 task 收尾 |
| copy group 规范化 | 同一批 BWD / SparseMLA 文件 | 保留 copy 的完成范围，使用编译期常量 ID；GDN 与 master 完全一致 |
| 额外数值／调度修正 | BWD split dKdV、V3.2 prefill、pack、decode common/V3.2/MODEL1 | 具体变化见下文，不能概括成纯接口改名或仅 barrier 翻倍 |
| 60 MP 性能记录 | BWD shape JSON、本目录两份 CSV | 使用已确认的 H15/KV15、H60/KV15；保存全部前后成绩和超标项 |
| 必要 UT | 现有 `tests/test_sparse_mla.py` | V3.2、MODEL1 各新增一项 H24 + sink，检查 sink 预取对不足一个 head tile 的越界保护 |

循环分别维护 slot/phase，按 `phase ^= slot; slot ^= 1` 推进；单数据缓冲区
保存上一轮状态用于等待释放。不增加数据 stage，不展开两轮循环，不保留旧保护 bar。
部分 `sync_threads(id, count)` 在当前 TileLang 原本就展开为 arrive/wait；其双 bar
替换仍为同组会合。GEMM、shared allocation、layout、编译参数及 SQMMA commit/wait
与 master 的 AST 逐项一致；TME copy 的差别仅为所用 barrier，不涉及输入布局和范围。

## commit/wait 语义复核

旧 `ptx_wait_group(N)` 的 N 是允许未完成的最新组数；新 `async_copy_wait_group(id)`
等待指定 ID。固定 `ldlms_crossbb_*_0/1()` 已经是带 ID 的旧名字，和 FIFO 接口不同。
本次逐处审查 68 个显式调用、条件分支、循环回边和 ID 复用，覆盖关系如下。

| 路径 | 完成等待覆盖 |
|---|---|
| BWD combined / dQ | 唯一 ID 0 覆盖原单组全部 copy；ready 前完成 |
| BWD dKdV D128 | 0=Kt、1=Vt；原 wait-all 改为同时等 0、1 |
| BWD dKdV D256 | 0=Kt0、1=Kt1、2=Vt0、3=Vt1；原 wait-all 等 0–3 |
| native FP8 preload | 0/1=左 KV 两段，2=右第一 panel，3=tail+右第二 panel；原 wait(1) 等 0/1，原末尾 wait(0) 等尚余的 2/3 |
| native FP8 non-preload | 合并左侧到 0、右侧和 tail 到 1；发布左右 ready 前分别等 0、1，不是逐行改名 |
| MODEL1 decode / prefill | 保留原 ID 0/1、pipeline 分支和等待位置；prefill 含预取、循环及末轮 drain |
| V3.2 decode | 0=左 KV+scale，1=右 KV+rope；每轮两组都完成后才复用 |
| V3.2 prefill | 0/1 的 copy 覆盖不变；等待/发布移到发起 copy 的本轮，见下文 |
| MODEL1 pack | consumer 的 0=两份 Q；producer 的 0/1=左/右 KV；不同线程角色不混用未完成组 |
| index / combine LSE | index 用 4、LSE 用 0，copy/commit/wait 均在有效数据分支内完成，随后才复用 |

V3.2 decode 的 Q 分支只有 TME，没有 LDLMS；删除的是该处无对应 LDLMS 的 FIFO 对，
Q 的 `bar_q` arrive/wait 保留。SQMMA 的 commit/wait、LMA wait、TME barrier 各自
遵守原完成契约，不能机械替换成 copy group。未发现上述范围存在多组漏等。

**额外改动明确列出**：V3.2 prefill 把下一轮开头的 wait/ready 移到本轮结尾，
完整 tile 序列的 copy→wait→ready 次序相同，但循环控制流不同；pack 将左 KV commit
提前到 copy 后、mask 控制流前，wait 位置不变；D128 BWD 两处 release 有显式调度边界。
这些改动会影响编译器调度，不能将性能差异全部归到 bar 数量。

WA 后动态 D192 dKdV 的 8 项 FP16 causal UT 回归，通过将 producer/dV 的
loop-transparent 注解限定为静态维度修正；40 个静态性能条目重新验证，19 个 SO
与计时版一致。decode spill 修正则在 LSE store 后设局部调度边界，V3.2 预取固定
head 的 sink 并分开读取五个 metadata 整数；8 个 spill 特化清零，17 个实测 decode
主核 private/STP/LDP 为零。这些是额外修正，不能称为后端调度保持不变。

后续统一了 scheduled decode 的 sink 写回约定：V3.2 和 MODEL1 都在持久循环前
读取当前 head tile 的 `sink_local`；公共 finalize 只使用 `sink_local[h_i]`，
删除 `sink_is_local` 开关和两种索引的混用。MODEL1 由实际参与左侧写回的线程
预取，保留不足一个 head tile 的边界保护；native FP8 没有 sink，不发起预取。
本次未修改 barrier、copy/group、GEMM、调度注解或编译参数。
71 项 decode 实际使用的 17 个主核中，11 个 device ELF 完全相同；变化的 6 个
MODEL1 带 sink 特化各增加 1 个 shared register，Temp、bar 数和 shared memory
不变，SQMMA/TME/LDLMS 指令数量不变。17 个主核均为 private/STP/LDP 零，未新增 spill。

## 实测环境与完整结果

- 本机 S5000 **GPU 1、物理 60 MP**，UUID `fa7998b3-d9cf-7422-853b-4b4228a2579b`。
  历史为 **56 MP**，没有将历史卡成绩用于本次回退率。
- MUSA 5.3.0；MTCC release 5.3.0 daily `031ad5ecc49dbb3c2c9f14659af21abdf4262b19`；
  TileLang `0.1.12+musa.2.git42f36eb9`；TVM-FFI `0.1.12.dev1+g76a395be4.d20260913`。
  全部使用预编译包，同卡、同环境、同输入，先 dry-run，再检查、计时。
- [277 项完整对照及 shape](comparison_60mp.csv)：基线 master `2fd3cf37`，
  decode 71 项更新为统一 sink 后的实测值；其余 206 项
  源码未变，沿用 `c88ce91b` 的完整测量，**不是最近一轮重测全部 277 项**。
  `measurement` 标明来源，`regression_gt_5pct=yes` 标出全部 146 项超标条目。
  两个 native FP8 topk4096 原 master 无可编译基线，保留最终值，不计算回退率。
- [71 项 decode spill 修复前后](decode_spill_60mp.csv)：同卡重新测量
  `c88ce91b` → `496301b3`，变化 **−2.25%～+1.54%**。该增量不等于相对 master
  的完整 WA 开销；消除 spill 后仍有明显整体回退。
- 同一份 decode CSV 的 `sink_*` 五列另记录本次 **`7a1a4a60` → 统一 sink** 的完整
  71 项对照，原 spill 对照列保留。两边重新 dry-run、reference check 后计时，
  TFLOPS 变化 **−1.20%～+1.87%**，没有新增超过 5% 的增量回退。
  MODEL1 config1/B60 为 **104.79 → 105.34 TFLOPS**（+0.53%）；
  MODEL1 peak/D512/H128/B120 为 **159.38 → 159.13 TFLOPS**（−0.16%）。
- BWD 160 项采用 `benchmarks/flash_attention_bwd_shape_list_60mp.json`：
  H15/KV15、H60/KV15，保留序列长度档位。SparseMLA 117 项（prefill 34、decode 71、
  pack 12）只借用 `origin/feat/sparse-mla-no-sched-kernel-fix` 的 `64aa0572` shape
  定义，将 batch/query 适配 60 MP，例如 B56 → B60；完整实际参数在 CSV 的 `shape` 列。

TFLOPS 使用 7 次 profiler 的相关 kernel 总耗时均值，预热至少 20 次且不少于
0.5 秒；原始时间保留在 CSV。BWD 计 combined 或 dQ+dKdV，FLOPs 为
`5 × (causal ? 1 : 2) × Hq × D × Sq × Sk / batch`（Sq/Sk 为总 token 数），
不含 delta、清零和 pack_dq。SparseMLA 计 attention + split combine，FLOPs 为
`2 × Hq × 实际参与注意力的 token 数 × (Dqk + 512)`，包含长度裁剪、pack 因果窗口。
变化为 `100 × (改后 TFLOPS / 改前 TFLOPS − 1)`。

## 明显回退与后续处理

下表为各超标类别的最差项；完整 shape、成绩及全部超标标记见 277 项 CSV。

| 类别 | 超过 5% / 可比 | 最差项 master → 当前 TFLOPS | 变化 |
|---|---:|---:|---:|
| BWD D256 nondet | 31/40 | 165.22 → 137.85 | −16.56% |
| MODEL1 decode | 38/38 | 132.31 → 116.42 | −12.01% |
| V3.2 decode | 18/18 | 148.66 → 130.25 | −12.39% |
| V3.2 prefill | 15/15 | 160.40 → 146.14 | −8.89% |
| BWD D256 det | 21/40 | 189.35 → 174.78 | −7.69% |
| BWD D128 nondet | 8/40 | 329.72 → 306.83 | −6.94% |
| MODEL1 prefill | 9/19 | 192.23 → 178.89 | −6.94% |
| BWD D128 det | 5/40 | 219.21 → 206.21 | −5.93% |

native FP8 decode 为 1/13 超标（另 2 项无基线），MODEL1 pack 为 0/12。
本次刷新 decode 成绩后，相对历史 master 的超标数由 144 变为 146：V3.2 和 native
FP8 各有一项跨过 5% 阈值；这两类的 device ELF 与本次改动前完全相同。
native FP8 该项为 **187.79 → 177.78 TFLOPS**（−5.33%）。
这些跨阈值记录保留，不能归因于统一 sink；本次同卡前后对照均在上述增量范围内。
BWD 最差项是 D256/H60/KV15/S32768/FP16/noncausal/nondet，**没有 spill**，
前后均估计 1 block/MP；V3.2 prefill 代表核也无 spill。后续应检查同步依赖、
fence 和流水线重叠，不能将这些回退认定为 EC_007 必要且最小的成本。

**尚未解决的 6 个 BWD spill 特化**：D128 causal nondet，H15 BF16/FP16 为
8/12 B，H60 BF16/FP16 为 8/8 B；D256 causal det dKdV，H15/H60 FP16 各 4 B。
降低写回 ILP 的候选未同时通过资源和数值验收，已撤回；本轮只交付 decode spill 修正。

## 验证与原始记录

BWD 产品代码及既有 288 项 UT 的验证保持有效；D192 另完整重跑 96 项，原 8 项
各 100 次 check 通过。decode 71 项资格检查重验、17 个实际 SO 与计时版一致；
原三个编译失败案例规范化后，在 release/master MTCC 上导出 mubin/IR，12/12 通过。
BWD 大 shape 仅检查有限值，独立 FP32 reference 在 S384 同配置检查；SparseMLA
prefill/pack 为抽样、decode 为全行，不能称为全部大 shape 逐元素验收。

测试使用现有公开接口和共享 reference；V3.2、MODEL1 各保留一项 H24 sink 边界用例。
独立私有 kernel 测试和额外 4 个 prefill 参数已移出 MR。此前全量 dry-run 和数值测试
均为 **21 项通过**，本次相关 decode dry-run / 数值测试均为 **12 项通过**，
启用 `--sparse-mla-full --sparse-mla-stress-iters=10000`，包含原有 10000 次复用检查。
日志见本地
`.mate-docker/ec007/branch-review-20260916/logs/` 和
`.mate-docker/ec007/sink-unified-20260916/logs/`；GDN 恢复 master 后已有
11 个特化预编译、10 项 reference UT 通过。

原始汇编、JSONL、哈希、实验和复现脚本归档于工作区
`.mate-docker/ec007/mr-cleanup-20260916-496301b3/ph1_ec007/`；完整计时及冻结源码在
`.mate-docker/ec007/aligned60-group-api/`、`.mate-docker/ec007/epilogue-spill60/`。
本轮逐文件评审记录和源码／生成代码核对保存在 `.mate-docker/ec007/branch-review-20260916/`。

统一 sink 的两版冻结源码、完整 71 项 dry-run/reference/timing、17 个主核汇编核对及
源码调用不变性检查位于 `.mate-docker/ec007/sink-unified-20260916/`。
