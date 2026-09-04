# KDA Split Prepare（K1）性能记录

## 结论

- K1 已从 fused KDA 中拆出，当前固定 `chunk=16`，使用一个物理
  `M32N32K128` 逻辑 SQMMA（两条 `M32N32K64`）同时计算 KKT 和 P。
- 最关键的收益不是增加 SQMMA 数量，而是压低 shared-memory footprint、提高
  persistent occupancy，并清理 hot loop 中重复的 64-bit 地址计算。
- 当前候选使用 MUTLASS builder 2 stages、实际 Q/K pipeline 1 stage、
  5 CTA/MP。MP31 要求 SQMMA CTA 按完整 128-thread squad 启动，因此 CTA
  仍为 256 threads，但只激活 6 个 warp。
- `T=2048,D=128,BF16,normalize_qk,gate params` 的 prepare-only batch p50：
  H64 从 `1.111844 ms` 降到 `0.383478 ms`（`2.899x`），H96 从
  `1.656393 ms` 降到 `0.558169 ms`（`2.968x`）。
- 当前候选 `temp_reg_count=94`，SharedStorage `29696 B/CTA`，无 spill、
  stack frame、private/local memory。

## Varlen metadata（并行 cumsum）

原 metadata builder 是 `<<<1,32>>>`，只有 lane0 执行两次 `int64_t` 累计和
`P` 次 partition 映射。MP31 将 64 位除法展开为软件指令链；在
`T=8192,H=64,P=336` 的独立 event 测量中，空 kernel 约 `0.0024 ms`，原
metadata 为 `0.91--0.98 ms`，因此不是 launch/event 假象。

当前 builder 改为一个独立的 `<<<1,512>>>` CTA：每个 tile 用
`cub::BlockScan<int32_t,512>` 生成 sequence chunk 的 exclusive prefix，随后
每个线程负责一个 partition，并在 prefix 上做 binary search。prefix 放在
metadata CTA 的动态 shared memory，不增加 K1 workspace；N=1 仍沿用 K1 内的
device-side direct bypass，不读取 `cu_seqlens` 到 host。

| sequence 数 N | 原 lane0 i64 | 并行 cumsum + partition |
| ---: | ---: | ---: |
| 2 | 0.91 ms | 0.0049 ms |
| 32 | 0.65 ms | 0.0054 ms |
| 512 | 0.62 ms | 0.0061 ms |
| 8192 | 4.67 ms | 0.0351 ms |

口径：MTT S5000/MP31、device 5、BF16 metadata inputs、warmup 20、repeat
200，MUSA event；表中只计 metadata kernel。当前并行 kernel resource 为
`Temp=20`、`stack=0`、`spill=0`。`N` 很大导致 prefix 超过 192 KiB 时保留
int32 serial fallback；正常 KDA varlen batch 走并行路径。

已提交的稳定 checkpoint：

```text
39ccddf2 perf(kda): optimize prepare occupancy and stores
```

checkpoint 之后仍在 working tree 中、尚未提交的正收益包括：Q/K reduction
交错、lane0 pipeline wait/release、cursor metadata 缓存和 G rolling pointer。

## 数据口径

- 平台：MTT S5000，MP31，56 MP；每 MP 192 KiB shared memory、131072 个
  32-bit registers。
- shape：`T=2048`、`D=128`、batch1、BF16、`chunk=16`、有 gate params、
  normalize Q/K。
- latency：MUSA event，warmup30/repeat200；表中使用 batch-amortized p50，
  不包含首次 JIT。
- 本页只记录 prepare kernel（K1），不包含 K2，也不能与 fused/public wrapper
  latency 直接相加比较。
- 数值来自 2026-08-26 的本机快照，不是跨机器性能保证。

## 当前线程和 accumulator ownership

物理线程排布：

| Physical warp | Role |
| ---: | --- |
| 0--3 | SQMMA consumer squad |
| 4 | combined Q/K TME producer |
| 5 | decayed/K-restored TME store |
| 6--7 | reserved/idle，满足完整 squad launch |

MP31 `CLayout<32,32>` 每线程持有 8 个 FP32 accumulators。通过 decayed 的
物理 row permutation：

| Consumer warp | Physical C rows | Logical output |
| ---: | --- | --- |
| 0 | `0--3,16--19` | KKT rows `0--3,8--11` |
| 1 | `4--7,20--23` | KKT rows `4--7,12--15` |
| 2 | `8--11,24--27` | P rows `0--3,8--11` |
| 3 | `12--15,28--31` | P rows `4--7,12--15` |

因此 KKT 和 P 在 SQMMA 返回时已经分别位于两个 warp 中，不是 scatter 时才
区分。C 列 `16--31` 对应 K-inverse 的 padding rows，结果被丢弃。

## 主要 A/B

### Stage 和 occupancy

| 配置 | H64 batch p50 | H96 batch p50 | 结论 |
| --- | ---: | ---: | --- |
| 2-stage，2 CTA/MP | 1.111844 ms | 1.656393 ms | 原始限制 |
| 2-stage，3 CTA/MP | 0.752367 ms | 1.129283 ms | 资源允许，明显改善 |
| 1-stage，3 CTA/MP | 0.759896 ms | -- | stage1 本身略慢 |
| 1-stage，5 CTA/MP | 0.485797 ms | 0.711536 ms | occupancy 收益主导 |
| 1-stage，6 CTA/MP | 0.750464 ms | -- | 第六 CTA 形成第二 wave，回退 |

MUTLASS collective builder 仍要求 `StageCount>=2`，因此实现方式是：

```cpp
using BuilderStageCount = mutlass::gemm::collective::StageCount<2>;
static constexpr int PipelineStages = 1;
```

builder 只提供 TiledMma 和 smem layout atom；实际 Q/K、decayed、K-inverse、
K-restored、inverse workspace layout 通过 `unstage_smem_layout(..., 1)`
构造，实际 TME pipeline 也只有一个 stage。stage1 时 named-barrier parity 必须
使用 pipeline state 的 `phase()`，不能使用恒为0的 `index()`。

### Store 路径

- G total 不再经过 shared/TME：每个 gate column owner 直接写 workspace gmem，
  normalize 从该地址重新读取。
- `sGCumsum` 保留在 shared memory，因为 gate 是 column ownership，normalize
  是 row/subwarp ownership，中间存在真实的跨 warp `16x128` transpose。
  `sGCumsum` 与 `sKInverse` alias，因此保留它不增加 SharedStorage 大小。
- P 由 consumer warp2/3 从 accumulator 直接写 workspace gmem。
- inverse 的递推输入矩阵仍在 shared memory；最终解由 solver threads 直接写
  workspace gmem。
- store warp 只剩 decayed 和 K-restored 两个 TME stores。

P/inverse 直写使 H64 从 `0.476638 ms` 降到 `0.474926 ms`，H96 从
`0.696952 ms` 降到 `0.694286 ms`；收益小，但删除了两块输出 smem、两份 TME
descriptor/store 及 P/Inverse store waits。SharedStorage 从 `30720 B` 降到
`29696 B`。

### 从 MSA max-score 迁移的优化

checkpoint `39ccddf2` 之后的逐项结果：

| 优化 | H64 batch p50 | H96 batch p50 | 说明 |
| --- | ---: | ---: | --- |
| checkpoint | 0.474926 ms | 0.694286 ms | 已提交 |
| Q/K norm reduction 交错 | 0.474165 ms | 0.693519 ms | 两条 shuffle 依赖链交错 |
| lane0 Q/K wait/release | 0.473640 ms | 0.691988 ms | lane0 barrier op + warp sync |
| cursor metadata 缓存 | 0.463852 ms | 0.675859 ms | 只在 chunk/sequence 边界更新 |
| G rolling pointer | **0.383478 ms** | **0.558169 ms** | 消除重复 row-stride 乘法 |

cursor 中缓存 `bos/seq_len/workspace_base/qk_head_idx`。head 内推进只更新
qk group；chunk 内推进只递增 workspace record；只有跨 sequence 时重新读取
cuSeqlens。该改动对 varlen 的收益预期高于 fixed path，因为不再每个 head
重复读取 cuSeqlens。

G rolling pointer 将每行地址：

```text
g_chunk_base + row * g_row_stride
```

改成每4行递增一次 `g_row_ptr`，四个 row offset 变为编译期常量。fresh asm 中
`INT.MUL.LO/HI` 数量从33降到23，H64/H96 均获得约17%的额外收益。

## 已证伪或未保留方向

| 方向 | 结果 | 结论 |
| --- | --- | --- |
| 192-thread CTA | producer-first/consumer-first 都被 runtime 以 invalid argument 拒绝 | 保留256-thread squad shell |
| 6 CTA/MP | H64 `0.750464 ms` | allocator/驻留形成第二 wave，保留5 CTA |
| 4 threads/column inverse | correctness 通过，H64 `0.463852 -> 0.597392 ms` | scalar FMA + group shuffle 增加 issue 压力，已回退 |
| P 使用 BST2 转换 | 普通 JIT 能运行，resource build 报 `FOP.MOV.BST2 invalid operand` | 保留稳定 BST4 |
| 强制 BST4 reciprocal intrinsic | 当前 mcc frontend 不暴露对应 builtin | 不保留未声明 intrinsic |
| total 全程寄存器并二次 restore | H64 回退到约 `0.554 ms` | 增加 full-consumer barrier 和长 live range |
| 完全删除 shared cumsum | 需要把 normalize 改成 column ownership，并新增跨 warp row norm reduction | 当前 alias 不占额外 smem，不值得 |
| store warp 全部 lane0-only | H64 `0.383478 -> 0.383225 ms`，H96 `0.558169 -> 0.559418 ms` | 收益不可复现，已回退 |

## Correctness 和资源

最终候选验证：

- fixed persistent：`T=2048,H=3`，decayed/K-restored/inverse/P/total 与 GPU
  reference 对齐；误差处于 BF16 rounding 范围。
- varlen：sequence lengths `[17,31,64,79]`，跨 sequence/chunk 后所有实际
  workspace records 均完整写入且无 NaN。workspace padding gaps 保持未写是
  预期 ABI 行为。
- resource build：`-save-temps=obj -resource-usage`。

```text
max_block_size:             256
SharedStorage:              29696 B
temp_reg_count:             94
shared_reg_count:           164
private_memory_size:        0
rtStackSize:                0
local_mem_used_in_cluster:  0
spill load/store:           0 / 0
```

`94 * 256 * 5 = 120320`，仍低于每 MP 131072 个 register；五个 CTA 的 shared
需求为 `148480 B`，也低于192 KiB。

## 后续优先级

1. 从最终 asm 重新定位 gate `RCP/EXP2` 和 normalize `RSQRT` 的特殊函数延迟，
   优先做 source-level ILP，不直接引用未暴露的 backend intrinsic。
2. 对 varlen 增加正式 prepare-only benchmark，而不是只用 smoke/correctness
   harness；分别报告 metadata kernel 和 prepare kernel latency。
3. 优化 K2 前先固定 K1 workspace ABI：decayed 的物理 row 顺序是
   `[K0..7,Q0..7,K8..15,Q8..15]`，K2 必须按同一约定消费。

## 开发约束

- 每次 header 改动使用新的 `MATE_WORKSPACE_BASE`，避免复用 stale JIT binary。
- 性能与 resource build 分开 fresh compile；普通运行成功不代表
  `-save-temps -resource-usage` 一定能通过。
- 先检查 `Spill load/store`、private memory 和 stack，再用 temp register
  推算 occupancy。
- 不用 min 宣称收益；长 shape 使用 batch-amortized p50，并同时保留 p90/max
  用于判断噪声。
