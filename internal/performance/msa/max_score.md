# MSA max-score

## 范围与入口

生产 max-score 只有一条 generic MUTLASS 路径。它用编译期 kernel 参数选择
SQMMA 的 tile geometry，用 device-resident metadata 描述每次调用的实际序列
长度、页映射和 causal offset；不会为某个 Q/K 长度或物理页数另设一条入口。

主要入口和实现位置：

- public dispatch：[`mate/msa_interface.py`](../../../mate/msa_interface.py)；
- 参数检查、MUTLASS JIT 配置和 module cache：
  [`mate/jit/msa_ops.py`](../../../mate/jit/msa_ops.py)；
- FFI 模板：
  [`maxscore_kern.j2`](../../../csrc/templates/attention/msa/maxscore_kern.j2)；
- builder、TME warp-specialized collective 和 work scheduler：
  [`msa_maxscore.hpp`](../../../include/mate/attention/msa/msa_maxscore.hpp)、
  [`mp31_msa_maxscore_collective_tme_warpspecialized.hpp`](../../../include/mate/attention/msa/collective/mp31_msa_maxscore_collective_tme_warpspecialized.hpp)、
  [`msa_maxscore_kernel_tme_warpspecialized.hpp`](../../../include/mate/attention/msa/kernel/msa_maxscore_kernel_tme_warpspecialized.hpp)、
  [`msa_maxscore_tile_scheduler.hpp`](../../../include/mate/attention/msa/kernel/msa_maxscore_tile_scheduler.hpp)。

一次调用的流程是：

1. Python 侧把 Q/K、长度数组和页元数据整理成 contiguous tensor，并检查
   dtype、layout、head ratio 和输出 contract；
2. 根据 dtype、dense/paged、causal、head dimension、head ratio 和 `tile_q`
   取得缓存的 MUTLASS module；
3. FFI 将 `cu_seqlens_q`、`cu_seqlens_k`、`qo_offset`、page table 和
   `kv_page_indptr` 作为 device 指针传给 scheduler；
4. CTA 由 scheduler 处理一个或多个 `(batch, q tile, KV head, K partition)`
   work item，输出该 work item 所拥有的 max-score 行。

## Kernel 结构

每个 CTA 使用 TME warp-specialized pipeline：producer warp squad 负责 Q/K
搬运和 barrier 进度，consumer warp squads 从 shared memory 取 tile，执行
SQMMA，然后在寄存器中完成 row-wise max。Q/K 的共享内存布局和 tile geometry
由 MUTLASS collective builder 生成；paged K 的每个逻辑 page 通过 page table
查到物理 page 后再发 TME copy。

`ParallelKTiles` 只在 `Hq/Hkv == 1` 时打开。打开时，不同 CTA 可以处理同一
Q/head work 的不同 K 分区；每个输出元素仍只有一个 owner，不需要跨 CTA
reduce 或 atomic max。GQA work 以 KV head 为调度单位，避免让多个 CTA 写同一
个 max-score 元素。

`tile_q`、MMA tile 和线程数是编译期 geometry，不是运行时长度 contract：

- FP8 E4M3 使用对应的 FP8 SQMMA 形态；
- BF16 使用 BF16 SQMMA，较大的 Q work 会在一个 CTA 内合并更多 Q 行；
- 短 Q 或较大的 head ratio 会选择较小的 Q tile，以控制寄存器和线程数；
- `TileKV` 固定为 128，paged KV 的 page size 也必须为 128。

实际 `q_len`、`kv_len` 可以小于编译期上界。scheduler 从 cumulative lengths
计算当前 batch 的有效 Q/K 范围；尾部 Q 行、尾部 K page 和 causal future
元素由 mask 处理，不依赖输入 buffer 的旧值。

## Causal mask 与寄存器分配

causal boundary 的正确顺序是：

1. SQMMA 将结果写入 accumulator；
2. 只有不是 fully-valid 的 tile 才调用 `apply_score_mask`，通过 accumulator
   的 `layout_acc_mn` view 原地把无效元素设为 `-inf`；
3. 所有 tile 都进入同一个 `store_rowmax`，先做向量 max，再在 reduction
   group 内用 shuffle 完成 N 维归约和 store。

不要把 causal predicate 作为 `store_rowmax<true>` / `store_rowmax<false>`
模板参数的一部分。`MUTLASS_DEVICE` 函数会 force-inline；模板布尔值会使
完整展开的 mask/reduce CFG 出现多份实例。即使 CTA 级外层条件对整个 warp
一致、运行时没有 warp divergence，编译器仍需为 kernel entry 保留所有编译期
路径，不能假设两份展开循环可以自动合并。

mask 和 reduce 混在同一个展开循环时，坐标、边界比较、predicate、`float4`
或 `float2` max 中间值以及 shuffle 值会有重叠 live range。先 mask 再 reduce
把两阶段分开：mask 阶段的坐标和 predicate 在 reduction 开始前死亡，物理
寄存器可以复用；accumulator view 也不会额外分配一个 score fragment。这是
MUTLASS generic kernel 保持寄存器可控的必要写法。

对于 fully-valid tile，外层 guard 只跳过 mask 循环；不能跳过统一的 reduction
和 store 逻辑。对于 causal boundary tile，mask 条件必须保持：

```text
logical_k <= q_local + qo_offset[batch]
```

mask 阶段只检查 K-tail 和 causal 上界；`token_row < q_count` 不再复制到每个
score predicate 中。无效 Q 行仍由统一的 `store_rowmax` 通过 `row_valid` 抑制
写出，因此不会改变输出语义，同时避免让 Q-tail 条件和 K/causal 条件形成
三重展开 predicate 链。这样同一套代码仍覆盖 causal/noncausal、partial page
和 ragged batch。

## Generated TileLang `.mu` 对齐实验

调优时保留了原 TileLang 生成的固定形状参考文件
`/tmp/msa_maxscore_fp8_q3584_kv128k_checkpoint.mu`，并对照其 device `.s`：
它使用 640 threads、128 producer + 512 consumer、Q 常驻和 K 双 stage。
直接移植一段扁平 mask 表达式没有收益（generic temp 约 93→94），因此没有
保留该实验；真正有效的是移植 `.mu` 的 source structure：mask 阶段按 N
列外层、逐列立即写回 accumulator，再进入唯一的 rowmax reduction。

在 MP31、Q=3584、KV=131072、D=128、Hq/Hkv=1、dense causal、全零输入下，
独立 cache 的生成汇编资源为：

```text
FP8 generic M-major baseline: 91 temp regs, shared 159, barriers 7, 0 spill
FP8 N-major mask/reduce:      63 temp regs, shared 159, barriers 7, 0 spill
BF16 N-major mask/reduce:     60 temp regs, shared 164, barriers 5, 0 spill
```

FP8 device-only raw benchmark（MUSA event，warmup 30、repeat 200）约为
`0.254 ms / 473T`（paged 2-D）；同一进程交替 A/B 中，N-major 再把 K-tail
和 causal 上界合并为一个有效上界，相对三重 predicate 为 `454.9T→458.4T`
（约 +0.8%）。BF16 同样的 A/B 为 `281.5T→284.5T`（约 +1.0%）。
这些数字不包含首次 JIT 编译；当前版本的 BF16 dense raw benchmark 为
`0.396 ms / 303.6T`（warmup 30、repeat 100）。正式 correctness 矩阵（FP16/BF16/FP8、
dense/paged、GQA、tail、flat page table）为 `12 passed`。

`artifacts/msa/` 保存了可复用的 raw benchmark、resource summary 和物理
寄存器 live-range 分析脚本。分析汇编时应使用独立 `MATE_WORKSPACE_BASE`
和 `-save-temps=obj -resource-usage`，避免旧 `.mu`/`.so` cache 掩盖源码
变化；显式 `Spill load/store` 为 spill 判断依据，当前候选均为 0 spill。

### FP8 600T 阶段

在同一 generic MUTLASS contract 上，FP8 的 K pipeline 从两 stage 改为一
stage。max-score 每次 SQMMA 后的寄存器 rowmax 和 store 已足以遮蔽下一次 TME
load；第二个 K stage 增加的 shared-memory stage、barrier 和 phase state 反而
更贵。Q=3584、KV=131072、paged-2D causal metadata、全零输入的 100-sample
A/B 从约 `0.238 ms / 506T` 降到 `0.216 ms / 557T`。MUTLASS collective
builder 仍保留自身要求的最低 dispatch-policy stage count，这里调整的是实际
K shared-memory pipeline stage。

causal/tail mask 不能简单假定只发生在最后一个 visible K tile：当第一行和
最后一行的 causal 上界跨过 page 边界时，倒数第二页也可能对前几行部分可见。
当前实现改为在每个 Q-work 的 prologue 一次性计算 `first_masked_k_tile`：

```text
first tail tile   = floor(kv_len / TileKV), if kv_len has a tail
first causal tile = floor(max(q_local_begin + qo_offset + 1, 0) / TileKV)
first masked tile = min(first tail tile, first causal tile)
```

因为 `QTokensPerTile <= TileKV`，每个 Q-work 至多有两个这样的 boundary tile。
K hot loop 只保留 `k_tile_idx >= first_masked_k_tile`，完整的逐 score predicate
只在 boundary 执行。不要把 boundary 另行模板实例化；实测把 masked/unmasked
SQMMA+reduce+store 展开成两份会使 p50 退化到约 `0.311 ms / 387T`。

最后，max-score 输出已经由 FFI 保证为 contiguous FP32
`[total_q, num_qo_heads, max_k_tiles]`，因此 store 直接使用等价的 `int64`
线性 offset，不再在每个 K tile 构造 MUTE 3-D tensor 和 slice。正确的 boundary
版本因此从约 `590T` 提升到稳定的 `0.19654 ms / 611.9T`（warmup 100、repeat
400）。同一阶段还移除了 device CUDA flags 中位于 `-Od3` 之后的重复 `-O2`；
host 编译仍由 JIT build system 使用 `-O2`。fresh resource build 为 `57` temp
registers、`186` shared registers、`5` async barriers、`0` private memory、无
spill；640 threads/CTA 下寄存器仍不限制 3 CTA/MP occupancy。

### FP8 700T 阶段

600T 版本的汇编显示，每个 K tile 的两条 output row 都重复执行 64-bit
`q/head -> linear offset` 地址计算，而且两个独立 rowmax reduction 被源码的
外层 `for m` 串行化。700T 版本做了两项不改变 kernel contract 的调整：

1. consumer 在进入 K loop 前，根据 `q_abs_begin`、`head_kv` 和 thread-to-row
   mapping 一次性计算最多两个 `output_row_base`；hot store 只做
   `output_row_base + k_tile_idx`。
2. 先交错累积两个 row 的 vector max，再交错执行两条 shuffle reduction 链，
   最后分别 store。这样 FOP/shuffle 获得独立 ILP，不必等待一整条 rowmax 链
   完成后再开始下一条。

在 Q=3584、KV=131072、paged-2D causal metadata 上，row-base 预计算先把
全零 p50 从 `611.9T` 提升到约 `634.1T`；交错 reduction 后，warmup 200、
repeat 1000 的稳定结果为 `0.16844 ms / 714.0T`，p90 `0.17512 ms`。随机输入
warmup 100、repeat 400 为 `0.20308 ms / 592.2T`。fresh resource build 为
`58` temp registers、`183` shared registers、`5` async barriers、`0` private
memory、无 spill，仍满足 3 CTA/MP occupancy。

Q 提前释放的原则是正确的：最后一次 SQMMA 的 `warpsquad_wait()` 返回后，Q
shared tile 已不再被 MMA 使用，可以在 reduce/store 前 release。但本基准的
metadata schedule 为每 CTA 恰好一个 Q-work，没有下一份 Q 可加载；在 K hot
loop 中增加 last-tile 判断会把约 `634.1T` 降到 `607.8T`，因此当前没有保留
该实现。它应作为 multi-Q-work persistent path 的独立优化，并避免污染
one-work fast path。`enable_k_prefetch=false` 的同配置 A/B 也从约 `607.8T`
降到 `603.3T`，所以 KStages=1 时仍保留 descriptor prefetch。

## Per-MP metadata + persistent scheduler

变长不能通过每个 CTA 重新 decode 全局 batch/work 状态来解决。当前实现
增加了同一 JIT module 的 `*_metadata` entrypoint：在同一 stream 上先运行
一个 128-thread device kernel，按实际 Q-work 的可见 K tile cost 把连续 Q-work
范围分给逻辑 MP slots；随后主 kernel 仍使用 persistent scheduler，只读取本
MP 的范围。metadata workspace 为 `int32[num_mps, 2]`：

```text
{q_work_begin, q_work_length}
```

K-parallel 时主 kernel 的 1-D `blockIdx.x` 分成
`mp_slot = blockIdx.x / CtasPerMp` 和 `cta_slot = blockIdx.x % CtasPerMp`；前者
索引 Q range，后者直接选择 K partition，partition group 在 prologue 中由
`k_partitions` 推导。persistent stride 仍保持为 K partition 数；没有 host
readback、atomic work queue 或 compact work-item list。这样 graph capture 可以
使用 Python 侧预分配的固定地址 `MsaRuntimeMetadata.maxscore_schedule`。
`HasMetadata` 是 max-score builder 的编译期 option；因此每个 JIT module
只有一个 maxscore device entry（metadata-enabled 或 legacy），不会在同一
module 内同时实例化两个主 kernel。

metadata 专用 kernel 只在 CTA prologue 读取一次范围；persistent loop 的
stride/end 状态由这份本地 range state 维护，不在每个 K tile 重新读取 metadata。

一个容易被低估的 scheduler 陷阱：metadata range 的 next-work stride 固定为
`k_partitions` 时，`q_work_idx` 和 `k_partition_idx` 已经可以从上一个 work
直接递推，不能在每次迭代重新对 `work_idx` 做 divmod。一次额外的 divmod 不只是
增加整数指令，它会改变 loop CFG 和临时值的 live range，使编译器无法沿用原有
transparent outer-loop 的 MMA/TME 调度；实测无 spill 也能让 FP8 从约 500T 降到
约 314T。改为 `q_work_idx += 1`、保留 partition 后，metadata path 回到约 500T。

小 decode 不会无条件付出 schedule 的代价。host 以未 padding 的有效 K-tile
数计算一个 Q-work 阈值：

```text
q_work_threshold = max(2, ceil(8192 / valid_k_tiles))
```

只有 `q_work_count >= q_work_threshold` 且不在 TileQ16 小块保护路径时才启用
metadata；因此短 KV 需要更多 Q-work 才进入 schedule，而长 KV 可以较早进入。
这里的 Q-work 是
`(batch, Q tile, KV head)`，不是原始 Q token 数；例如 FP8 TileQ16 下 Q=1..16
仍是一个 Q-work。这个规则把 metadata builder 的每次 launch 成本纳入 dispatch，
避免只针对单 Q 的特例。进入 schedule 后再按 Q-work 数缩小逻辑 MP-slot 数，避免
全设备 launch 后大量空 CTA；大 prefill 仍使用所有 MP。metadata 和主 kernel
在同一 stream 顺序发射，旧调用不提供 workspace 时由 Python 临时分配，长期/graph
路径应复用 runtime metadata workspace。

## Runtime MP count 与 occupancy

MUTLASS launch 在 FFI 中从当前 device 查询
`KernelHardwareInfo::query_device_multiprocessor_count(device_id)`，写入
`hw_info.sm_count`；scheduler 不写死 56 或 64 个 MP。

当 `ParallelKTiles` 为真时，scheduler 的目标是 3 CTA/MP；否则目标是 1
CTA/MP。实际 launch grid 为：

```text
target_ctas = sm_count * ctas_per_mp
grid_x      = min(target_ctas, max(total_works, 1))
```

每个 CTA 完成当前 work 后以 `gridDim.x` 为步长继续取 work，因此这是一个
persistent grid。`target_ctas` 是调度目标，不等于硬件一定能同时驻留的 CTA
数；最终 occupancy 仍由线程、寄存器和 shared memory 三个资源共同决定。

对 MP31，计算上限应在运行时读取，而不是抄入代码：

```text
thread_bound = floor(maxThreadsPerMultiProcessor / threads_per_cta)
reg_bound    = floor(regsPerBlock / (threads_per_cta * regs_per_thread))
smem_bound   = floor(sharedMemPerMultiprocessor / smem_per_cta)
resident_cta = min(thread_bound, reg_bound, smem_bound, ctas_per_mp)
```

allocator 可能按寄存器分配粒度取整，所以 `reg_bound` 是上界；最终值要以
生成的 device assembly/resource report 为准。`musaInfo` 可用于确认本机的
`multiProcessorCount`、`maxThreadsPerMultiProcessor`、`regsPerBlock` 和
`sharedMemPerMultiprocessor`：

```bash
musaInfo | rg "multiProcessorCount|maxThreadsPerMultiProcessor|regsPerBlock|sharedMemPerMultiprocessor"
```

## 支持矩阵与输出 contract

| 维度 | generic MUTLASS contract | 约束 |
| --- | --- | --- |
| Q | packed rank-3 `[total_q, Hq, D]` | Q/K dtype 相同；`total_q` 可由多条序列拼接 |
| dense K | rank-3 `[total_k, Hkv, D]` | 不传 page table |
| paged K | rank-4 `[physical_pages, 128, Hkv, D]` | page size 必须为 128 |
| 2-D paged map | `page_table[batch, max_pages]` | 每个 batch 的逻辑 page 映射到物理 page |
| flat paged map | 一维 page indices + `kv_page_indptr[batch+1]` | 不能与 2-D page table 同时传入 |
| dtype | FP16、BF16、FP8 E4M3 | Q/K 必须同 dtype；输出为 FP32 |
| head dimension | 正数且为 8 的倍数 | Q/K 最后一维必须相同；常用 public workload 为 `D=128` |
| heads | MQA/GQA，`Hq % Hkv == 0` | head ratio 进入编译期 MMA geometry |
| mask | causal 与 noncausal | causal 的 `qo_offset` 为 device-resident runtime 输入 |
| 长度 | ragged `cu_seqlens_q/k` | 每个 batch 可有不同 Q/K 长度 |
| 尾部 | partial Q tile、partial K page、padding tile | 无效 score 写成 `-inf` |
| output | contiguous FP32 `[total_q, Hq, max_k_tiles]` | `max_k_tiles = ceil(max_seqlen_k/128)` 向上补到 128 的倍数 |
| preallocated output | 复用调用方的 FP32 buffer | Python 调用入口先填 `-inf`，不能依赖调用前内容 |

max-score 是 dense/proxy pass；`sparse_prefill` 和 `sparse_decode` execution
plan 不是它的输入。先生成 dense/proxy max-score，再把结果交给
`sparse_topk_select`。

FFI 层还会拒绝以下情况：page size 不是 128、Q/K dtype 不同、head ratio
不整除、page table 与 `kv_page_indptr` 混用、输出不是 contiguous FP32，或
metadata 的 rank/dtype/device 不匹配。

## 正确性验证

在 MP31 MUSA 设备上运行 max-score contract 矩阵：

```bash
MUSA_VISIBLE_DEVICES=2 \
PYTHONPATH=. \
/home/user/miniforge/envs/mudnn_py310/bin/python3.10 -m pytest \
  tests/test_msa_interface.py::test_msa_output_maxscore_matches_reference \
  tests/test_msa_interface.py::test_msa_maxscore_runtime_offset_kv_tail \
  tests/test_msa_interface.py::test_msa_maxscore_flat_page_indices -q
```

这组测试覆盖 FP16/BF16/FP8、dense/paged、GQA、causal/noncausal、ragged
length、partial K page、runtime offset、flat page indices 和预分配输出复用。
若需要运行整个 MSA interface contract：

```bash
MUSA_VISIBLE_DEVICES=2 \
PYTHONPATH=. \
/home/user/miniforge/envs/mudnn_py310/bin/python3.10 -m pytest \
  tests/test_msa_interface.py -q
```

## Public stage benchmark

下面的命令测 public max-score stage（包括 output 初始化、Python/FFI wrapper
和 runtime metadata），不是单独的 device kernel 时间。`--dtype` 可取
`fp8e4m3` 或 `bf16`；去掉 `--zero` 使用随机输入。

```bash
MUSA_VISIBLE_DEVICES=2 \
MATE_MUSA_ARCH_LIST=3.1 \
MATE_WORKSPACE_BASE=/tmp/msa-mutlass-maxscore \
/home/user/miniforge/envs/mudnn_py310/bin/python3.10 \
benchmarks/bench_msa_fwd.py \
  --mode prefill --lengths 131072 --q-len 3584 \
  --dtype fp8e4m3 --q-heads 8 --kv-heads 1 \
  --skip-dense --zero --warmup 100 --repeat 500
```

BF16 只需把 `--dtype fp8e4m3` 改为 `--dtype bf16`。decode 或其他 ragged
长度用同一 benchmark 的 `--mode decode`、`--lengths` 和 `--q-heads/--kv-heads`
参数；报告时应保留 p50/p90 和 dtype、Q/K 长度、head ratio、MP 数。

## Resource/assembly 检查

需要解释寄存器、barrier 或 occupancy 时，使用独立 cache 导出 resource
usage，避免复用旧 module：

```bash
MUSA_VISIBLE_DEVICES=2 \
MATE_MUSA_ARCH_LIST=3.1 \
MATE_WORKSPACE_BASE=/tmp/msa-mutlass-resource \
MATE_EXTRA_MUSAFLAGS="-save-temps=obj -resource-usage" \
/home/user/miniforge/envs/mudnn_py310/bin/python3.10 \
benchmarks/bench_msa_fwd.py \
  --mode prefill --lengths 4096 --q-len 4096 \
  --dtype bf16 --q-heads 8 --kv-heads 1 \
  --skip-dense --zero --warmup 1 --repeat 1
```

先看 compiler resource summary，再在生成的 device `.s` 中核对：

```bash
rg -n "Register usage|Local memory|Stack frame|Spill load|Spill store" \
  /tmp/msa-mutlass-resource -g '*.log' -g '*.txt'
find /tmp/msa-mutlass-resource -name '*-musa-mtgpu-mt-musa-mp_31.s' -print
```

重点检查 `.temp_reg_count`、`.shared_reg_count`、`.async_bar_count`、
`.private_memory_size`、`TCE.SQMMA` 的 M/N/K 和 barrier wait/arrive 顺序。
只有显式 `Spill load/store` 才作为 spill 证据；`private_memory_size` 单独
不能证明发生了寄存器 spill。

## End-to-end scheduler cost and dense/sparse dispatch (2026-08-26)

Device-only maxscore throughput is not sufficient to choose runtime dispatch.
The relevant sparse latency is:

```text
metadata -> maxscore -> top-k select -> sparse forward
```

The metadata builder originally restarted its weighted-Q prefix scan at zero
for every MP row, so serial work was proportional to
`num_mps * q_work_count`. At FP8 Q=4096/KV=4096, including the metadata launch
on every iteration measured:

| Scheduler scan | metadata + maxscore p50 |
| --- | ---: |
| restart from Q work zero for every MP row | 2.967 ms |
| one monotonic scan per partition group | 0.242 ms |

The replacement preserves the existing weighted boundaries exactly: 10,000
randomized CPU schedule comparisons matched bit-for-bit, and all 16 maxscore
interface/varlen tests passed.

FP8 TileQ128 was also unsafe for small-Q, highly partitioned KV shapes.
Q64/KV64K and Q512/KV32K could hang or report a barrier failure. Keeping
`max_seqlen_q <= 512` on TileQ16 avoids that path while preserving the long-Q
TileQ128 configuration. Q64/KV64K then completed at 0.195 ms for metadata +
maxscore.

For TP8-local FP8 (`QH=8`, `KVH=1`, `D=128`, page 128, top-k 16), interleaved
paired E2E timing supports this conservative policy:

| Per-sequence max Q | Sparse when KV is at least |
| ---: | ---: |
| 1 | 4096 |
| 2-128 | 8192 |
| 129-512 | 32768 |
| >512 / full prefill | 49152 |

There is no defensible single KV threshold: decode and tail-prefill queries
cross early, while full causal prefill crosses between 40K and 48K. Raw rows
and commands are under `artifacts/msa/dense_sparse_dispatch_20260826/`.
