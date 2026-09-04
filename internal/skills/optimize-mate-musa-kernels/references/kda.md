# KDA Optimization Notes

Use these notes for the split KDA prefill implementation. K1 prepares per-chunk
workspace records; K2 consumes them while carrying recurrent state. Optimize and
measure the two kernels separately during development, then report their combined
latency for the public operation.

Keep the checked-in benchmark surface on `benchmarks/bench_chunk_kda.py`. Use a
temporary external harness for K1/K2-only diagnosis instead of adding permanent
split-stage benchmark scripts or result JSON files.

## Source Map

- Shared problem, policy, and workspace definitions:
  `include/mate/flat/kda/chunk_kda_problem.hpp`,
  `include/mate/flat/kda/chunk_kda_metadata.hpp`,
  `chunk_kda_mp31_policy.hpp`, and `chunk_kda_workspace.hpp`
- K1 kernel and collective:
  `include/mate/flat/kda/kernel/chunk_kda_prepare_kernel.hpp` and
  `include/mate/flat/kda/collective/mp31_chunk_kda_prepare_collective_tme.hpp`
- K2 kernel and collective:
  `include/mate/flat/kda/kernel/chunk_kda_recurrence_kernel.hpp` and
  `include/mate/flat/kda/collective/mp31_chunk_kda_recurrence_collective_tme_warpspecialized.hpp`
- Scheduler: `include/mate/flat/kda/kernel/chunk_kda_tile_scheduler.hpp`
- Performance history: `internal/performance/kda/README.md` and `k2.md`

The policy and working tree evolve. Recompute resources and read the actual warp
maps rather than copying the CTA-per-MP values from an older performance table.

## Why the Split Helps

K1 contains chunk-parallel gate, normalization, KKT/QK, inverse, and workspace
preparation. K2 contains the serial recurrent state traversal. Splitting them:

- exposes K1 chunk/head parallelism;
- shortens each entry's worst register live set;
- lets K1 and K2 choose different thread counts, shared-memory footprints, stage
  counts, and persistent grids;
- pays workspace traffic that must be measured against the occupancy and register
  benefits.

Keep the workspace ABI centralized. K1's physical row order, matrix padding, and
record numbering are K2's input contract; do not duplicate them as unrelated
constants in each collective.

## K1 Combined SQMMA and Warp Ownership

K1 packs K-decayed and Q-decayed into one 32-row `Decayed` operand and performs one
logical `Decayed @ K_inverse^T` 32x32x128 operation. The same accumulator contains
KKT and QK/P rows. A deliberate physical row permutation makes:

- consumer warps 0/1 own KKT rows and run the inverse path;
- consumer warps 2/3 own QK rows and directly store P.

All four consumer warps must first execute the same SQMMA and commit/wait. The 2+2
subroles diverge only after the accumulator is ready. Do not move those subroles
around duplicated static SQMMA copies; a complete squad must issue the same
collective instruction.

For the current K1 dependency graph, keep the consumer-first producer/consumer
branch inside one common transparent work loop. Hoisting the top-level role branch
into two copied scheduler loops preserved SQMMA/TME work but enlarged the control
flow and slightly regressed measured priority shapes. This is a K1-specific result:
the post-SQMMA inverse/P subroles and per-chunk barriers limit useful independent
cross-work progress.

The producer side loads Q/K/G and performs remaining TME workspace stores according
to the current kernel map. Preserve a full 128-thread producer squad shell when
required by MP31 launch rules even if one warp is reserved.

### K1 storage choices

- Store G total directly from its column owner to workspace global memory when no
  cross-warp transformation is required.
- Keep G cumsum in shared memory when it performs the real column-owner to row-
  owner transpose needed by normalization.
- Direct-store P from its accumulator-owning warps.
- Let inverse solver threads write the final inverse directly; retain only the
  shared triangular workspace required by the solve.
- Keep decayed and K-restored as TME stores when their consumer layout and volume
  justify it.
- Alias G cumsum and K-inverse storage only after proving their lifetimes do not
  overlap. Load raw values needed after an alias transition into registers before
  overwriting the shared buffer.

K1 may use a builder stage count that differs from the physical pipeline stage
count. When un-staging a builder layout, derive every operand layout consistently
and use pipeline-state `phase()` for parity; a one-stage `index()` is always zero
and is not a phase bit.

## K1 Register and Address Optimizations

- Split each 128-element normalization row across enough lanes to keep q/k/inverse
  vector arrays below the allocator cliff.
- Interleave independent Q and K reduction chains to hide shuffle/SFU latency when
  it does not extend the live set.
- Restrict pipeline wait/release operations to the elected lane, followed by the
  required warp synchronization.
- Cache cursor fields such as sequence base, sequence length, workspace base, and
  head mapping. Update only the subset that changes at a chunk/head/sequence
  boundary.
- Replace repeated `base + row * stride` reconstruction with rolling pointers and
  compile-time row offsets. Confirm the intended integer multiply/address chain
  disappeared from assembly.

Removing shared cumsum, increasing inverse subwarp parallelism, or holding totals
in every consumer register can extend live ranges or add synchronization. Treat
those as experiments, not automatic improvements.

## K2 Role Graph

K2 uses four physical warp squads:

1. Producer: TME loads prepared decayed, K-restored, V, inverse, and P data.
2. Output: computes `Decayed @ State`, forms residual, applies inverse, and performs
   the P/output epilogue.
3. State0: recurrent update for one value-column slice.
4. State1: recurrent update for the other value-column slice.

The output squad's Decayed accumulator is arranged so half the warps own K-state
and half own Q-state. The K half forms `V - K@State`; the Q half keeps the bridge
for final output. The output squad then computes inverse@residual and publishes U.
P@U in the output squad overlaps `K_restored^T@U` in the two state squads.

The core barriers represent data ownership, not arbitrary synchronization:

```text
StateCommitted: state squads publish the current state snapshot
ResidualReady: output squad publishes V - K@State
UReady:        output squad publishes inverse@residual
UConsumed:     state squads finish K-restored^T@U
```

Move waits only after proving the consumer's first use and producer's overwrite
point. Removing a wait because the data “looks ready” can break compiler fence
pairing even before it creates a runtime race.

## K2 Layout and Commit Rules

Choose the state-squad N atom so squads own disjoint value-column slices. A larger
atom that replicates a complete C tile in both squads wastes compute and makes
shared state commits racy.

Distinguish three state descriptions:

- external API storage order;
- C++ tensor view coordinates and stride;
- mathematical matrix orientation used by SQMMA.

Name all three when reviewing a transpose. The same bytes may be externally VxK,
exposed through a KxV view, and indexed in shared memory according to the B operand.

Keep KU's accumulator in canonical SQMMA layout for the GEMM. The validated
`commit_state` path converts FP32 groups to BF16, performs the required in-warp
4x4 transpose with packed pair shuffles, and then issues a contiguous vector store
along K. The shuffles are justified by the resulting vectorized commit; they are
not a substitute for understanding the C fragment. For U and the Q-state bridge,
prefer the MMA-derived R2S tiled copy and an explicit internal-to-natural layout
composition rather than adding another ad-hoc transpose.

For swizzled V/U/state:

- derive storage from the MMA consumer layout;
- use tensor references so pointer swizzle participates;
- prove packed-4/packed-8 starts across representative rows;
- use a permuted TME/global view only when the composed mapping is supported and
  verified;
- do not add a warp shuffle merely because logical and physical columns differ if
  a vectorized R2S copy can perform the permutation more cheaply.

Do not make a permuted KU accumulator participate in the original GEMM unless its
operand partition is also redesigned; a commit-time permutation and a compute-time
permutation are not interchangeable.

## K2 Persistent Scheduling

K2 recurrence requires one work item to own all chunks of a `(sequence, head,
value-slice)` state chain. Persistent scheduling may distribute complete work
items across a fixed grid, but must not split one chain between CTAs.

Use measured resident CTAs to cap the fixed grid. Wave-boundary bimodality is a
strong reason to use a persistent grid; confirm with raw latency clusters rather
than a single percentile.

Keep Producer, Output, and State role branches outside their own work loops and put
`__musa_loop_transparent_outermost()` inside each loop when the roles need
independent progress. Without the marker, loop-invariant motion can extend values
across work items and sharply increase entry registers.

At a work boundary, account for every publication. State may publish an initial
snapshot plus one snapshot per chunk while output consumes only the chunk inputs.
If the final publication is not consumed before the next work reuses the same
stage/phase, the kernel can hang. Handle the drain outside the chunk hot loop so a
last-chunk branch does not damage scheduling.

Treat varlen separately: `n_chunks` changes work cost, so a uniform fixed grid may
be imbalanced even if its barrier protocol is correct.

## KDA Occupancy and Spill Decisions

Calculate K1 and K2 independently. K1 commonly benefits from reducing shared
memory enough to admit more persistent CTAs; K2 is often register-limited because
two state squads retain FP32 recurrent accumulators.

- Do not force a higher K2 minimum-CTA launch bound if it introduces spill.
- Do not assume removing initial state lowers the whole entry's register count;
  inspect the exact specialization and worst static path.
- A 128-byte stack frame is a real local-memory/lifetime regression even when
  explicit spill bytes are zero.
- Splitting value dimension changes accumulator ownership, TME layout, and state
  commit mapping together. It is not a scheduler-only knob.
- Compare priority head counts on both sides of a wave boundary and inspect p90 for
  bimodal cases.

## Metadata and Varlen

Build sequence/chunk prefixes on the GPU. Parallel block scan plus per-partition
search avoids serialized 64-bit accumulation/division and avoids a host readback.
Keep a lightweight device bypass for trivial fixed cases only when it does not add
host synchronization.

Use `int32_t` for bounded token/head/work indices and prefix values when the public
limits prove it safe. Retain 64-bit arithmetic only for byte offsets or products
that can exceed 32 bits. Verify the change in generated address arithmetic rather
than assuming narrower source types reduce registers.

## KDA Validation Matrix

For K1, compare every workspace field against a GPU reference, including padding
semantics and varlen records. For K2, compare output and final state separately.

Include:

- fixed and varlen sequences crossing chunk boundaries;
- initial state and no initial state;
- final-state enabled and disabled;
- the smallest shape that forces a persistent CTA to take a second work item;
- value-slice boundaries and priority head counts around wave transitions;
- strong gate values and normalized Q/K;
- FP32/BF16 state modes supported by the path.

After correctness, fresh-build both entries with resource reporting. Record stack,
private/local memory and spill in addition to temp registers and shared memory.
Use temporary K1/K2 timings only for diagnosis, and report the checked-in benchmark
with one event covering K1+K2. Do not add independently measured p50 values and
call the sum an end-to-end p50.
