# MSA Optimization Notes

Use these notes for MATE's MSA sparse-forward and max-score paths. Always inspect
the active builder and launched entry first: the current MUTLASS sparse-forward
kernel and the TileLang/fixed max-score experiments have different contracts,
thread counts, stage counts, and scheduling goals.

## Source Map

- Sparse-forward builder: `include/mate/attention/msa/msa_fwd.hpp`
- Sparse-forward collective:
  `include/mate/attention/msa/collective/mp31_msa_fwd_collective_tme_warpspecialized.hpp`
- Warp-specialized kernel:
  `include/mate/attention/msa/kernel/msa_fwd_kernel_tme_warpspecialized.hpp`
- Query-pair union kernel and scheduler:
  `include/mate/attention/msa/kernel/msa_fwd_pair_union_kernel_tme_warpspecialized.hpp`
  and `msa_fwd_pair_tile_scheduler.hpp`
- Max-score performance history: `internal/performance/msa/max_score.md`
- Register-allocation comparison: `internal/performance/msa/maxscore_regalloc.md`

Performance documents are snapshots. Recheck the source before repeating their
stage counts, consumer counts, resource values, or timings.

## Current Sparse-Forward Layout Model

The sparse-forward path uses a physical M16 QK/PV tile. Logical head ratio 8 uses
the same physical tile; unused rows may be supplied by TME out-of-bounds fill. The
pair path instead maps two adjacent queries with eight heads each into M16.

Derive the layouts in this order:

1. Choose `TiledMmaQK` and `TiledMmaPV` from their mathematical tiles and major
   modes.
2. Select Q/K/P/V shared-memory atoms from the MMA operation.
3. Tile each atom to the staged shape.
4. Compose Q's logical head/query mapping into the TME view.
5. Build K's TME permutation from the K consumer layout and use the matching
   permuted MMA/register-to-shared copy.
6. Build V TME from the PV B-operand layout.

The accumulator is not a natural row-major matrix. Use `layout_acc_mn` and an
identity-coordinate tensor for mask, softmax reduction, and epilogue stores. When
K uses a load permutation, restore logical column coordinates before applying
mask or interpreting output ownership.

For register-to-P shared copies, use the tiled copy derived from the permuted MMA
and a position-independent swizzle view when required. A raw pointer into the
underlying shared buffer is not equivalent to a swizzled tensor reference.

## Sparse-Forward Warp Pipeline

The current MUTLASS path has one producer squad and one MMA squad. Producer warp
0 issues Q; producer warp 1 issues K/V. Elected lanes issue TME descriptors while
the copy engine moves data.

Q, K, and V have independent pipeline state. Preserve the protocol:

```text
producer: acquire -> get barrier id -> issue TME -> increment write state
consumer: wait -> last use -> release -> increment read state
```

The useful steady state loads the next K while consuming the prior V, so one page
lookup can feed both and QK overlaps the preceding PV. Release Q immediately after
the final QK issue; keeping Q resident through softmax/PV/store blocks the next
persistent work unnecessarily.

Producer and consumer have separate persistent loops with the role branch outside.
Both loops carry `__musa_loop_transparent_outermost()`. Preserve that structure
unless an A/B proves a simpler CFG is better for the active compiler.

### Pair-union lifetime

The pair path compacts two top-k lists into CTA-local union metadata. Keep Q
acquire, union construction, and first K issue in the same producer lifecycle.
The Q-stage lifetime prevents the next work from overwriting union metadata. The
consumer's first K wait establishes metadata visibility, so adding a redundant CTA
barrier can only be justified by a demonstrated race.

Pair work must never cross a varlen request. Odd tails use a one-query work record;
the physical M16 path and epilogue must still map logical rows correctly.

## Max-score Lessons

The high-throughput fixed max-score path historically succeeded through the
combination of TME, producer/consumer warp specialization, Q-outer traversal,
register row-max, and split-K scheduling. None of those labels alone explains the
result.

- A K stage is a temporal buffer shared by all consumer squads. Binding one squad
  to one stage is the wrong model.
- All consumers should consume a ready stage concurrently and release it after
  their SQMMA use, allowing mask/reduction/store to overlap the next load.
- Row max belongs in the owning lane group when the C layout already provides one
  row owner. Writing the complete score tile to shared memory adds traffic,
  barriers, and footprint.
- Skip fully invisible causal pages at CTA granularity. Use predicates only for
  the boundary page. A CTA-uniform outer branch is cheap dynamically, but its
  source structure can still affect register allocation.
- Native N128 SQMMA beat decompositions into smaller N tiles in the measured path.
  Do not assume a smaller instruction shape is cheaper.
- K-outer/Q-inner repeated Q loads and shortened the pipeline in the tested
  contract. Use the actual output/reduction semantics before copying a scheduler
  from a logits kernel.
- Split-K helps when it fills the machine with balanced work. Increasing
  partitions after a full wave only adds waves and reduction/scheduling cost.

### Mask and reduction source structure

A historical fixed mirror showed that two force-inlined, fully-unrolled
masked/unmasked reduction specializations inflated the entry's worst-path register
count. The successful structure was:

1. Apply the mask in place through a logical accumulator view.
2. End coordinate and predicate lifetimes.
3. Run one shared reduction body.

This reused the accumulator rather than creating another fragment, reduced CFG,
and crossed a resident-CTA register boundary. The lesson is source-lifetime
structure, not the historical register numbers.

## Scheduler Rules

- Keep grid work and resident work distinct. Derive the persistent grid from the
  measured resident-CTA ceiling.
- Advance fixed work by `gridDim.x` and cache current query/batch metadata.
- If metadata records are laid out with partition as the innermost stride, advance
  the logical query index while retaining the partition. Recomputing `divmod` in
  every next-work step can expand CFG and live ranges enough to dominate the
  kernel.
- Use padded query slots only when invalid slots have a cheap device-side skip and
  do not violate output initialization.
- Keep metadata creation out of kernel-only timings. For short Q, metadata and
  output fill can exceed the main kernel; report both layers.

## Occupancy and Rejected Defaults

For warp-specialized TileLang kernels, add producer threads to the advertised
consumer thread count before calculating occupancy. Compute register, shared-
memory, and thread ceilings separately.

Do not assume these directions help:

- more stages;
- smaller BM or fewer consumers;
- more partitions or a larger grid;
- replacing TME/warp specialization with scalar or cp-async copies;
- storing full scores in shared memory;
- atomic max across K owners;
- forcing a vector store when a lane's logical rows are physically separated;
- scanning compiler flags without a source-level hypothesis.

Each failed historically because it increased memory traffic, reduced native
SQMMA utilization, crossed an occupancy boundary, or added a wave. Re-evaluate
only with a new contract or measured hardware reason.

## MSA Validation Matrix

At minimum, select cases covering the changed path:

- FP8/BF16/FP16 as supported;
- ratio 8 and 16, plus the pair-union odd tail;
- dense/paged/flat metadata forms used by the public wrapper;
- random page permutation and partial pages;
- causal and noncausal;
- ragged batch and poisoned preallocated output;
- raw kernel, low-level wrapper, and public plan timing.

Inspect the final entry for launch threads, SQMMA shape/dtype, TME count, barrier
protocol, reduction shuffles, store addresses, temp/private/stack/spill, static
instructions, and basic blocks.
