---
name: optimize-mate-musa-kernels
description: Optimize and review MATE MP31 MSA and KDA kernels using measured layout, TME/SQMMA pipeline, occupancy, persistent scheduling, warp-specialization, register-pressure, and spill evidence. Use for performance work in MATE's MSA or KDA paths, not for generic MUSA bring-up.
---

# Optimize MATE MUSA Kernels

Use this skill after the kernel is correct enough to benchmark. Treat performance
work as a source-to-assembly experiment: preserve the active contract, change one
structural factor, and explain the result from generated resources and runtime
measurements.

## Route the Work

- For sparse attention, max-score, query pairing, or MSA scheduling, read
  [MSA optimization notes](references/msa.md).
- For chunk KDA prepare/recurrence work, recurrent state, split kernels, or KDA
  workspace layouts, read [KDA optimization notes](references/kda.md).
- For pre-RA/post-RA behavior, register-pressure regressions, or no-spill
  tuning, read [register-pressure notes](references/register-pressure.md).
- When a change crosses both paths, read both references but keep their kernel
  contracts separate. A stage count, warp map, or scheduler that is good for one
  kernel is not automatically transferable to the other.

Re-read the active source and current diff before using a performance note. The
notes contain reusable decisions and historical counterexamples, not immutable
launch parameters or latency guarantees.

## Keep Generated Data Outside the Checkout

Put JIT caches, generated `.mu`/`.s`, resource logs, benchmark JSON, dumps, and
temporary probes under `/tmp` or another explicitly selected external directory.

For header-only changes, select a fresh `MATE_WORKSPACE_BASE`; a cached generated
translation unit can otherwise hide the edit. Preserve unrelated dirty-tree
changes and do not replace a user's current branch with an old benchmark snapshot.

## Establish the Evidence Contract

Before editing, record:

1. The exact public operation and tensor contract, including fixed/varlen,
   initial/final state, dtype, strides, masking, and output initialization.
2. The generated kernel entry actually launched for the target case. Do not infer
   spill or resource use from a neighboring specialization.
3. Shape, head count, token/page distribution, GPU/MP count, toolchain, warmup,
   repeat count, and timing layer: raw kernel, low-level wrapper, or end to end.
4. The FLOP convention. Mark dense-equivalent or logical FLOPs when masking,
   sparsity, or split work means they differ from instructions executed.
5. Entry resources from a fresh resource build: block threads, temp registers,
   shared registers, dynamic shared memory, barriers, private/local memory, stack,
   spill load/store, static instructions, and basic blocks.

Use MUSA events and distribution statistics. Prefer p50 plus p90 for stable long
kernels; use more repetitions for launch-scale kernels. Alternate A/B in one
process when clock or resource-reconfiguration state may matter. Never claim a
win from `min` alone.

## Let MMA Define the Layout

- Select the mathematical tile, SQMMA atom, operand major modes, and participating
  warp squads first. Derive shared-memory operand layouts from the consumer MMA or
  `CollectiveBuilder`; derive TME descriptors and register-to-shared copies from
  those layouts.
- Separate logical tensor orientation, external storage, shared-memory storage,
  and the compute view. A single allocation may have multiple valid views, but
  each view must be derived and named explicitly.
- Treat accumulator ownership as a design input. Inspect `partition_C`, identity
  coordinates, and the actual C layout before assigning epilogue roles. Packing
  related matrices into one SQMMA is useful only when the returned rows already
  land in the desired warps.
- Swizzle is part of the address. Access a swizzled tensor through its tensor
  reference or a deliberate position-independent view; raw pointer arithmetic can
  bypass pointer swizzle bits.
- Vectorize only after proving physical contiguity and alignment at every vector
  start. Logical adjacent columns are insufficient evidence. Probe representative
  rows, stage values, and boundary coordinates when the layout is composed.
- Permute at the cheapest boundary. Keep canonical SQMMA fragments for compute,
  then permute/transpose during a vectorized register-to-shared or register-to-
  global commit when the next consumer needs another physical order.

Use `array_aligned<Element, cosize_v<Layout>, alignment_for_swizzle(Layout{})>` or
the kernel's established aligned wrapper for swizzled operands. Do not replace a
builder-derived layout with a hand-written row-major layout merely to simplify a
scalar loop.

## Compute Occupancy Before Changing the Grid

For each candidate, compute the resident-CTA ceiling as the minimum of:

```text
thread_limit = floor(threads_per_mp / threads_per_cta)
reg_limit    = floor(registers_per_mp / (entry_temp_regs * threads_per_cta))
smem_limit   = floor(shared_memory_per_mp / shared_memory_per_cta)
resident_cta = min(thread_limit, reg_limit, smem_limit, architectural_limits)
```

Then compare `total_work` with `MP * resident_cta` and identify wave boundaries.
Distinguish grid CTA count from resident CTA count: launching twice as many CTAs
does not create twice the occupancy.

- Count producer threads added by warp specialization; a framework's `threads`
  setting may describe only consumers.
- Respect MP31's complete 128-thread SQMMA squad requirements even when some
  producer warps have little work.
- Treat launch bounds as a compiler constraint, not a resource allocator. Verify
  whether they actually changed entry registers, spills, code, or occupancy.
- Do not trade zero spill for a nominal extra CTA without an end-to-end A/B.
  Dynamic register quotas are not an available scheduling mechanism.
- A stage is profitable only if added overlap exceeds its shared-memory and
  register cost. Test the resulting occupancy bucket, not stage count in isolation.

## Design Warp Specialization from the Dependency Graph

Write down each role's inputs, outputs, wait point, release point, and next useful
work. Use a role-specific loop only when that role can advance independently.

- A TME producer usually needs only an elected lane to issue the descriptor; the
  asynchronous engine performs the transfer. Idle-looking producer lanes do not
  imply the path should become scalar global loads.
- Release a stage immediately after its last consumer instruction, not after an
  unrelated epilogue. Early release is often the real prefetch opportunity.
- Pipeline stages are temporal buffer versions, not ownership assignments. All
  squads consuming a tile should read the same ready stage unless the math itself
  partitions them.
- Use pipeline-state `index()` for the physical stage and `phase()` for barrier
  parity. Do not recreate phase arithmetic by hand.
- Preserve commit/wait pairing. Move one wait or fence at a time, compile first,
  and inspect backend diagnostics before running a broad test.
- For persistent warp-specialized kernels, put the role branch outside the work
  loop only when separate transparent loops improve real independent progress.
  Keep `__musa_loop_transparent_outermost()` inside every resulting role loop.
  A duplicated scheduler CFG can regress a role that is forced back together by
  per-chunk barriers.
- Do not split a common SQMMA across different static branch copies. Every warp in
  the squad must participate in the same collective instruction before later
  subroles diverge.

Count barrier slots and arrivals as part of the resource model. Prove the lifecycle
across the final chunk and across persistent work boundaries; an unconsumed final
pipeline publication can alias the next work's initial phase and hang.

## Keep the Persistent Scheduler Cheap

- Choose a persistent grid from measured resident CTAs and total work, commonly
  `min(total_work, MP * target_ctas_per_mp)`.
- Advance simple fixed work with `work_idx += gridDim.x`. Cache decoded metadata
  and update only the fields that change at head, chunk, or sequence boundaries.
- Avoid repeated division, modulo, binary search, or 64-bit address reconstruction
  in `get_next_work` when a stride-preserving increment exists.
- Build large metadata on the GPU. Do not validate ordinary device metadata on the
  host or introduce a stream synchronize just to select a path.
- Treat varlen separately when work cost depends on `n_chunks`. A fixed scheduler
  proven for uniform work is not automatically load-balanced or barrier-safe for
  ragged sequences.
- Diagnose bimodal latency with raw samples and wave accounting before blaming
  thermal state. Persistent scheduling may improve tail stability even when small
  grids lose a few percent.

## Reduce Register Pressure Structurally

- Trust entry `Spill load/store` first; corroborate with private memory, runtime
  stack, and local-memory instructions. Hold the same generated source, headers,
  compiler, and all flags except the tested factor when attributing a spill.
- Entry register allocation follows the worst static path. A CTA-uniform branch
  avoids runtime divergence but duplicated fully-unrolled bodies can still double
  CFG and extend live ranges.
- Prefer sequential source phases that kill coordinate, mask, conversion, and
  reduction temporaries before the next phase. Reuse an accumulator view instead
  of allocating a second fragment.
- Split independent algorithm phases into kernels when the workspace traffic is
  cheaper than the fused live set and the split exposes chunk/head parallelism.
  Measure both kernels together as well as separately.
- Cache scheduler metadata and use rolling pointers or compile-time offsets to
  remove repeated 64-bit multiply/add chains from hot loops.
- Interleave independent dependency chains for latency hiding only after resource
  shape is stable. Inspect the assembly; source order and transparent-loop shape
  can change scheduling even when instruction counts look similar.
- Do not disable unrolling blindly. A smaller-looking source can create a stack
  frame or loop-carried live state that costs more than the original expansion.

## Shared Memory and Store Paths

- Alias shared buffers only when lifetimes are proven non-overlapping across every
  warp and async store. Preserve values that survive the overwrite in another
  location first.
- Directly store register-owned final outputs when doing so removes a real shared
  round trip and synchronization. Keep shared memory when it performs a necessary
  cross-warp transpose, broadcasts a state snapshot, or serves as an MMA operand.
- For scatter fragments, vectorize conversion into a local packed register array,
  then scatter if destination addresses are not contiguous. A vector cast does not
  make a scatter store contiguous.
- Keep TME load and store descriptor types distinct even when logical tensor shapes
  match.

## Validate and Report

After each meaningful candidate:

1. Fresh-compile the exact specialization and inspect compiler warnings.
2. Run a focused correctness case that crosses stage and persistent-work
   boundaries; include initial/no-initial state or poisoned output where relevant.
3. Run the broader fixed/varlen, dtype, stride, causal, and shape matrix required by
   the changed contract.
4. Rebuild with resource reporting and confirm stack, private memory, and spill.
5. Benchmark the user's priority shapes and at least one boundary case on each side
   of an occupancy or wave transition.

Report baseline and candidate p50/p90, resource deltas, correctness scope, and the
mechanism supported by code or assembly. Label noisy results and rejected ideas.
Keep historical timings in performance notes rather than turning them into fixed
skill rules.
