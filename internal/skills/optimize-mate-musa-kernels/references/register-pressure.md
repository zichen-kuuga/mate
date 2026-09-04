# Register Pressure and No-Spill Notes

Use these notes when an MATE kernel reports spill/private memory, when `Temp` or
occupancy regresses, or when a loop marker, tile shape, pipeline stage, or
scheduler option is under consideration. Keep the analysis at the kernel and
generated-artifact level; do not rely on compiler implementation file paths.

## Mental model

Reason through this chain:

```text
source/control-flow shape
  -> value live ranges
  -> pre-RA pressure and scheduling
  -> register-class and tuple-width constraints
  -> register allocation and spill decisions
  -> post-RA physical transforms
  -> occupancy and latency
```

Use the following meanings:

- **Broad pre-RA** includes Machine SSA optimization, invariant motion, copy
  cleanup, register-class fixes, and scheduling while values are virtual
  registers.
- **Narrow pre-RA** means a target hook immediately before allocation. Do not
  treat that hook as the whole pre-RA phase.
- **RA** maps virtual registers to physical registers and may split, evict,
  rematerialize, or spill them.
- **Post-RA** operates on physical registers. It can clean up copies, color spill
  slots, move reloads/remats, expand pseudos, and reschedule; it normally cannot
  redo global allocation.

Optimize the live ranges and allocation inputs, not just the final `Temp` number.

## Persistent loops and the transparent marker

For a persistent CTA that processes several work items, place
`__musa_loop_transparent_outermost()` at the beginning of the outer work loop:

```cpp
for (int work = 0; work < work_count; ++work) {
  __musa_loop_transparent_outermost();
  // load, compute, publish/store one work item
}
```

Use it to keep loop-invariant motion from retaining values across work items.
Place it on the outer work boundary, not on every inner chunk loop. An inner
marker can suppress useful hoisting and add recomputation; keep it only when a
focused A/B proves a benefit.

Treat the marker as a compiler loop-boundary hint, never as a barrier, wait, fence,
or memory-order primitive. Keep async and named-barrier protocols explicit.
Ensure the call reaches the canonical loop header; source placement alone is not
proof after CFG canonicalization.

## Write for short live ranges

- Consume, store, or overwrite a tile before starting the next phase.
- Avoid carrying complete Q/K/V tiles, accumulators, pointer vectors, or
  descriptors across work-item iterations unless reuse pays for the lifetime.
- Recompute cheap scalar invariants inside the loop when that avoids a long live
  range.
- Split producer, consumer, and state phases at real release points.
- Reuse one scratch buffer instead of keeping several local arrays live together.
- Release a pipeline stage immediately after its last consumer.
- Inspect generated MIR/assembly; lexical scope is only a heuristic.

For KDA, inspect K1 and K2 independently. K2 often retains recurrent FP32
accumulators and is more sensitive to values that cross chunk or work boundaries.
Measure the combined public K1+K2 operation before accepting a split-stage win.

## Bound the per-thread footprint

Tune `block_M`, `block_N`, `block_K`, threads, vector width, and `num_stages`
together. Start with two stages and add buffering only when measured overlap pays
for the added registers and shared memory.

- Count every local fragment, unrolled accumulator, double buffer, and temporary
  conversion array in the register budget.
- Prefer shared-memory reuse when register retention is the bottleneck, then
  check bank conflicts, barriers, and shared-memory capacity.
- Preserve vectorized loads/stores; scalarization can erase a bandwidth win even
  when it lowers register usage.
- Keep bounded indices in 32-bit form when proven safe; retain 64-bit arithmetic
  for true large addresses or data values.
- Specialize stable shapes when it removes divide/modulo and address chains.
- Treat a wide vector tuple as many dwords, not one source variable.

Do not shrink tiles or disable reuse solely to minimize `Temp`. A compute-bound
kernel can prefer lower occupancy with stronger ILP; accept the trade only when
latency and throughput improve.

## Keep allocation constraints simple

- Match producer and consumer layouts to eliminate SH/TEMP copies.
- Avoid unnecessary fixed-register operands and inline-assembly constraints.
- Watch two-address and early-clobber requirements; they create interference that
  is easy to miss in source review.
- Give values compatible classes and layouts so coalescing can remove copies
  before allocation.
- Inspect both allocation phases when special-register spills are converted into
  TEMP virtual registers.
- Keep common SQMMA participation uniform; do not duplicate a collective merely
  to separate post-MMA roles if that enlarges the static CFG and live set.

## Schedule for latency without exploding pressure

Interleave independent loads and compute only after the resource shape is stable.
More ILP can lengthen source live ranges; high-latency live-range extension can
help overlap and still cause a spill or lower occupancy.

Treat max-ILP, high-latency scheduling, live-range extension, post-RA scheduling,
and register-limit options as per-kernel experiments. Change one option group at
a time and inspect both generated code and resources.

For persistent warp-specialized KDA loops:

- keep role-specific loops only when roles make independent progress;
- put the outer transparent marker inside each resulting role loop;
- release a stage at its last consumer, not at an unrelated epilogue;
- prove the final publication and barrier phase before reusing the stage for the
  next work item.

## Diagnose by phase

Save intermediate MIR with the local compiler:

```bash
llc ... -debug-pass=Structure input.ll -o /dev/null
llc ... -stop-before=early-machinelicm input.ll -o before_licm.mir
llc ... -stop-after=early-machinelicm input.ll -o after_licm.mir
llc ... -stop-after=machine-scheduler input.ll -o after_sched.mir
llc ... -stop-after=greedy,0 input.ll -o after_ra0.mir
llc ... -stop-after=greedy,1 input.ll -o after_ra1.mir
```

Use pass IDs from `-debug-pass=Structure`; add `,0`, `,1`, and so on for repeated
passes.

Interpret the first divergence:

- LICM boundary differs: inspect invariant motion and marker placement;
- pre-RA scheduler differs: inspect instruction order and pressure;
- first allocator differs: inspect SLOT/SH and other special-class constraints;
- second allocator differs: inspect TEMP/ATTR allocation and spill splits;
- only post-RA differs: inspect physical copies, slots, pseudo expansion, or
  scheduling rather than assuming a new global allocation.

## Read resource reports correctly

Build the exact specialization with resource output and saved assembly:

```bash
mcc ... -save-temps=obj -resource-usage
rg -n "Register usage|Temp |Attr |Spill load|Spill store|Local memory|Stack frame" .
rg -n 'LSU\.(STP|LDP)' path/to/device.s
```

Use these interpretation rules:

- `Spill load/store` is the primary evidence of allocator spill traffic;
- `Local memory` can include non-spill private storage;
- `Temp` is a physical-register span, not peak simultaneous liveness;
- post-RA cleanup can change the final resource report without remapping all
  values;
- trace spill-like store/load groups across long compute, waits, barriers, or
  unrolled loops to find the value whose lifetime crossed the region.

Do not comment out large code blocks as the primary spill experiment. That changes
the scheduler and allocator input. Use a runtime-controlled probe or a focused
configuration switch, then verify that representative loads and consumers remain
in generated assembly.

## Tuning order

When spill is present, try the smallest structural change first:

1. remove values accidentally crossing persistent iterations;
2. add or correctly place the outer work-loop marker;
3. reduce `num_stages` or one local tile/buffer;
4. reduce unrolling or accumulator count;
5. adjust tile shape, threads, or retained local data;
6. repair layouts and remove copies;
7. test scheduler or register-limit options last.

When spill is already zero, change `Temp` only if it changes an occupancy bucket or
measured latency. Preserve arithmetic intensity, vectorization, and useful reuse.

## Validation contract

For every candidate:

1. Run focused correctness, including persistent-work and stage-boundary cases.
2. Fresh-compile the exact dispatch specialization.
3. Compare explicit spill bytes, private/local memory, registers, and occupancy.
4. Inspect the generated source/assembly signature that supports the hypothesis.
5. Benchmark p50/p90 on priority shapes and on both sides of occupancy or wave
   boundaries.
6. Keep shape-specific fallbacks until representative shapes agree.

Hold the same generated input, headers, toolchain, timing policy, and all flags
except the tested factor. Record rejected, correct-but-slower, and incomplete
experiments separately; an interrupted compile is not spill evidence.
