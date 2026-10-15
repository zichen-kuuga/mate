---
name: mate-mubin-kernel-integration
description: Use when integrating a generated MUBIN kernel contract into MATE runtime dispatch, launcher templates, public APIs, artifact pins, packaging, tests, and release validation.
---

# MATE MUBIN Kernel Integration

## Purpose And Boundaries

This workflow consumes a validated kernel artifact handoff and integrates it
into MATE. It owns downstream runtime behavior, not ASM source development,
variant generation, object compilation, or artifact upload.

Paths and commands are relative to the MATE repository root. Before editing,
read:

- the affected generator family under `internal/mate_asm/mate_mubin_gen/`;
- the generated `kernel_map.json` and handoff record;
- `mate/jit/mubin/<family>/`;
- `csrc/templates/mubin/<family>/launch_kernel_template.jinja`;
- the public or compatibility API that selects the family;
- `mate/artifacts.py` and `mate-mubin/` packaging code;
- focused tests for the affected API and launcher.

Do not edit `internal/mate_asm/asm_kernel/` or generator specs in this workflow.
If the artifact contract is incomplete or wrong, return it to the producer
workflow rather than compensating in runtime code.

## Required Handoff

Require these inputs before integration:

- family and architecture;
- clean MATE source commit used for generation;
- complete map SHA-256 and kernel count;
- every kernel name, dispatch hash, and object file hash;
- semantic dispatch-ID schema and normalization rules;
- exact assembly parameter ABI and argument order;
- launch geometry, descriptors, workspace, layouts, and supported inputs;
- generation, correctness, benchmark, upload, and availability results.

Treat missing contract data as a blocker for runtime pinning.

## Integration Contract

Keep these layers synchronized:

- generator semantic IDs and hashes in
  `internal/mate_asm/mate_mubin_gen/<family>.py`;
- runtime IDs and hashes in `mate/jit/mubin/<family>/types.py` and
  `dispatch.py`;
- artifact lookup and integrity checks in the family runtime and
  `mate/artifacts.py`;
- ABI, descriptors, workspace, grid, block, stream, and launch behavior in
  `csrc/templates/mubin/<family>/launch_kernel_template.jinja`;
- public API validation, allocation, fallback, and compatibility behavior;
- package metadata and raw-object layout under `mate-mubin/`.

Do not infer dispatch fields from kernel names when the generator exposes a
semantic ID. Do not reorder, add, or remove assembly arguments without matching
the object ABI.

## Integrate An Existing Family Change

1. Compare every generated map row with the runtime specialization table.
2. Update runtime semantic IDs and normalization only when the producer schema
   changed. Preserve existing dispatch hashes for implementation-only changes.
3. Update launcher rendering for exact ABI, descriptor, workspace, grid, block,
   and stream behavior.
4. Preserve public API behavior unless the handoff intentionally changes it.
5. Update object paths and map SHA-256 only after the artifacts are available at
   the pinned source commit.
6. Add focused regression coverage for changed dispatch, validation, ABI, and
   compatibility behavior.

An object-only change normally updates object and map hashes without changing
runtime dispatch IDs. An ABI or semantic-schema change requires coordinated
runtime and launcher updates.

## Integrate A New Family

1. Add a family package under `mate/jit/mubin/<family>/` using the nearest
   existing family for structure, lazy loading, artifact lookup, and errors.
2. Add runtime ID types and dispatch normalization that exactly mirror the
   producer contract.
3. Add the launcher template and preserve the exact assembly parameter order.
4. Connect the public or compatibility API, including allocation, validation,
   fallback, and unsupported-feature behavior.
5. Add artifact metadata, package handling, focused tests, and documentation.
6. Verify that all generated variants are either reachable by supported APIs or
   explicitly reserved and documented.

Do not activate generated variants merely because objects exist. Runtime support
requires a defined API contract and validation path.

## Launcher And ABI Review

For each specialization, verify:

- argument count, order, width, signedness, and optional-value resolution;
- tensor shapes, strides, layouts, aliases, dtypes, and device ownership;
- descriptor construction and lifetime;
- workspace shape, initialization, ownership, and stream ordering;
- grid, block, shared memory, physical-MP behavior, and architecture guards;
- module and function loading policy;
- output allocation, conversion, and postprocessing.

Use the generated `<PARAMS>` sequence and known working launcher as authorities.
Do not add validation unrelated to the supported object contract.

## Artifact Pins And Packaging

Use two distinct commits for changed artifacts:

1. Source commit A owns generator and ASM changes and is used for generation and
   upload.
2. Integration commit B updates runtime paths and map SHA-256 after A's artifacts
   are available.

MATE's default runtime repository and base URL are for public release artifacts,
not development or debugging. The `mate_asm` uploader defaults instead point to
the internal development repository. For development validation, explicitly
set both runtime variables to that uploader repository and base URL:

```bash
export MATE_MUBIN_REPOSITORY=sw-compute-mate-mubin-generic-local
export MATE_MUBIN_REPOSITORY_BASE_URL=https://sh-repo.mthreads.com/repo/repository
```

Use artifact paths and map hashes for the development source commit while
testing. Do not treat development availability as release availability or carry
development repository settings into release pins.

Verify that MATE downloads only selected maps and raw objects, validates pinned
hashes, and never imports or executes legacy runtime payloads from artifacts.
Keep `internal/mate_asm/` and `3rdparty/asm_render/` out of wheel, sdist,
`mate-mubin`, Docker, and public-export contents.

## Validate

Use static comparison before runtime tests:

1. Compare runtime specialization coverage with every generated map row.
2. Recompute and compare dispatch hashes, object hashes, and complete map hash.
3. Render and compile every changed launcher specialization.
4. Compare argument arrays, descriptors, launch geometry, and stream behavior
   with the handoff and established family behavior.
5. Run the smallest focused correctness tests, then broader compatibility tests
   proportional to the change.
6. Benchmark host overhead and kernel performance when launch or runtime paths
   change.

For MUSA hardware work, record device, toolkit, architecture, exact commands,
results, and any skipped coverage. Compilation alone is not runtime correctness.

## Release Handoff

Report:

- source commit A and integration commit B;
- family, architecture, kernel count, and complete map hash;
- dispatch-schema and ABI changes;
- pinned artifact paths and verified availability;
- static, compilation, correctness, compatibility, and benchmark results;
- reserved or unreachable generated variants;
- remaining risks and unsupported cases.

Distinguish source changes, generation, upload, pinning, packaging, and runtime
availability.

## Confidentiality And Public Export

Internal generator source, renderer source, private endpoints, credentials, and
internal workflow details must not enter public source or package payloads.
Public exports must use the repository release exporter and contain only
approved public submodules.
