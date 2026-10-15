---
name: mate-asm-workflow
description: Use when updating MATE-owned ASM sources under internal/mate_asm, extending or adding a kernel family or architecture, generating and validating MUBIN artifacts, or uploading kernel maps and objects.
---

# MATE ASM Workflow

## Purpose And Boundaries

`internal/mate_asm/` is MATE's private, repository-owned artifact producer.
Paths and commands in this skill are relative to the MATE repository root.

- `internal/mate_asm/asm_kernel/` contains local ASM sources and helpers.
- `internal/mate_asm/mate_mubin_gen/` defines variants, semantic dispatch IDs,
  render configs, and initial kernel-map rows.
- `3rdparty/asm_render/` supplies only the renderer.
- `internal/mate_asm/gen.py` renders ASM, invokes `musaasm`, discovers actual
  symbols, hashes objects, and writes final maps.
- `internal/mate_asm/upload_artifact.py` stages and uploads maps and objects.

MATE runtime code is a downstream consumer in the same repository. This skill
does not modify `mate/jit/mubin/`, `csrc/templates/mubin/`, public APIs,
`mate/artifacts.py`, or package contents. Provide a downstream handoff when an
artifact contract changes.

Before editing, read `internal/mate_asm/README.md`, the affected family module
and ASM source, `mate_mubin_gen/gen_asm.py`, and `upload_artifact.py`.

## Artifact Contract

- A family module owns its semantic `*MubinId`, hash normalization, variant
  `*Spec`, render config, and `{kernel_name, dispatch_hash}` rows.
- ASM `<KERNEL_NAME>` defines the final symbol; `<PARAMS>` defines the device ABI.
- Specs begin with neutral provisional names. Generation parses actual symbols
  and renames rendered ASM and objects.
- A config builder returns exactly one entry per valid spec, in the same order,
  with `spec.kernel_name` as the fifth entry.
- Final map rows contain exactly `kernel_name`, `dispatch_hash`, and `file_hash`.
  Dispatch hashes identify semantic variants; file hashes identify object bytes.
- The complete `kernel_map.json` SHA-256 is the downstream integrity value.
- Architecture is part of the semantic ID. Do not reuse an ID or object for a
  different architecture without proving compatibility.
- `internal/mate_asm/artifact/` is generated and ignored. Do not edit or commit
  it.

## Update Local ASM Sources

1. Update the `.s` source under `internal/mate_asm/asm_kernel/`; generation must
   use this local copy rather than an external kernel-source path.
2. Copy matching `asm_*.py` helpers only when required by the source. Keep the
   existing helpers when they remain compatible.
3. Compare before overwriting so intentional MATE behavior is not lost. Record
   the immutable source revision and remaining differences in the change
   description.
4. Treat copied sources and helpers as MATE-owned snapshots and regenerate every
   affected family.

## Extend An Existing Family

1. Read `internal/mate_asm/mate_mubin_gen/<family>.py` and locate the semantic
   ID and hash function, spec dataclass and builder, config builder, and map
   builder.
2. Match every render-config key to its use in the ASM source and inspect
   `<KERNEL_NAME>` and `<PARAMS>`.
3. Add a semantic-ID field only when dispatch must distinguish that property.
   Propagate it through specs, normalization, and map generation.
4. Generate intended combinations explicitly. Omit unsupported combinations or
   mark them invalid using the family's existing pattern.
5. Preserve the ordered one-config-per-valid-spec contract. Add only render keys
   consumed by the ASM source.
6. Record downstream-visible changes to dispatch IDs, parameter ABI, output
   layout, workspace, launch requirements, or supported inputs.

An implementation-only ASM change normally preserves dispatch hashes but
changes object hashes and the complete map hash. An ID-schema change changes
dispatch hashes.

## Add A New Family

Use one lowercase `snake_case` name consistently.

1. Add the source and required `asm_*.py` helpers under
   `internal/mate_asm/asm_kernel/`.
2. Add `internal/mate_asm/mate_mubin_gen/<family>.py` using the closest family.
   Define its semantic ID and hash function, spec dataclass and builder, config
   builder, and map builder.
3. Register the family in:
   - `mate_mubin_gen/gen_asm.py`: imports, `MODULE_BUILDERS`, and map dispatch;
   - `mate_mubin_gen/utils.py`: `ALL_MODULES`;
   - `gen.py`: `ALL_MODULES` and CLI help;
   - `upload_artifact.py`: `KERNEL_MODULES` and CLI help.
4. Add lazy exports only when external generator callers need them.
5. Update `internal/mate_asm/README.md`.
6. Generate the family alone and verify its independent artifact tree.

Do not copy another family's generated artifacts.

## Add An Architecture

Coordinate architecture constants, renderer and compiler targets, CLI
selection, family specs, semantic IDs, ASM branches, output layout, and map
aggregation.

Validate instruction support, register use, shared memory, synchronization, and
toolchain flags independently. Define an output strategy that prevents one
architecture's generation from deleting or omitting another's objects.

## Generate And Validate

Generation requires the initialized renderer submodule, dependencies from
`internal/mate_asm/requirements.txt`, `mcc` on `PATH`, and the sibling
`musaasm` binary.

```bash
git submodule update --init --recursive
python3 internal/mate_asm/gen.py --module <family> --verbose
python3 internal/mate_asm/gen.py --module <family> --clean --verbose
python3 internal/mate_asm/gen.py --module all --clean --verbose
```

Expected output:

```text
internal/mate_asm/artifact/<family>/asm/<actual_kernel_name>.asm
internal/mate_asm/artifact/<family>/mubin/<actual_kernel_name>.o
internal/mate_asm/artifact/<family>/kernel_map.json
```

Verify expected variant counts, actual symbols, rendered architecture and
options, `<PARAMS>` ABI, object/map name equality, dispatch hashes, file hashes,
and the complete map hash. Compilation is not runtime correctness.

## Upload

The uploader requires a clean MATE worktree and namespaces artifacts by MATE
`HEAD`. A clean worktree does not prove ignored generated payloads match `HEAD`.

Development and release repositories are distinct. The uploader's default
repository and base URL are the approved internal development target; they are
not MATE's public runtime release defaults. Use those uploader defaults for the
normal development artifact workflow. Override both variables only when an
approved target differs:

```bash
export MATE_MUBIN_REPOSITORY=sw-compute-mate-mubin-generic-local
export MATE_MUBIN_REPOSITORY_BASE_URL=https://sh-repo.mthreads.com/repo/repository
```

1. Review and commit source changes when explicitly requested.
2. Regenerate from that clean source commit.
3. Validate outputs and capture map SHA-256 and kernel count.
4. Run a dry run before requesting approval for a real upload.
5. Obtain explicit confirmation before a real upload.

```bash
python3 internal/mate_asm/upload_artifact.py --module <family> --dry-run
```

Never expose credentials. Generation, upload, pinning, and runtime availability
are distinct states.

## Downstream Handoff

When dispatch, ABI, architecture, layout, or runtime constraints change, report:

- family and architecture;
- MATE source commit, map SHA-256, and kernel count;
- dispatch-ID schema or normalization changes;
- exact `<PARAMS>` ABI and behavioral constraints;
- object names and hashes;
- generation, correctness, and benchmark results;
- upload target class, result, and known availability.

Do not update downstream runtime code as part of this workflow.

## Confidentiality

`internal/mate_asm/`, this skill, and `3rdparty/asm_render/` are private. Do not
add them to package data, public documentation, release manifests, or generated
public repositories.
