# MATE internal ASM artifact generator

`internal/mate_asm` is the MATE-owned producer for packaged MUSA ASM kernel
objects. It owns the local kernel sources, specialization definitions, dispatch
hashes, object generation, map generation, and upload staging.

The only external source dependency is the renderer in
`3rdparty/asm_render`. Kernel sources and helpers are maintained locally under
`internal/mate_asm/asm_kernel`.

## Layout

| Path | Purpose |
| --- | --- |
| `internal/mate_asm/gen.py` | Select and generate one or more MUBIN families. |
| `internal/mate_asm/mate_mubin_gen/` | Family specs, semantic IDs, rendering configuration, and map generation. |
| `internal/mate_asm/asm_kernel/` | MATE-owned pseudo-assembly sources and helpers. |
| `internal/mate_asm/upload_artifact.py` | Stage and upload maps and raw object payloads. |
| `internal/mate_asm/artifact/` | Ignored generated ASM, objects, maps, and upload staging. |
| `3rdparty/asm_render/` | Private renderer submodule. It does not provide kernel sources. |

MATE runtime dispatch lives under `mate/jit/mubin`, launch templates under
`csrc/templates/mubin`, and active artifact pins in `mate/artifacts.py`.

## Requirements

Run from the MATE repository root in an environment with `mcc` on `PATH` and
the sibling `musaasm` binary installed:

```bash
git submodule update --init --recursive
python3 -m pip install -r internal/mate_asm/requirements.txt
```

The standard internal MATE development image already supplies the compiler and
assembler.

## Generate

Generate all registered families:

```bash
python3 internal/mate_asm/gen.py --module all --clean --verbose
```

Generate one family while preserving other family outputs:

```bash
python3 internal/mate_asm/gen.py --module gemm --verbose
python3 internal/mate_asm/gen.py --module flash_attention --verbose
python3 internal/mate_asm/gen.py --module flash_mla --verbose
python3 internal/mate_asm/gen.py --module sage_attention --verbose
```

`--clean` removes the complete generated artifact tree before generation. Each
selected family is refreshed independently at generation start.

## Output contract

```text
internal/mate_asm/artifact/
  <family>/
    asm/<actual_kernel_name>.asm
    mubin/<actual_kernel_name>.o
    kernel_map.json
```

Each map row contains exactly `kernel_name`, `dispatch_hash`, and `file_hash`.
The generator parses the actual symbol from rendered ASM, requires a one-to-one
object/map name set, rejects duplicate dispatch hashes, and hashes every object.

Supported families are `gemm`, `flash_attention`, `flash_mla`, and
`sage_attention`. The release 0.2.8 generator accepts MP31 only. The shared GEMM
source also rejects other targets before rendering, so its MP32/PH1S branches
remain disabled when the renderer is invoked directly.

## Coordinate runtime changes

An artifact-contract change must be coordinated in the same MATE checkout:

1. Update the family generator and local ASM source.
2. Mirror semantic ID and hash changes in `mate/jit/mubin/<family>`.
3. Update `csrc/templates/mubin/<family>/launch_kernel_template.jinja` for ABI
   or launch changes.
4. Regenerate and verify names, object hashes, map hashes, correctness, and
   performance as appropriate.
5. Publish from a clean MATE source commit.
6. Update `mate/artifacts.py` to the published commit path and map hash in a
   follow-up commit.

Relocating this generator does not require republishing byte-identical objects
or changing current runtime pins.

## Publish

The uploader derives its namespace from the clean MATE `HEAD`, while generated
payloads remain under `internal/mate_asm/artifact`.

Always inspect a dry run first:

```bash
python3 internal/mate_asm/upload_artifact.py --module <family> --dry-run
python3 internal/mate_asm/upload_artifact.py --module <family> --dev --dry-run
```

Real upload commands require explicit approval and runtime credentials:

```bash
python3 internal/mate_asm/upload_artifact.py --module <family> --dev
python3 internal/mate_asm/upload_artifact.py --module <family>
```

Generation, upload, runtime pinning, and public availability are distinct
states. Do not describe successful compilation as runtime correctness.

## Source provenance

Files under `internal/mate_asm/asm_kernel` are MATE-owned. When synchronizing
from another source, record the immutable source revision and remaining
behavioral differences in the change description. The renderer revision is
renderer provenance, not kernel-source provenance.

Neither `internal/mate_asm` nor `3rdparty/asm_render` is included in public MATE
exports or release packages.
