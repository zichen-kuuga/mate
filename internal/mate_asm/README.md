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
python3 internal/mate_asm/gen.py --module flash_attention_bwd --verbose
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

Supported families are `gemm`, `flash_attention`, `flash_attention_bwd`,
`flash_mla`, and `sage_attention`. The release 0.2.8 generator accepts MP31 only.
The shared GEMM source also rejects other targets before rendering, so its
MP32/PH1S branches remain disabled when the renderer is invoked directly.

`flash_attention` has 16 ordinary variants and 16 max-logits variants. Both
use the same parameter ABI, with `outmax_ptr` before the tile dimension
constants. Ordinary variants receive a null pointer and do not compute or store
max logits; max-logits variants write natural-domain row maxima. Dispatch IDs
are unchanged. The unified ABI requires regenerated ordinary objects and a
matching runtime launcher; old ordinary objects are not compatible.

`flash_attention_bwd` has 16 active packed variants: QK/V dimensions 128/128 or 192/128,
FP16/BF16, causal/noncausal, and MHA/GQA. All use packed THD inputs with compact
head-major LSE/delta. Dense BSHD batches are flattened by the runtime. The kernel
writes padded FP32 dQ and token-major expanded FP32 dK/dV for GQA; MHA dK/dV use
the input dtype. Delta, dQ packing, and GQA reduction reuse MATE TileLang helpers.
Deterministic, local-window, softcap, seqused, noncontiguous, and non-MP31 inputs
remain on TileLang. MUBIN execution does not call the muDNN attention interface.

The producer also emits 16 non-varlen persistent variants: D128 and D192,
causal/noncausal, each FP16/BF16 and MHA/GQA. Their dispatch IDs include
`is_persistence=true`; the original 16 packed hashes are preserved by omitting
that field when false. Persistent objects have a different device ABI and use a
separate dense launcher branch in the unified backward template, with padded
BHS LSE/delta and BHSD FP32 dQ accumulation.
Dense and complete-segment single-batch packed inputs select persistent for
strict QK128/V128 and QK192/V128, both causal and noncausal; multi-batch packed
and other head sizes stay on the original launcher branch. Do not launch
persistent objects through the packed ABI. Dense causal uses lower-right
alignment, including unequal Q/K lengths. This route requires matching artifacts;
a pin without the D128 noncausal persistent variants cannot serve that route.
Local validation does not replace artifact publication and pin qualification.

Backward sources were snapshotted from muDNN commit
`e3695020f817f5a0e556a589a850bf2d2ab915bd`, ComputeAsmKern revision
`73aa26feecb9949de0161e7d6f5fc92b133b65ee`. MATE changes compact LSE/delta indexing
and causal alignment to the lower-right corners (including the third mask
block for unaligned diagonals), skips empty-query batches, and uses token-major GQA
workspace strides. Existing MATE ASM helpers are retained.
The final dV store is inlined in the 128/128 kernel; both templates retain the
unused device subroutine definitions as comments. All backward variants have
no device calls or relocations and use assembler objects directly, without an
`lld` step.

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

The uploader defaults its namespace to the clean MATE `HEAD`, while generated
payloads remain under `internal/mate_asm/artifact`. Use `--upload-id <id>` to
override the namespace. IDs must start with an ASCII letter or digit and contain
only ASCII letters, digits, `.`, `_`, or `-`. The uploader prints both the source
commit and upload ID. An explicit `--upload-id` skips the clean-worktree check;
omitting it requires a clean worktree before using `HEAD` as the namespace.

Always inspect a dry run first:

```bash
python3 internal/mate_asm/upload_artifact.py --module <family> --dry-run
python3 internal/mate_asm/upload_artifact.py --module <family> --dev --dry-run
```

Release 0.2.8 publications use `<family>/<upload-id>` paths, without an
architecture subdirectory. The upload ID defaults to the MATE source commit:

```bash
python3 internal/mate_asm/upload_artifact.py --module flash_attention,flash_attention_bwd --dry-run
python3 internal/mate_asm/upload_artifact.py --module flash_attention,flash_attention_bwd --upload-id <id> --dry-run
```

Do not pass `--arch mp31` for release publications. That optional flag creates
`<family>/mp31/<upload-id>` paths and is not the release layout. The MP31 generator
layout remains unchanged; the current uploader does not stage MP32 outputs.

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
