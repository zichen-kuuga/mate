# FlashInfer Compatibility Wrapper (flashinfer)

The `flashinfer` wrapper preserves supported FlashInfer Python APIs while
running on MUSA through MATE operators.

## Current scope

The wrapper aligns its supported GEMM APIs to official FlashInfer v0.6.17 and
currently exposes:

```python
from flashinfer.gemm import (
    batch_deepgemm_fp8_nt_groupwise,
    bmm_bf16,
    bmm_fp8,
    gemm_fp8_nt_groupwise,
    group_deepgemm_fp8_nt_groupwise,
)
```

`flashinfer.bmm_bf16` and `flashinfer.bmm_fp8` are also available, matching the
official root exports.
The argument order and tensor contract follow FlashInfer v0.6.17, while APIs
that expose a backend selector use MATE backend names:

```python
bmm_bf16(A, B, out=None, out_dtype=torch.bfloat16, backend="auto")
bmm_fp8(A, B, A_scale, B_scale, dtype, out=None, backend="auto")
```

`A` has shape `(batch, m, k)` in row-major layout. `B` has shape
`(batch, k, n)` in column-major layout. The wrapper forwards a transpose view
of `B` to `mate.gemm.bmm`, so no layout copy is required.

`bmm_fp8` uses FlashInfer's scalar FP8 scale contract and maps it to MATE's
per-tensor quantization recipe. As a MATE compatibility extension, a
three-dimensional A scale also selects per-row scaling.

Supported backends:

- `auto`
- `mudnn`

Backend-specific MATE constraints still apply. In particular, FlashInfer's
scalar-scale `bmm_fp8` contract routes through `auto` or `mudnn`. The wrapper
also accepts FP16 inputs as a MATE compatibility extension.

## Build and install

Install MATE first, then build or install this wrapper:

```bash
python -m pip install --no-build-isolation --no-deps -e ../.. -v
python -m pip install --no-build-isolation --no-deps -e .
```

Build a wheel from `wrappers/FlashInfer` with:

```bash
python -m build --wheel
```

MUSA wrapper releases use the PEP 440 local version suffix `+musa`. The wheel
uses the official distribution name `flashinfer-python` and depends on the
matching `mate` version.

## Supported FP8 MLA APIs

```python
import flashinfer.decode
import flashinfer.rope

flashinfer.rope.mla_rope_quantize_fp8(...)
flashinfer.decode.get_batch_decode_metadata_mla(...)
flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(...)
```

The current quant path supports BF16 inputs, FP32 or BF16 cosine/sine caches,
FP8 E4M3 outputs, 512 NoPE dimensions, and 64 RoPE dimensions. Preallocated
row-strided output views are supported.

The current decode path supports the 576-byte FP8 cache format and physical-token
sparse indices. `backend`, `cute_dsl_impl`, and the other implementation-selection
arguments are ignored compatibility placeholders; MATE always uses its own FP8
sparse-MLA kernel. The path requires `kv_lora_rank=512`,
`qk_rope_head_dim=64`, and a positive sparse top-k that is a multiple of 64.
The legacy `qk_nope_head_dim` argument is accepted but ignored, matching the
pinned FlashInfer TRTLLM-GEN implementation.

Compatibility-only parameters are accepted and ignored. Unsupported tensor
layouts, shapes, dtypes, devices, and scale tensors still fail explicitly.

The decode API retains `workspace_buffer` as an unused FlashInfer compatibility
placeholder. The MATE-specific metadata helper does not accept it. Scheduler
tensors and runtime scratch are owned by an explicit metadata object. Normal
decode calls without metadata prepare it internally so dynamic `seq_lens` and
graph replay remain correct. When `seq_lens` stays unchanged, prepare metadata
once to skip that scheduler launch on later calls:

```python
metadata = flashinfer.decode.get_batch_decode_metadata_mla(
    query=query,
    seq_lens=seq_lens,
    sparse_mla_top_k=topk,
)
out, lse = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
    ...,
    workspace_buffer=workspace,
    metadata=metadata,
)
```

Prepare a new metadata object after changing `seq_lens`, query shape, or top-k.
A metadata object must not be shared by overlapping decode calls.

## FP8 Sparse Decode Persistent-Row Barrier Fix

The `yuxin/fp8-rope-dsa` origin commit `a1049874` can deadlock in the MP31
TileLang FP8 sparse-decode kernel when a persistent scheduler CTA processes at
least three query rows and their runtime sparse lengths let the producer reach
the next row before the consumer roles finish the current row. Full-top-k rows
can hide the race; it is exposed reliably by causal rows with one valid token
and a `-1` tail, or by mixed non-aligned runtime lengths.

For `topk <= 2048`, the kernel preloads each row's indices and validity mask
into single-buffered shared storage. The producer published readiness through
`bar_indices_preloaded`, but the original row transition did not establish
ownership of that storage before the barrier phase and buffer were reused for
the next persistent row. A captured hang had Consumer0 waiting for the
preloaded-index event while the producer and Consumer1 were blocked on
downstream KV/PV events.

The fix adds a full-CTA synchronization at the persistent-row boundary, after
Q staging and before the thread-role split, whenever the single-buffered index
preload is enabled. This guarantees that every role has left the previous row
before the producer overwrites and publishes the next index/mask generation.
It does not change the attention algorithm, data types, quantization,
accumulation, tensor layout, tile shape, or thread-role responsibilities.

The opt-in regression test uses `batch=128`, `topk=2048`, runtime sequence
length 1, and a causal `-1` tail. Batch 128 is greater than twice the 56
scheduler CTAs, so some persistent CTAs receive a third row and cross the
affected ownership boundary. Run it with:

```bash
python -m pytest -q \
  tests/test_sparse_mla.py::test_sparse_mla_fp8_decode_stress \
  --sparse-mla-stress-iters=10000
```

On the affected origin commit, a same-shape full-top-k warmup completes but
the one-token causal case times out on its first launch. The fixed kernel must
complete the stress loop with finite, bitwise-stable output and LSE, and must
also pass the existing multibatch partial/invalid-index reference test.

### Validation Record (2026-08-05)

| Source tree | Provenance | Evidence level | Result |
|---|---|---|---|
| `origin/yuxin/fp8-rope-dsa@a1049874` | Reproduced | Diagnostic | Batch 128/full-top-k warmup passed; the same compiled shape with runtime length 1 and a causal `-1` tail timed out after 30 seconds (`rc=124`). |
| Clean fix candidate based on `a1049874` | New | Product-valid | The regression test completed 1,000 iterations with finite, bitwise-stable output/LSE: `1 passed in 27.03s`. |
| Same clean fix candidate | New | Product-valid | The complete `tests/test_sparse_mla_fp8.py` file passed: `22 passed, 1 skipped in 59.27s`. |

The candidate was built from the origin commit in a clean worktree. Existing
uncommitted scheduling experiments in the development worktree were excluded
from these results and from the fix commit.

### Product Delivery Test Gate (TODO, Mandatory)

The current 1,000-iteration persistent-row regression and the existing
`tests/test_sparse_mla_fp8.py` suite are necessary regression coverage, but they
are not the final product-delivery gate. Before a product wheel is delivered,
all items below must pass on the delivery commit and target device:

- [ ] Add an independent FP32/BF16 attention reference for both output and LSE;
  do not use one kernel invocation as the expected result for another.
- [ ] Add an official FlashMLA-style parameter matrix covering Q lengths 1, 2,
  and 3; small and scheduler-boundary batches; top-k 64, 256, 2048, and a
  value greater than 2048; split and unsplit scheduling; and both 3-D and 4-D
  KV-cache layouts.
- [ ] Add the historical large-batch case with `batch=896`, `topk=2048`, and
  mixed runtime lengths
  `[1, 17, 63, 65, 127, 137, 255, 257, 511, 513, 777, 1023, 1025, 1537,
  2047, 2048]`, repeated across the batch without a `-1` tail.
- [ ] Cover sparse-index validity semantics explicitly: partial `-1` tails,
  all-invalid rows, zero runtime length, duplicate indices, and the required
  error behavior for positive out-of-range indices.
- [ ] Exercise scheduler-metadata reuse after sequence-length and shape changes,
  graph replay on a multi-row persistent workload, preallocated output/LSE
  views, nested LSE return forms, and repeated calls sharing no workspace.
- [ ] Add a real RoPE-to-FP8-to-decode end-to-end reference using non-identity
  sine/cosine values and non-unit Q/KV quantization scales.
- [ ] Complete the unsupported-API negative matrix so every documented rejected
  option fails deterministically with the intended exception.
- [ ] Run the full wrapper test suite, the 1,000-iteration stress command above,
  and the new delivery matrix under hard timeouts. Record the repository,
  exact commit, wheel SHA256 values, device/toolchain, and results. Any hang,
  numerical mismatch, unexpected skip, or timeout blocks product delivery.

These checkboxes are intentionally not marked complete by the validation
record above. The current wheels are interim engineering artifacts until this
gate is implemented and passed.

#### UT Expansion Record (2026-08-05)

The delivery suite now includes an independent indexed-attention reference,
Q lengths 1/2/3, 3-D and 4-D caches with odd page sizes, top-k 64/256/2048/2112,
the historical batch-896 mixed-length fixture, duplicate/negative/positive-OOB
indices, zero/all-invalid rows, explicit metadata reuse, multi-row
graph replay, non-identity RoPE with non-unit FP8 scales, nested LSE buffers,
and the unsupported-argument matrix.

This expansion found a pre-existing product-contract mismatch. Mature
FlashMLA semantics treat negative or positive out-of-range indices as invalid;
an all-invalid row returns zero output and `+inf` LSE. For `topk <= 2048`, the
FP8 preload path had masked only the `-1` sentinel. On the discovery fixture:

- a zero-length or all-`-1` row returns an approximately `-6.71e7` LSE sentinel
  instead of `+inf`;
- an active row containing only positive out-of-range indices returns
  `log(active_topk)` LSE, as though robust zero KV loads were valid tokens.

The same contract failure reproduced on both `a1049874` and the persistent-row
barrier fix, so it was not introduced by that fix. The kernel correction is
recorded below; the discovery result remains here as the historical provenance
of the regression test.

#### FP8 Invalid-Index/LSE Fix Validation Record (2026-08-05)

The FP8 decode implementation now treats every physical index as valid only
when `0 <= index < seq_len_kv` in both preload and non-preload paths. Invalid
score lanes are re-masked after QK GEMM, and the invalid softmax sentinel is
preserved through the runtime QK scale so all-invalid rows produce zero output
and `+inf` LSE. A per-row `has_invalid` fast path skips the re-mask loop for
normal all-valid rows.

| Source tree | Provenance | Evidence level | Result |
|---|---|---|---|
| `origin/yuxin/fp8-rope-dsa@a1049874` | Reproduced | Diagnostic | Baseline performance reference; the invalid-index/LSE contract mismatch is present. |
| `origin/yuxin/fp8-rope-dsa@519165c2` | Reproduced | Diagnostic | Barrier fix before bounds/LSE correction; same performance fixture and output contract. |
| Delivery candidate with bounds/LSE correction | New | Product-valid | Official-style matrix: `3 passed`; full `tests/test_sparse_mla_fp8.py`: `37 passed, 1 skipped`; 1,000-iteration persistent-row stress: `1 passed`. |

Performance A/B on MUSA S5000, `batch=896`, `seq_len_kv=32768`, five rounds
with 20 warmups and 50 timed repeats per round:

| Source | top-k 512 | top-k 2048 |
|---|---:|---:|
| `a1049874` | 355.780 us | 1152.280 us |
| `519165c2` | 396.060 us | 1224.000 us |
| candidate with bounds/LSE correction | 401.480 us | 1229.060 us |

The bounds/LSE correction adds approximately 1.4% at top-k 512 and 0.4% at
top-k 2048 relative to the already-fixed `519165c2`; the larger regression
versus `a1049874` is attributable to the persistent-row synchronization fix,
not to index validation or all-invalid handling. Candidate outputs and LSE
were bitwise identical to the valid-index reference fixture.

## End-to-End Example

[`examples/fp8_mla_decode.py`](examples/fp8_mla_decode.py) runs the customer
path through the `flashinfer` wrapper: BF16 Q/K components are RoPE-transformed
and quantized into merged 576-byte E4M3 tensors, then passed to sparse MLA
decode. It deliberately uses non-unit per-tensor quant multipliers.

```bash
python examples/fp8_mla_decode.py
```

The quantization multipliers and decode descales must be paired. If
`Q_fp8 = cast(Q * quant_scale_q)` and
`KV_fp8 = cast(KV * quant_scale_kv)`, use:

```python
q_descale = 1.0 / quant_scale_q
kv_descale = 1.0 / quant_scale_kv
bmm1_scale = attention_scale * q_descale * kv_descale
bmm2_scale = kv_descale
```

The example also shows that `q_nope_out`/`q_rope_out` and
`k_nope_out`/`k_rope_out` are slices of merged `[... , 576]` outputs. This is
the intended zero-copy cache layout.

## Customer Call-Site Alignment

The two required import paths and function signatures match the pinned
FlashInfer surface used by the referenced SGLang DSA call site. The customer
decode form with Q length 1, cache page size 64, physical-token sparse indices
produced by SGLang's `page_size=1` index transformation, and explicit
`backend="trtllm-gen"` is covered.

The requirement text swaps the segment labels: the implemented 576-byte token
is 512 FP8 NoPE bytes followed by 64 FP8 RoPE bytes, matching the actual
FlashInfer/SGLang tensor slicing.

Remaining first-version differences from the broader upstream FlashInfer API:

- This is a focused `flashinfer` package exposing only `rope` and `decode`.
  A customer process that imports other FlashInfer APIs needs an integration
  audit or additional wrapper modules.
- The validated customer decode path has Q length 1, 64 heads, dimensions
  `kv_lora_rank=512` and `qk_rope_head_dim=64`, and sparse top-k that is
  positive and divisible by 64. The legacy `qk_nope_head_dim` value does not
  affect the absorbed 576-element query layout.
- `skip_softmax_threshold_scale_factor` must resolve to `None`, which is the
  referenced SGLang branch's default. A non-`None` environment setting raises
  `NotImplementedError`.
- `bmm1_scale` and `bmm2_scale` must be Python scalar values. Tensor scales,
  sinks, ragged query arguments, multi-CTA counters, and alternative backend
  modes are not implemented.
- `enable_pdl` and `max_seq_len` are accepted for call compatibility but do not
  alter MUSA kernel scheduling.
- The referenced SGLang helper currently quantizes with unit scales. To use
  non-unit Q/KV quantization in deployment, SGLang must propagate both
  reciprocal descales and pass `bmm2_scale` as shown above.
