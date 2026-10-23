Qwen Sparse Attention
=====================

MATE provides MQA score and sparse Core Attention for prepared inputs.
Projection, RMSNorm, RoPE, cache updates, Top-K selection and index expansion
belong to the caller.
Native execution supports MP31 (S5000) with TileLang-MUSA 0.1.12+musa.4;
other architectures are rejected before compilation.

MQA score
---------

The canonical score input is BF16 or FP16 query ``[B,Q,4,128]`` and compressed
key ``[B,N,128]``. Each compressed key represents four tokens. Scores sum the
four head-wise ReLU dot products, scaled by ``1/sqrt(128)``. Incomplete or
future blocks are masked.

``qsa_mqa_prefill`` takes packed queries, shared keys and per-row key intervals.
``qsa_mqa_decode`` takes paged compressed keys, a page table and compressed
context lengths. ``scale`` is a multiplier; ``score_scale`` is a denominator.
Do not pass both. The caller supplies valid active pages; unused entries may
be ``-1``. Native decode masks missing or out-of-range pages to ``-inf``.

Core Attention
--------------

``qsa_sparse_attention`` consumes framework-prepared request-local indices
shared by all Q heads. TileLang requires int32 indices, positions, lengths
and page tables. ``-1`` pads the indices; kernels mask invalid or future tokens.
Selection widths may include padding beyond the canonical 2051 slots; generic
paths use the actual runtime width. The caller controls the selected-token budget.
The wrapper uses supplied metadata without dtype conversion. Batch/query
dimensions of query, indices, gate and output must form zero-copy row views;
otherwise pass framework-prepared flattened tensors.

The canonical geometry is 24 Q heads, two KV heads and D256. Contiguous,
direct-paged and SplitKV kernels also accept positive divisible Hq/Hkv with
group size up to 16. Global Q/O use logical heads; dummy compute-tile rows
are zero-filled in shared memory. Structured prefill and warp specialization
currently require canonical geometry. Generic paged prefill also supports
local 3/1 heads.

Paged K/V use ``[pages,page_size,Hkv,256]``. Reference execution also accepts
flattened varlen KV. Native kernels mask missing or out-of-range pages. ``seq_lens_q`` counts
query rows per request, independently of cached causal positions. Padded rows
produce zero output. Optional int32 ``block_indices`` must describe the
four-token blocks that produced ``token_indices``.

``num_splits=None`` selects the prefill/decode schedule; a positive integer
sets the split count explicitly. ``1`` disables SplitKV. Warp specialization
is opt-in. ``gate`` applies sigmoid gating; output projection remains external.
``return_lse=True`` exports native softmax statistics; paged execution combines
SplitKV statistics without repeating QK or PV.

Q/K/V, indices, metadata and optional ``out`` support sliced views and storage
offsets. Concrete strides are runtime int64 parameters. K/V require aligned
unit feature strides; the regular prefill path requires contiguous K/V.
MQA score/prefill requires positive outer strides on active Q/K axes. MQA
decode accepts broadcast Q through its LSU load path.
The native paths bind ``out`` directly and reject input/output overlap.
The caller prepares valid request IDs, monotonic cumulative lengths ending at
the tensor row count, and sequence lengths within KV capacity. Native wrappers
check shape, dtype, device and layout without reading device contents. Warmed-up
native MQA and logical/physical Core APIs support MUSA Graph capture/replay;
replay consumes current metadata. Explicit reference execution is outside this guarantee.

Alternatively, pass ``selected_kv_indices=`` instead of ``token_indices`` to
consume flattened BF16 Q/K/V and framework-prepared physical token indices.
This mode does not translate pages or add causal filtering. Its metadata-only
validation supports public MUSA Graph capture/replay after warmup. Optional
``out`` and natural-log ``lse`` buffers are bound directly to the kernels;
providing ``lse`` writes it regardless of ``return_lse``. Empty selections return
zero output and ``-inf`` LSE. FP8 KV and FP8 compute remain unsupported.
``softmax_scale`` aliases ``scale``; supplying both is an error. Physical indices
cannot be combined with logical request/page metadata or gating.

The default ``backend='tilelang'`` directly uses native kernels for supported
MUSA layouts and head geometry. Unsupported combinations raise an error; there
is no automatic reference fallback. ``backend='reference'`` explicitly selects
the PyTorch oracle. The ``auto`` backend is not supported.

Entrypoints
-----------

.. currentmodule:: mate

.. autofunction:: qsa_indexer_mqa_score
.. autofunction:: qsa_mqa
.. autofunction:: qsa_mqa_decode
.. autofunction:: qsa_mqa_prefill
.. autofunction:: qsa_sparse_attention
