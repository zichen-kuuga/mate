# MSA Compatibility Wrapper (fmha_sm100)

`fmha_sm100` is a compatibility wrapper package that preserves the MSA
`fmha_sm100` package name and import path while running on MUSA through MATE
MiniMax Sparse Attention operators.

## Overview

This wrapper is designed for projects that already target the MSA Python API.
It keeps the public `fmha_sm100` import surface and forwards supported calls to
`mate.msa_interface`.

The current compatibility scope includes:

- `fmha_sm100.fmha_sm100_plan`
- `fmha_sm100.fmha_sm100`
- `fmha_sm100.sparse_topk_select`
- `fmha_sm100.sparse.sparse_atten_func`
- `fmha_sm100.sparse.sparse_decode_atten_func`
- `fmha_sm100.sparse.build_k2q_csr`
- `fmha_sm100.sparse.sparse_fmha_plan`
- `fmha_sm100.sparse.sparse_fmha`

## Package and import

- Package name: `fmha_sm100`
- Import path: `fmha_sm100`
- Runtime backend: MATE MSA operators on MUSA

## Build

Build a wheel from the `wrappers/MSA` directory:

```bash
python -m build --wheel
```

## Installation

Install from source:

```bash
pip install --no-build-isolation -e .
```

Install a built wheel:

```bash
pip install dist/fmha_sm100-*.whl
```

## Import

```python
from fmha_sm100 import fmha_sm100, fmha_sm100_plan
from fmha_sm100.sparse import sparse_atten_func, sparse_decode_atten_func
```

## Sparse Decode Branches

`fmha_sm100.sparse.sparse_decode_atten_func` follows the upstream MSA
functional contract for `q2k_indices`:

| `q2k_indices` | MATE route | Notes |
| --- | --- | --- |
| `None` | Dense all-KV paged decode via `mate.msa_interface.msa` | Matches upstream MSA's dense fallback. `return_softmax_lse=True` is not implemented on this fallback path yet. |
| Tensor | Sparse decode via `mate.msa_interface.sparse_decode_atten_func` | The wrapper converts MSA-style q2k indices to MATE `kv_block_indexes` before dispatch. |

`SparseDecodePagedAttentionWrapper.plan()` caches `page_table`, `seqused_k`,
`seqlen_q`, `max_seqlen_k`, and optional `q2k_indices`; `run()` forwards to the
same functional decode route above. Passing `q2k_indices=None` through the
wrapper therefore also uses dense all-KV paged decode.

The following stateful decode planning options are accepted only as unset/false
compatibility parameters and otherwise raise `NotImplementedError`:

- `enable_cuda_graph`
- `fixed_split_size`
- `disable_split_kv`
- `max_grid_size`

## Compatibility Limits

| Symbol or mode | Status |
| --- | --- |
| `sparse_topk_select` | Implemented by MATE; input layout is MATE-native `[T, H, K]`, with ascending block-index output. |
| `build_k2q_csr` | Implemented by MATE and can return native sparse schedules. |
| `SparseK2qCsrBuilderSm100` | Reserved compatibility class; use `build_k2q_csr` directly for now. |
| `sparse_atten_nvfp4_kv_func` | FP4/NVFP4 path is out of scope and raises `NotImplementedError`. |
| `fp4_indexer_block_scores` | FP4 indexer helper is out of scope and raises `NotImplementedError`. |
| Dense fallback LSE | `q2k_indices=None` with `return_softmax_lse=True` is not implemented yet. |

## Notes

- This wrapper keeps the MSA-facing import surface, but execution is provided
  by MATE on MUSA.
- FP4/NVFP4 compatibility symbols are kept for import compatibility but are not
  implemented in this wrapper.
