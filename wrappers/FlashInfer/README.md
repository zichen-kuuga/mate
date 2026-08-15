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
