# deep_gemm

`deep_gemm` provides Python wrappers for DeepGEMM kernels on MUSA.

## Overview

This package exposes a set of high-level Python APIs for invoking DeepGEMM kernels from Python code. It is intended for environments where the corresponding MUSA runtime and backend operators are already available.

## Build

Build a wheel from the deep_gemm project root:

```bash
python -m build --wheel --no-isolation
```

The generated wheel will be placed under:

```text
dist/
```

## Installation

Install from source:

```bash
pip install --no-build-isolation -e .
```

Or install a built wheel:

```bash
pip install dist/deep_gemm-<version>-*.whl
```

## Import

Import the package directly:

```python
import deep_gemm
```

You can also import individual APIs:

```python
from deep_gemm import (
    m_grouped_bf16_gemm_nt_contiguous,
    m_grouped_bf16_gemm_nt_masked,
    m_grouped_fp8_gemm_nt_contiguous,
    m_grouped_fp8_gemm_nt_masked,
    fp8_gemm_nt,
    get_paged_mqa_logits_metadata,
    fp8_paged_mqa_logits,
    fp8_mqa_logits,
)
```

## Available APIs

The following APIs are currently exposed:

- `m_grouped_bf16_gemm_nt_contiguous`
- `m_grouped_bf16_gemm_nt_masked`
- `m_grouped_fp8_gemm_nt_contiguous`
- `m_grouped_fp8_gemm_nt_masked`
- `fp8_gemm_nt`
- `get_paged_mqa_logits_metadata`
- `fp8_paged_mqa_logits`
- `fp8_mqa_logits`

Legacy aliases:

- `fp8_m_grouped_gemm_nt_masked`
- `bf16_m_grouped_gemm_nt_masked`

## Examples

An example script is provided at:

```text
examples/run_deep_gemm.py
```

Run all examples:

```bash
python examples/run_deep_gemm.py
```

Run the FP8 grouped GEMM example only:

```bash
python examples/run_deep_gemm.py --example fp8_gemm
```

