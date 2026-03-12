# flash-attention

`flash-attention` provides Python wrappers for FMHA kernels on MUSA.

## Build

```bash
python -m build --wheel --no-isolation
```

## Installation

Install from source:

```bash
pip install --no-build-isolation -e .
```

## Import

Import the package directly:

```python
import flash_attn
```

You can also import individual APIs:

```python
from flash_attn import flash_attn_with_kvcache, flash_attn_varlen_func
```
