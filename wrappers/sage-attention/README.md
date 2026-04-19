# SageAttention Wrapper for MATE

This package provides the supported high-level SageAttention wrapper on top of
MATE's dense quantized SageAttention backend.

## What Is SageAttention?

SageAttention is a quantized attention interface that lets Q/K and V use
recipe-controlled quantization while keeping a familiar `sageattn` Python API.
This wrapper exposes MATE's dense SageAttention path on MUSA through the public
entries `sageattn` and `sageattn_qk_int8_pv_fp8_cuda_sm90`.

Current status:
- Public wrapper entries: `sageattn`, `sageattn_qk_int8_pv_fp8_cuda_sm90`
- Backend dependency: `mate>=0.2.0`
- Supported execution path: dense SageAttention on MUSA
- Supported head dims: any positive head dim up to `128`
- Unsupported in this wrapper package: varlen, KV-cache wrapper entrypoints,
  `qk_quant_gran="per-warp"`, INT8 public wrapper entrypoints other than the
  SM90-compatible name, and low-level pre-quantized public APIs

## Installation

```bash
pip install sageattention
```

Or install from source:

```bash
cd wrappers/sage-attention
pip install -e .
```

## Usage

```python
from sageattention import sageattn, sageattn_qk_int8_pv_fp8_cuda_sm90

attn_output = sageattn(q, k, v, tensor_layout="HND", is_causal=False)
attn_output_sm90 = sageattn_qk_int8_pv_fp8_cuda_sm90(
    q,
    k,
    v,
    qk_quant_gran="per_thread",
)
```

- `q`, `k`, and `v` must be on the same MUSA device.
- `q`, `k`, and `v` must use `FP16` or `BF16`, and share the same dtype.
- The wrapper accepts any positive head dim up to `128`.
- `tensor_layout="HND"` expects `(batch, heads, seq, dim)`.
- `tensor_layout="NHD"` expects `(batch, seq, heads, dim)`.
- `return_lse=True` returns `(output, lse)`.
- `qk_quant_dtype` controls whether QK is quantized to `int8` or `fp8`.
- When `quant_recipe` is omitted, the wrapper uses `(128, 16, -1, 1)`.
- If `quant_recipe` is explicitly provided, it overrides `qk_quant_gran`.
- `quant_recipe` describes the quantization granularity on
  `(seqlen_q, seqlen_kv, headdim_qk, headdim_vo)`.
- `qk_quant_gran="per_thread"` maps to `(128, 16, -1, 1)`.
- `qk_quant_dtype="int8"` remains the default behavior.

## Notes

- `sageattn` forwards to `sageattn_qk_int8_pv_fp8_cuda_sm90`.
- `sageattn_qk_int8_pv_fp8_cuda_sm90` is kept as a compatibility name; the
  actual QK quantization dtype is controlled by `qk_quant_dtype`.
- The wrapper keeps public `tensor_layout` values as `"HND"` / `"NHD"`.
- Only `qk_quant_gran="per_thread"` is supported; other values raise and
  should be replaced with an explicit `quant_recipe`.

## License

Apache-2.0
