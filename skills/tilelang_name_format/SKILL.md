---
name: tilelang-name-format
description: Use when editing MATE TileLang kernels to enforce local naming conventions for functions, macros, tensor parameters, shared/local buffers, low-level thread coordinates, and compile-time derived values.
---

# TileLang Kernel Naming

MATE TileLang kernels follow Python-style names by default. TileLang's public
programming guides describe the DSL and kernel structure, but they do not define
a project-wide naming convention, so sparse MLA kernels use the local rules below.

- Use `snake_case` for functions, macros, ordinary variables, and tensor parameters.
- Use tensor names that match host-side ABI names where possible, for example `q`,
  `kv_rope`, `topk_length`, `num_splits`, and `output_partial`.
- Use scope suffixes for buffers and fragments, for example `kv_shared_l`,
  `scores_shared`, `q_fragment`, and `acc_fragment`.
- Keep short low-level load/thread coordinates only when the prefix is consistent,
  for example `ldg_tx`, `ldg_ty`, `ldg_scale_tx`, and `ldg_scale_ty`.
- Use descriptive lower-case names for derived compile-time values such as
  `block_i`, `heads_per_block`, `head_repeats`, and `padded_head_kv`.
- Avoid mixed styles such as `KV_NoPE`, `TopkLength`, `NI_orig`, `TOTAL_NI`, or
  single-letter aliases mixed with descriptive names unless the name is a loop
  index in a very small scope.
