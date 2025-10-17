import torch
import mate._C  # noqa: F401
from typing import Tuple, Optional, Literal


def bmm_fp8(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
    backend: Literal["mudnn", "auto"] = "auto",
    scale_granularity_mnk: Optional[Tuple[int, int, int]] = None,
):
    if backend not in ["mudnn", "auto"]:
        raise ValueError("backend must be one of ['mudnn', 'auto']")

    if scale_granularity_mnk is None:
        scale_granularity_mnk = (-1, -1, -1)

    if out is None:
        batch = a.size(0)
        m = a.size(1)
        n = b.size(2)

        if out_dtype not in [torch.bfloat16, torch.float16]:
            raise ValueError("Only bf16 and fp16 are supported for out_type!")

        out = torch.empty((batch, m, n), dtype=out_dtype, device=a.device)

    return torch.ops.mate.bmm_fp8(
        a, b, a_scale, b_scale, out, scale_granularity_mnk, backend
    )


def gemm_fp8_nt_groupwise(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode: Optional[Literal["MN", "K"]] = None,
    mma_sm: Optional[int] = None,
    scale_granularity_mnk: Optional[Tuple[int, int, int]] = None,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    backend: Literal["mudnn"] = "mudnn",
):
    if scale_major_mode is None:
        scale_major_mode = "K"

    if mma_sm is None:
        mma_sm = 1

    if mma_sm != 1:
        mma_sm = 1
        print("Warning: only mma_sm=1 is supported now, set mma_sm=1")

    if scale_granularity_mnk is None:
        scale_granularity_mnk = (1, 128, 128)

    if out is None:
        m = a.size(0)
        n = b.size(0)

        if out_dtype is None:
            out_dtype = torch.bfloat16

        if out_dtype not in [torch.bfloat16]:
            raise ValueError("Only bf16 and fp16 are supported for out_type!")

        out = torch.empty((m, n), dtype=out_dtype, device=a.device)

    return torch.ops.mate.gemm_fp8_nt_groupwise(
        a,
        b,
        a_scale,
        b_scale,
        scale_major_mode,
        mma_sm,
        scale_granularity_mnk,
        out,
        backend,
    )


def group_deepgemm_fp8_nt_groupwise(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    m_indices: torch.Tensor,
    scale_granularity_mnk: Optional[Tuple[int, int, int]] = None,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    select_tile_m: Optional[int] = None,
):
    """Perform grouped FP8 GEMM operation in DeepGEMM style.

    This function performs a grouped GEMM operation where each group in tensor `b` is
    multiplied with the corresponding rows in tensor `a`. The grouping is determined
    by the `m_indices` tensor, which specifies which group each row belongs to.

    Args:
        a (torch.Tensor): Input tensor of shape ``(m, k)`` with FP8 data type (``torch.float8_e4m3fn``).
        b (torch.Tensor): Input tensor of shape ``(nr_group, n, k)`` with FP8 data type (``torch.float8_e4m3fn``). Each ``b[i]`` represent a different group that will be multiplied with the corresponding rows in `a`.
        a_scale (torch.Tensor): Scaling factors for tensor a of shape ``(m, k // scale_granularity_k)`` with ``torch.float32`` data type.
        b_scale (torch.Tensor): Scaling factors for tensor b of shape ``(nr_group, n // scale_granularity_n, k // scale_granularity_k)`` with ``torch.float32`` data type.
        m_indices (torch.Tensor): Group assignment tensor of shape ``(m,)`` with ``torch.int32`` data type, where each element indicates the group index for the corresponding row in `a`.
        scale_granularity_mnk (Optional[Tuple[int, int, int]]): Granularity for scaling in (M, N, K) dimensions, defaults to ``(1, 128, 128)``.
        out (Optional[torch.Tensor]): Pre-allocated output tensor of shape ``(m, n)``. If not provided, a new tensor will be created, defaults to None.
        out_dtype (Optional[torch.dtype]): Data type for the output tensor, defaults to torch.bfloat16. If `out` is provided, this argument is ignored.

    Returns:
        torch.Tensor: Output tensor of shape ``(m, n)`` containing the result of the grouped GEMM operation.
    """
    if out is None:
        m = a.size(0)
        n = b.size(1)
        out_dtype = torch.bfloat16 if out_dtype is None else out_dtype

        out = torch.empty((m, n), dtype=out_dtype, device=a.device)

    if scale_granularity_mnk is None:
        scale_granularity_mnk = (1, 128, 128)

    if select_tile_m is None:
        select_tile_m = 128

    return torch.ops.mate.mp31_fp8_gemm_nt_m_grouped_contiguous(
        a, b, a_scale, b_scale, m_indices, scale_granularity_mnk, out, select_tile_m
    )


def batch_deepgemm_fp8_nt_groupwise(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    scale_granularity_mnk: Optional[Tuple[int, int, int]] = None,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    select_tile_m: Optional[int] = None,
):
    """Perform batched FP8 GEMM operation in DeepGEMM style.

    This function performs a batched GEMM operation where each batch element in tensor `a`
    is multiplied with tensor `b`. The computation is controlled by `masked_m` that specifies
    which group each row belongs to.

    Args:
        a (torch.Tensor): Input tensor of shape ``(nr_group, max_m, k)`` with FP8 data type (`torch.float8_e4m3fn`).
        b (torch.Tensor): Input tensor of shape `(nr_group, n, k)` with FP8 data type (`torch.float8_e4m3fn`).
        a_scale (torch.Tensor): Scaling factors for tensor a of shape ``(nr_group, max_m, k // scale_granularity_k)`` with ``torch.float32`` data type.
        b_scale (torch.Tensor): Scaling factors for tensor b of shape ``(nr_group, n // scale_granularity_n, k // scale_granularity_k)`` with ``torch.float32`` data type.
        masked_m (torch.Tensor): Mask tensor of shape ``(nr_group, )``. Each element specifies the effective rows to be multiplied in each group.
        expected_m (int): Hint of expected size of the M dimension of each batch.
        scale_granularity_mnk (Optional[Tuple[int, int, int]]): Granularity for scaling in (M, N, K) dimensions, defaults to ``(1, 128, 128)``.
        out (Optional[torch.Tensor]): Pre-allocated output tensor of shape ``(nr_group, max_m, n)``, if not provided, a new tensor will be created, defaults to None.
        out_dtype (Optional[torch.dtype]): Data type for the output tensor, defaults to torch.bfloat16. If ``out`` is provided, this argument is ignored.

    Returns:
        torch.Tensor: Output tensor of shape ``(nr_group, max_m, n)`` containing the result of the batched GEMM operation.

    """
    if out is None:
        batch_sz = a.size(0)
        max_m = a.size(1)
        n = b.size(1)
        out_dtype = torch.bfloat16 if out_dtype is None else out_dtype

        out = torch.empty((batch_sz, max_m, n), dtype=out_dtype, device=a.device)

    if scale_granularity_mnk is None:
        scale_granularity_mnk = (1, 128, 128)

    if select_tile_m is None:
        select_tile_m = 0

    return torch.ops.mate.mp31_fp8_gemm_nt_m_grouped_masked(
        a,
        b,
        a_scale,
        b_scale,
        masked_m,
        expected_m,
        scale_granularity_mnk,
        out,
        select_tile_m,
    )
