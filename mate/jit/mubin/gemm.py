from __future__ import annotations

import functools
from typing import Any, Optional, Tuple

import torch

from mate.artifacts import ensure_mubin_module_artifacts
from mate.mate_runtime import get_physical_num_mps, resolve_num_mps

from .runtime import load_mubin_runtime_api


@functools.cache
def _get_gemm_api(module_dir_text: str) -> Any:
    return load_mubin_runtime_api("gemm", "gemm_api", module_dir_text)


@functools.cache
def _get_api() -> Any:
    module_dir = ensure_mubin_module_artifacts("gemm")
    return _get_gemm_api(str(module_dir))


def _resolve_mp_counts(
    device: torch.device, num_mp: Optional[int] = None
) -> tuple[int, int]:
    return get_physical_num_mps(device), resolve_num_mps(device, num_mp)


def ragged_moe_gemm_8bit_mubin(
    input_a: Tuple[torch.Tensor, torch.Tensor],
    input_b: Tuple[torch.Tensor, torch.Tensor],
    ragged_tokens_info: torch.Tensor,
    scale_granularity_mnk: Tuple[int, int, int],
    out: torch.Tensor,
    alignment_m: int,
    num_mp: Optional[int] = None,
):
    total_mp_count, target_mp_count = _resolve_mp_counts(input_a[0].device, num_mp)
    return _get_api().ragged_moe_gemm_8bit_mubin(
        input_a,
        input_b,
        ragged_tokens_info,
        scale_granularity_mnk,
        out,
        alignment_m,
        total_mp_count,
        target_mp_count,
    )


def masked_moe_gemm_8bit_mubin(
    input_a: Tuple[torch.Tensor, torch.Tensor],
    input_b: Tuple[torch.Tensor, torch.Tensor],
    masked_tokens_info: torch.Tensor,
    scale_granularity_mnk: Tuple[int, int, int],
    out: torch.Tensor,
    expect_tokens: Optional[int],
    signal: Optional[torch.Tensor],
    num_mp: Optional[int] = None,
):
    total_mp_count, target_mp_count = _resolve_mp_counts(input_a[0].device, num_mp)
    return _get_api().masked_moe_gemm_8bit_mubin(
        input_a,
        input_b,
        masked_tokens_info,
        scale_granularity_mnk,
        out,
        expect_tokens,
        signal,
        total_mp_count,
        target_mp_count,
    )


def ragged_moe_gemm_w4a8_mubin(
    input_a: Tuple[torch.Tensor, torch.Tensor],
    input_b: Tuple[torch.Tensor, torch.Tensor],
    ragged_tokens_info: torch.Tensor,
    out: torch.Tensor,
    alignment_m: int,
    a_quant_recipe: Tuple[int, int],
    b_quant_recipe: Tuple[int, int],
    num_mp: Optional[int] = None,
):
    total_mp_count, target_mp_count = _resolve_mp_counts(input_a[0].device, num_mp)
    return _get_api().ragged_moe_gemm_w4a8_mubin(
        input_a,
        input_b,
        ragged_tokens_info,
        out,
        alignment_m,
        a_quant_recipe,
        b_quant_recipe,
        total_mp_count,
        target_mp_count,
    )


def masked_moe_gemm_w4a8_mubin(
    input_a: Tuple[torch.Tensor, torch.Tensor],
    input_b: Tuple[torch.Tensor, torch.Tensor],
    masked_tokens_info: torch.Tensor,
    out: torch.Tensor,
    expect_tokens: Optional[int],
    signal: Optional[torch.Tensor],
    a_quant_recipe: Tuple[int, int],
    b_quant_recipe: Tuple[int, int],
    num_mp: Optional[int] = None,
):
    total_mp_count, target_mp_count = _resolve_mp_counts(input_a[0].device, num_mp)
    return _get_api().masked_moe_gemm_w4a8_mubin(
        input_a,
        input_b,
        masked_tokens_info,
        out,
        expect_tokens,
        signal,
        a_quant_recipe,
        b_quant_recipe,
        total_mp_count,
        target_mp_count,
    )


def ragged_k_moe_gemm_8bit_mubin(
    input_a: Tuple[torch.Tensor, torch.Tensor],
    input_b: Tuple[torch.Tensor, torch.Tensor],
    ragged_tokens_info: torch.Tensor,
    scale_granularity_mnk: Tuple[int, int, int],
    out: torch.Tensor,
    num_mp: Optional[int] = None,
):
    total_mp_count, target_mp_count = _resolve_mp_counts(input_a[0].device, num_mp)
    return _get_api().ragged_k_moe_gemm_8bit_mubin(
        input_a,
        input_b,
        ragged_tokens_info,
        scale_granularity_mnk,
        out,
        total_mp_count,
        target_mp_count,
    )


def m_grouped_contig_gemm_8bit_mubin(
    input_a: Tuple[torch.Tensor, torch.Tensor],
    input_b: Tuple[torch.Tensor, torch.Tensor],
    group_m_idx: torch.Tensor,
    scale_granularity_mnk: Tuple[int, int, int],
    out: torch.Tensor,
    major_a_mode: str,
    major_b_mode: str,
    num_mp: Optional[int] = None,
):
    total_mp_count, target_mp_count = _resolve_mp_counts(input_a[0].device, num_mp)
    return _get_api().m_grouped_contig_gemm_8bit_mubin(
        input_a,
        input_b,
        group_m_idx,
        scale_granularity_mnk,
        out,
        major_a_mode,
        major_b_mode,
        total_mp_count,
        target_mp_count,
    )


def ragged_moe_gemm_16bit_mubin(
    a: torch.Tensor,
    b: torch.Tensor,
    ragged_tokens_info: torch.Tensor,
    out: torch.Tensor,
    use_psum_layout: bool,
    expected_m_for_psum_layout: Optional[int],
    alignment_m: int,
    num_mp: Optional[int] = None,
):
    total_mp_count, target_mp_count = _resolve_mp_counts(a.device, num_mp)
    return _get_api().ragged_moe_gemm_16bit_mubin(
        a,
        b,
        ragged_tokens_info,
        out,
        use_psum_layout,
        expected_m_for_psum_layout,
        alignment_m,
        total_mp_count,
        target_mp_count,
    )


def masked_moe_gemm_16bit_mubin(
    a: torch.Tensor,
    b: torch.Tensor,
    masked_tokens_info: torch.Tensor,
    out: torch.Tensor,
    expect_tokens: Optional[int],
    signal: Optional[torch.Tensor],
    num_mp: Optional[int] = None,
):
    total_mp_count, target_mp_count = _resolve_mp_counts(a.device, num_mp)
    return _get_api().masked_moe_gemm_16bit_mubin(
        a,
        b,
        masked_tokens_info,
        out,
        expect_tokens,
        signal,
        total_mp_count,
        target_mp_count,
    )


def ragged_k_moe_gemm_16bit_mubin(
    a: torch.Tensor,
    b: torch.Tensor,
    ragged_tokens_info: torch.Tensor,
    out: torch.Tensor,
    num_mp: Optional[int] = None,
):
    total_mp_count, target_mp_count = _resolve_mp_counts(a.device, num_mp)
    return _get_api().ragged_k_moe_gemm_16bit_mubin(
        a,
        b,
        ragged_tokens_info,
        out,
        total_mp_count,
        target_mp_count,
    )


def m_grouped_contig_gemm_16bit_mubin(
    a: torch.Tensor,
    b: torch.Tensor,
    group_m_idx: torch.Tensor,
    out: torch.Tensor,
    major_a_mode: str,
    major_b_mode: str,
    num_mp: Optional[int] = None,
):
    total_mp_count, target_mp_count = _resolve_mp_counts(a.device, num_mp)
    return _get_api().m_grouped_contig_gemm_16bit_mubin(
        a,
        b,
        group_m_idx,
        out,
        major_a_mode,
        major_b_mode,
        total_mp_count,
        target_mp_count,
    )


def groupwise_gemm_8bit_fp8output_mubin(
    input_a: Tuple[torch.Tensor, torch.Tensor],
    input_b: Tuple[torch.Tensor, torch.Tensor],
    scale_granularity_mnk: Tuple[int, int, int],
    out: torch.Tensor,
    output_scale: torch.Tensor,
    major_a_mode: str,
    major_b_mode: str,
    num_mp: Optional[int] = None,
):
    total_mp_count, target_mp_count = _resolve_mp_counts(input_a[0].device, num_mp)
    return _get_api().groupwise_gemm_8bit_fp8output_mubin(
        input_a,
        input_b,
        scale_granularity_mnk,
        out,
        output_scale,
        major_a_mode,
        major_b_mode,
        total_mp_count,
        target_mp_count,
    )


__all__ = [
    "groupwise_gemm_8bit_fp8output_mubin",
    "m_grouped_contig_gemm_16bit_mubin",
    "m_grouped_contig_gemm_8bit_mubin",
    "masked_moe_gemm_16bit_mubin",
    "masked_moe_gemm_8bit_mubin",
    "masked_moe_gemm_w4a8_mubin",
    "ragged_k_moe_gemm_16bit_mubin",
    "ragged_k_moe_gemm_8bit_mubin",
    "ragged_moe_gemm_16bit_mubin",
    "ragged_moe_gemm_8bit_mubin",
    "ragged_moe_gemm_w4a8_mubin",
]
