from __future__ import annotations

import functools
from typing import Any, Optional

import torch

from mate.artifacts import ensure_mubin_module_artifacts

from .runtime import load_mubin_runtime_api


@functools.cache
def _get_sage_attention_api(module_dir_text: str) -> Any:
    return load_mubin_runtime_api(
        "sage_attention",
        "sage_attention_api",
        module_dir_text,
    )


@functools.cache
def _get_api() -> Any:
    module_dir = ensure_mubin_module_artifacts("sage_attention")
    return _get_sage_attention_api(str(module_dir))


def sage_attn_quantized_mubin(
    out: torch.Tensor,
    out_scale: Optional[torch.Tensor],
    out_lse: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    is_causal: bool,
    quant_mode: int,
):
    return _get_api().sage_attn_quantized_mubin(
        out,
        out_scale,
        out_lse,
        q,
        k,
        v,
        softmax_scale,
        q_scale,
        k_scale,
        v_scale,
        is_causal,
        quant_mode,
    )


def sage_attn_quantized_with_kvcache_mubin(
    out: torch.Tensor,
    out_scale: Optional[torch.Tensor],
    out_lse: torch.Tensor,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    softmax_scale: float,
    is_causal: bool,
    quant_mode: int,
):
    return _get_api().sage_attn_quantized_with_kvcache_mubin(
        out,
        out_scale,
        out_lse,
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        q_scale,
        k_scale,
        v_scale,
        softmax_scale,
        is_causal,
        quant_mode,
    )


__all__ = [
    "sage_attn_quantized_mubin",
    "sage_attn_quantized_with_kvcache_mubin",
]
