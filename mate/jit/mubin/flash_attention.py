from __future__ import annotations

import functools
from typing import Optional

import torch

from mate.artifacts import ensure_mubin_module_artifacts

from .runtime import load_mubin_runtime_api


@functools.cache
def _get_flash_attention_api(module_dir_text: str):
    return load_mubin_runtime_api(
        "flash_attention",
        "flash_attention_api",
        module_dir_text,
    )


@functools.cache
def _get_api():
    module_dir = ensure_mubin_module_artifacts("flash_attention")
    return _get_flash_attention_api(str(module_dir))


def flash_atten_varlen_asm_mubin(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    out: torch.Tensor,
    out_lse: torch.Tensor,
    is_causal: bool,
    input_cu_seqlen_q: Optional[torch.Tensor] = None,
    input_cu_seqlen_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_kv: Optional[int] = None,
):
    return _get_api().flash_atten_varlen_asm_mubin(
        q,
        k,
        v,
        softmax_scale,
        out,
        out_lse,
        is_causal,
        input_cu_seqlen_q,
        input_cu_seqlen_k,
        max_seqlen_q,
        max_seqlen_kv,
    )


__all__ = ["flash_atten_varlen_asm_mubin"]
