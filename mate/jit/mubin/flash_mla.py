from __future__ import annotations

import functools
from typing import Any, Optional

import torch

from mate.artifacts import ensure_mubin_module_artifacts

from .runtime import load_mubin_runtime_api


@functools.cache
def _get_flash_mla_api(module_dir_text: str) -> Any:
    return load_mubin_runtime_api("flash_mla", "flash_mla_api", module_dir_text)


@functools.cache
def _get_api() -> Any:
    module_dir = ensure_mubin_module_artifacts("flash_mla")
    return _get_flash_mla_api(str(module_dir))


def flash_mla_asm_mubin(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv: torch.Tensor,
    kpe: torch.Tensor,
    seqlens_k: torch.Tensor,
    block_table: torch.Tensor,
    tile_scheduler_metadata: torch.Tensor,
    num_splits: torch.Tensor,
    out: torch.Tensor,
    out_lse: torch.Tensor,
    softmax_scale: float,
    is_causal: bool,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
):
    return _get_api().flash_mla_asm_mubin(
        q_nope,
        q_pe,
        ckv,
        kpe,
        seqlens_k,
        block_table,
        tile_scheduler_metadata,
        num_splits,
        out,
        out_lse,
        softmax_scale,
        is_causal,
        cu_seqlens_q,
        max_seqlen_q,
    )


__all__ = ["flash_mla_asm_mubin"]
