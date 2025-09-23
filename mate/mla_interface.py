import torch
import mate._C  # noqa: F401
from typing import Optional


def mla(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv: torch.Tensor,
    kpe: torch.Tensor,
    page_table: torch.Tensor,  # [batch]
    kv_len: torch.Tensor,  # [batch]
    sm_scale: float,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    is_causal: bool = True,
):
    return torch.ops.mate.mla(
        q_nope,
        q_pe,
        ckv,
        kpe,
        page_table,
        kv_len,
        sm_scale,
        out,
        lse,
        is_causal,
    )
