"""MP31 FlashAttention backward; packed inputs also represent dense batches."""

from dataclasses import asdict, dataclass
import hashlib
import itertools
import json

import torch

from .utils import Arch, MP31_ARCH, get_asm_dtype_from_torch_dtype


@dataclass(frozen=True)
class FlashAttentionBwdMubinId:
    arch: Arch
    dtype: torch.dtype
    is_causal: bool
    headdim_qk: int
    is_gqa: bool
    is_persistence: bool = False


def get_flash_attention_bwd_mubin_id_hash(asm_id):
    payload = asdict(asm_id)
    # Preserve the original packed/non-persistent dispatch hashes.
    if not payload["is_persistence"]:
        payload.pop("is_persistence")
    payload["dtype"] = get_asm_dtype_from_torch_dtype(asm_id.dtype)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass
class AsmFlashAttentionBwdSpec:
    valid: bool
    arch: Arch
    kernel_name: str
    src_file_name: str
    dtype: str
    is_causal: bool
    headdim_qk: int
    is_gqa: bool
    is_persistence: bool = False


def get_flash_attention_bwd_asm_specs():
    return [
        AsmFlashAttentionBwdSpec(
            True,
            MP31_ARCH,
            f"pending_flash_attention_bwd_{i}",
            "musa_tce_flash_atten_bwd_headdim_128_512_64x128_ws_musaasm.s"
            if dim == 128
            else "musa_tce_flash_atten_bwd_headdim_qk192v128_512_64x128_ws_musaasm.s",
            dtype,
            causal,
            dim,
            gqa,
            persistent,
        )
        for i, (dim, dtype, causal, gqa, persistent) in enumerate(
            itertools.product(
                (128, 192),
                ("half", "bfloat16"),
                (False, True),
                (False, True),
                (False, True),
            )
        )
    ]


def get_flash_attention_bwd_asm_kernel_config(specs):
    configs = []
    for spec in specs:
        render = dict(
            io_dtype=spec.dtype,
            dkdv_dtype="float" if spec.is_gqa else spec.dtype,
            with_softmax=True,
            with_causal=spec.is_causal,
            is_varlen=not spec.is_persistence,
            is_persistence=spec.is_persistence,
            is_deterministic=False,
        )
        if spec.headdim_qk == 192:
            render.update(tile_qk_hdim=192, tile_v_hdim=128)
        else:
            render["tile_hdim"] = 128
        configs.append(
            [spec.src_file_name, render, (spec.arch,), "musaasm", spec.kernel_name]
        )
    return configs


def get_mubin_flash_attention_bwd_kernel_map(specs):
    return [
        dict(
            kernel_name=spec.kernel_name,
            dispatch_hash=get_flash_attention_bwd_mubin_id_hash(
                FlashAttentionBwdMubinId(
                    spec.arch,
                    torch.float16 if spec.dtype == "half" else torch.bfloat16,
                    spec.is_causal,
                    spec.headdim_qk,
                    spec.is_gqa,
                    spec.is_persistence,
                )
            ),
        )
        for spec in specs
        if spec.valid
    ]
