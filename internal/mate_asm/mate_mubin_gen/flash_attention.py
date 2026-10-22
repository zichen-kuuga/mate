from dataclasses import asdict, dataclass, replace
import hashlib
import json
from typing import List

import torch

from .utils import Arch, MP31_ARCH, get_asm_dtype_from_torch_dtype


@dataclass(frozen=True)
class FlashAttentionMubinId:
    arch: Arch
    dtype: torch.dtype
    is_causal: bool
    is_varlen: bool
    headdim_qk: int
    has_max_logits: bool = False


def get_flash_attention_mubin_id_hash(asm_id: FlashAttentionMubinId) -> str:
    payload = asdict(asm_id)
    if not payload["has_max_logits"]:
        del payload["has_max_logits"]
    payload["dtype"] = get_asm_dtype_from_torch_dtype(asm_id.dtype)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class AsmFlashAttentionSpec:
    valid: bool

    arch: Arch
    kernel_name: str
    src_file_name: str

    is_causal: bool
    is_varlen: bool
    is_persistence: bool

    dtype: str

    headdim_qk: int
    has_max_logits: bool = False


def _get_torch_dtype(dtype_name: str):
    return {
        "bfloat16": torch.bfloat16,
        "half": torch.float16,
    }[dtype_name]


def get_flash_attention_asm_specs():
    arch = MP31_ARCH
    is_causal = [True, False]
    is_varlen = [True, False]

    dtypes = ["bfloat16", "half"]

    asm = [
        ("musa_tce_flash_atten_headdim_128_musaasm.s", 128),
        ("musa_tce_flash_atten_headdim_192_128_musaasm.s", 192),
    ]

    specs = []
    for file, headdim_qk in asm:
        for dtype in dtypes:
            for causal in is_causal:
                for varlen in is_varlen:
                    spec = AsmFlashAttentionSpec(
                        valid=True,
                        arch=arch,
                        kernel_name=f"pending_flash_attention_{len(specs)}",
                        src_file_name=file,
                        is_causal=causal,
                        is_varlen=varlen,
                        is_persistence=not varlen,
                        dtype=dtype,
                        headdim_qk=headdim_qk,
                    )

                    specs.append(spec)

    max_specs = [
        replace(spec, kernel_name=f"{spec.kernel_name}_max_logits", has_max_logits=True)
        for spec in specs
    ]
    return specs + max_specs


def get_flash_attention_asm_kernel_config(specs: List[AsmFlashAttentionSpec]):
    asm_config = []

    for spec in specs:
        render_config = {
            "key_lsu_load": True,
            "io_dtype": spec.dtype,
            "with_softmax": True,
            "with_causal": spec.is_causal,
            "is_varlen": spec.is_varlen,
            "is_persistence": spec.is_persistence,
        }
        if spec.has_max_logits:
            render_config["has_max_logits"] = True
        if spec.headdim_qk == 192:
            render_config.update(
                {
                    "tile_qk_hdim": 192,
                    "tile_v_hdim": 128,
                }
            )
        else:
            render_config["tile_hdim"] = 128

        asm_config.append(
            [
                spec.src_file_name,
                render_config,
                (spec.arch,),
                "musaasm",
                spec.kernel_name,
            ]
        )

    return asm_config


def get_mubin_flash_attention_kernel_map(specs: List[AsmFlashAttentionSpec]):
    kernel_map = []
    for spec in specs:
        if not spec.valid:
            continue
        asm_id = FlashAttentionMubinId(
            arch=spec.arch,
            dtype=_get_torch_dtype(spec.dtype),
            is_causal=spec.is_causal,
            is_varlen=spec.is_varlen,
            headdim_qk=spec.headdim_qk,
            has_max_logits=spec.has_max_logits,
        )
        kernel_map.append(
            {
                "kernel_name": spec.kernel_name,
                "dispatch_hash": get_flash_attention_mubin_id_hash(asm_id),
            }
        )
    return kernel_map
