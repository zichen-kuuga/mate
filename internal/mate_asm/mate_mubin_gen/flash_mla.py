from dataclasses import asdict, dataclass
import hashlib
import json
from typing import List

import torch

from .utils import Arch, MP31_ARCH, get_asm_dtype_from_torch_dtype


@dataclass(frozen=True)
class FlashMLAMubinId:
    arch: Arch
    dtype: torch.dtype
    is_causal: bool
    is_varlen_q: bool


def get_flash_mla_mubin_id_hash(asm_id: FlashMLAMubinId) -> str:
    payload = asdict(asm_id)
    payload["dtype"] = get_asm_dtype_from_torch_dtype(asm_id.dtype)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class AsmFlashMLASpec:
    valid: bool

    arch: Arch
    kernel_name: str
    src_file_name: str

    is_causal: bool
    is_varlen_q: bool

    dtype: str


def _get_torch_dtype(dtype_name: str):
    return {
        "bfloat16": torch.bfloat16,
        "half": torch.float16,
    }[dtype_name]


def get_flash_mla_asm_specs():
    arch = MP31_ARCH
    is_causal = [True, False]
    is_varlen_q = [True, False]

    dtypes = ["bfloat16", "half"]

    asm = ["musa_tce_flash_mla_ws_musaasm.s"]

    specs = []
    for file in asm:
        for dtype in dtypes:
            for causal in is_causal:
                for varlen_q in is_varlen_q:
                    spec = AsmFlashMLASpec(
                        valid=True,
                        arch=arch,
                        kernel_name=f"pending_flash_mla_{len(specs)}",
                        src_file_name=file,
                        is_causal=causal,
                        is_varlen_q=varlen_q,
                        dtype=dtype,
                    )
                    specs.append(spec)

    return specs


def get_flash_mla_asm_kernel_config(specs: List[AsmFlashMLASpec]):
    asm_config = []

    for spec in specs:
        asm_config.append(
            [
                spec.src_file_name,
                {
                    "io_dtype": spec.dtype,
                    "with_causal": spec.is_causal,
                    "is_varlen_q": spec.is_varlen_q,
                },
                (spec.arch,),
                "musaasm",
                spec.kernel_name,
            ]
        )

    return asm_config


def get_mubin_flash_mla_kernel_map(specs: List[AsmFlashMLASpec]):
    kernel_map = []
    for spec in specs:
        if not spec.valid:
            continue
        asm_id = FlashMLAMubinId(
            arch=spec.arch,
            dtype=_get_torch_dtype(spec.dtype),
            is_causal=spec.is_causal,
            is_varlen_q=spec.is_varlen_q,
        )
        kernel_map.append(
            {
                "kernel_name": spec.kernel_name,
                "dispatch_hash": get_flash_mla_mubin_id_hash(asm_id),
            }
        )
    return kernel_map
