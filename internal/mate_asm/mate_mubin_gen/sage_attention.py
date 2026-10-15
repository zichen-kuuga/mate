from dataclasses import asdict, dataclass
import hashlib
import json
from typing import List

import torch

from .utils import Arch, MP31_ARCH, get_asm_dtype_from_torch_dtype


@dataclass(frozen=True)
class SageAttentionMubinId:
    arch: Arch
    q_dtype: torch.dtype
    k_dtype: torch.dtype
    v_dtype: torch.dtype
    is_causal: bool
    is_kv_cache: bool
    is_varlen: bool
    headdim_qk: int
    quant_mode: int
    is_qk_int8: bool
    fp8_output: bool


def get_sage_attention_mubin_id_hash(asm_id: SageAttentionMubinId) -> str:
    payload = asdict(asm_id)
    for dtype_key in ("q_dtype", "k_dtype", "v_dtype"):
        payload[dtype_key] = get_asm_dtype_from_torch_dtype(getattr(asm_id, dtype_key))
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class AsmSageAttentionSpec:
    valid: bool
    arch: Arch
    kernel_name: str
    src_file_name: str
    is_causal: bool
    is_varlen: bool
    is_persistence: bool
    is_kv_cache: bool
    dtype: str
    headdim_qk: int
    quant_mode: int
    is_qk_int8: bool
    fp8_output: bool


def get_sage_attention_asm_specs():
    arch = MP31_ARCH
    is_causal = [True, False]
    is_varlen = [True, False]
    is_kv_cache = [True, False]
    specs = []

    # SageAttention intentionally owns the fp8 FlashAttention-like render
    # variants locally so it stays first-class and import-independent. Final
    # names are parsed from rendered ASM symbols, not predicted in Python.
    fp8_asm = [
        ("musa_tce_flash_atten_headdim_128_musaasm_fp8.s", 128),
    ]
    quant_modes = [0, 2, 6, 7]
    is_qk_int8 = [True, False]
    output_fp8 = [True, False]

    for file, headdim_qk in fp8_asm:
        for dtype in ["fp8_e4m3"]:
            for causal in is_causal:
                for varlen in is_varlen:
                    for kv_cache in is_kv_cache:
                        for quant_mode in quant_modes:
                            for qk_int8 in is_qk_int8:
                                for fp8_output in output_fp8:
                                    if varlen:
                                        continue
                                    if kv_cache and quant_mode == 7:
                                        continue
                                    persistence = causal
                                    specs.append(
                                        AsmSageAttentionSpec(
                                            valid=True,
                                            arch=arch,
                                            kernel_name=f"pending_sage_attention_{len(specs)}",
                                            src_file_name=file,
                                            is_causal=causal,
                                            is_varlen=varlen,
                                            is_persistence=persistence,
                                            is_kv_cache=kv_cache,
                                            dtype=dtype,
                                            headdim_qk=headdim_qk,
                                            quant_mode=quant_mode,
                                            is_qk_int8=qk_int8,
                                            fp8_output=fp8_output,
                                        )
                                    )
    return specs


def get_sage_attention_asm_kernel_config(specs: List[AsmSageAttentionSpec]):
    asm_config = []
    for spec in specs:
        asm_config.append(
            [
                spec.src_file_name,
                {
                    "key_lsu_load": True,
                    "io_dtype": spec.dtype,
                    "mask_size": 0,
                    "with_softmax": True,
                    "with_causal": spec.is_causal,
                    "is_varlen": spec.is_varlen,
                    "is_persistence": spec.is_persistence,
                    "is_kv_cache": spec.is_kv_cache,
                    "quant_mode": spec.quant_mode,
                    "is_qk_int8": spec.is_qk_int8,
                    "fp8_output": spec.fp8_output,
                },
                (spec.arch,),
                "musaasm",
                spec.kernel_name,
            ]
        )
    return asm_config


def get_mubin_sage_attention_kernel_map(specs: List[AsmSageAttentionSpec]):
    kernel_map = []
    for spec in specs:
        if not spec.valid:
            continue
        asm_id = SageAttentionMubinId(
            arch=spec.arch,
            q_dtype=torch.int8 if spec.is_qk_int8 else torch.float8_e4m3fn,
            k_dtype=torch.int8 if spec.is_qk_int8 else torch.float8_e4m3fn,
            v_dtype=torch.float8_e4m3fn,
            is_causal=spec.is_causal,
            is_kv_cache=spec.is_kv_cache,
            is_varlen=spec.is_varlen,
            headdim_qk=spec.headdim_qk,
            quant_mode=spec.quant_mode,
            is_qk_int8=spec.is_qk_int8,
            fp8_output=spec.fp8_output,
        )
        kernel_map.append(
            {
                "kernel_name": spec.kernel_name,
                "dispatch_hash": get_sage_attention_mubin_id_hash(asm_id),
            }
        )
    return kernel_map
