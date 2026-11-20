from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
from typing import List
from collections import namedtuple
from itertools import product

import torch

from .utils import Arch, MP31_ARCH, get_asm_dtype_from_torch_dtype


class MoeGemmMode(Enum):
    NO_GROUP = 0
    RAGGED_EXPERT_LAYOUT = 1
    RESERVE1 = 2
    RAGGED = 3
    MASKED = 4
    BYTE_ML_RAGGED = 5
    K_CONTIG = 6


class TensorMajor(Enum):
    K = "K"
    MN = "MN"


class TensorQuantMode(Enum):
    NO_QUANT = 0
    TENSOR = 1
    CHANNEL = 2
    BLOCK = 3
    GROUP = 4


class AsmDType(str, Enum):
    INT4 = "int4"
    FP4_E2M1 = "fp4_e2m1"
    FP8_E8M0 = "fp8_e8m0"


class MxScaleMode(Enum):
    NONE = 0
    E8M0 = 1
    E4M3 = 2
    FP4_E8M0 = 3


@dataclass(frozen=True)
class GemmKernelBlock:
    num_thread: int = 512
    tile_m: int = 256
    tile_n: int = 256
    tile_k: int = 128
    num_buffer: int = 2
    blk_per_mp: int = 1
    num_squad_m: int = 2
    num_squad_n: int = 2
    macro_tile_x: int = 2
    switch_swizzle: int = 0


@dataclass(frozen=True)
class GemmMubinId:
    arch: Arch
    a_type: str
    b_type: str
    d_type: str
    dtype_bias_scale: str
    group_mode: MoeGemmMode
    quant_mode_a: TensorQuantMode
    quant_mode_b: TensorQuantMode
    quant_tile: int
    kernel_block: GemmKernelBlock
    major_a: TensorMajor
    major_b: TensorMajor
    tme_cache_hint_a: bool = False
    tme_cache_hint_b: bool = False
    fixed_scale_layout_a: bool = False
    fixed_scale_layout_b: bool = False
    enable_tme_split: bool = False
    enable_persistence: bool = False
    b_pack_bits: int = 8
    mx_scale: MxScaleMode = MxScaleMode.NONE
    n_split: bool = False


def get_gemm_mubin_id_hash(asm_id: GemmMubinId) -> str:
    payload = asdict(asm_id)
    for enum_key in (
        "group_mode",
        "quant_mode_a",
        "quant_mode_b",
        "major_a",
        "major_b",
        "mx_scale",
    ):
        payload[enum_key] = getattr(asm_id, enum_key).value
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class GemmMubinSpec:
    asm_id: GemmMubinId
    kernel_name: str


def get_gemm_8bit_asm_specs():
    arch = MP31_ARCH

    tile_blocks = [
        (256, 256, 128, 512, 2),
        (128, 256, 128, 256, 4),
        (256, 128, 128, 256, 4),
        # (128, 160, 128, 256, 4),
    ]

    src_dtypes = [
        (torch.float8_e5m2, torch.float8_e4m3fn),
        (torch.float8_e5m2, torch.float8_e5m2),
        (torch.float8_e4m3fn, torch.float8_e4m3fn),
        (torch.float8_e4m3fn, torch.float8_e5m2),
    ]
    dst_dtypes = [torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn]
    bias_scale_dtypes = [torch.float32]

    major_ab = [
        (TensorMajor.K, TensorMajor.K),
        (TensorMajor.K, TensorMajor.MN),
        (TensorMajor.MN, TensorMajor.MN),
        (TensorMajor.MN, TensorMajor.K),
    ]
    fixed_scale_layout = [(False, False), (True, False)]
    # tme_cache_hint = [(False, False)]
    tme_cache_hint = [(False, False), (False, True)]

    group_modes = [
        MoeGemmMode.NO_GROUP,
        MoeGemmMode.RAGGED_EXPERT_LAYOUT,
        MoeGemmMode.RAGGED,
        MoeGemmMode.MASKED,
        MoeGemmMode.K_CONTIG,
    ]
    quant_modes = [
        (TensorQuantMode.GROUP, TensorQuantMode.BLOCK),
        (TensorQuantMode.GROUP, TensorQuantMode.GROUP),
    ]
    quant_tiles = [128]

    PerfCfg = namedtuple(
        "PerfCfg",
        [
            "tile_blocks",
            "src_dtypes",
            "dst_dtype",
            "bias_scale_dtype",
            "major_ab",
            "fixed_scale_layout",
            "tme_cache_hint",
            "group_mode",
            "quant_modes",
            "quant_tile",
        ],
    )

    perf_configs = product(
        tile_blocks,
        src_dtypes,
        dst_dtypes,
        bias_scale_dtypes,
        major_ab,
        fixed_scale_layout,
        tme_cache_hint,
        group_modes,
        quant_modes,
        quant_tiles,
    )

    specs = []

    for conf_idx, cfg in enumerate(
        PerfCfg(*perf_config) for perf_config in perf_configs
    ):
        tile_blocks = cfg.tile_blocks
        src_dtypes = cfg.src_dtypes
        dst_dtype = cfg.dst_dtype
        bias_scale_dtype = cfg.bias_scale_dtype
        major_ab = cfg.major_ab
        fixed_scale_layout = cfg.fixed_scale_layout
        tme_cache_hint = cfg.tme_cache_hint
        group_mode = cfg.group_mode
        group_mode_value = group_mode.value
        quant_modes = cfg.quant_modes
        quant_tile = cfg.quant_tile

        tile_m, tile_n, tile_k_bytes, thread_per_block, nr_buffer = tile_blocks
        a_dtype, b_dtype = src_dtypes
        major_a, major_b = major_ab
        ta = major_a == TensorMajor.MN
        tb = major_b == TensorMajor.K
        a_quant_mode, b_quant_mode = quant_modes
        fsl_a, fsl_b = fixed_scale_layout
        tme_nc_a, tme_nc_b = tme_cache_hint

        enable_tme_split = thread_per_block != 128
        enable_persistence = thread_per_block != 128

        if dst_dtype == torch.float8_e4m3fn and group_mode_value > 0:
            continue
        if (ta and tb) and group_mode_value > 0:
            continue
        if group_mode == MoeGemmMode.NO_GROUP:
            if quant_modes != (TensorQuantMode.GROUP, TensorQuantMode.BLOCK):
                continue
            if dst_dtype != torch.float8_e4m3fn:
                continue

        # unsupport kernels
        if tile_n == 160 and group_mode == MoeGemmMode.RAGGED:
            continue

        if fsl_a is True and group_mode == MoeGemmMode.RAGGED:
            continue

        if group_mode == MoeGemmMode.K_CONTIG and not (ta and not tb):
            continue
        if (
            group_mode_value < MoeGemmMode.K_CONTIG.value
            and group_mode_value > 0
            and (ta and not tb)
        ):
            continue

        if group_mode == MoeGemmMode.K_CONTIG and quant_modes != (
            TensorQuantMode.GROUP,
            TensorQuantMode.GROUP,
        ):
            continue

        if (
            quant_modes == (TensorQuantMode.GROUP, TensorQuantMode.GROUP)
            and group_mode != MoeGemmMode.K_CONTIG
        ):
            continue

        if group_mode == MoeGemmMode.RAGGED_EXPERT_LAYOUT and quant_modes != (
            TensorQuantMode.GROUP,
            TensorQuantMode.BLOCK,
        ):
            continue
        if group_mode == MoeGemmMode.RAGGED_EXPERT_LAYOUT and (fsl_a or fsl_b):
            continue
        if group_mode != MoeGemmMode.RAGGED_EXPERT_LAYOUT and (
            (tile_m, tile_n, tile_k_bytes) == (256, 128, 128)
            or (tile_m, tile_n, tile_k_bytes) == (128, 128, 128)
        ):
            continue
        if group_mode == MoeGemmMode.RAGGED_EXPERT_LAYOUT and ta:
            continue
        if group_mode_value > MoeGemmMode.RAGGED_EXPERT_LAYOUT.value and major_ab == (
            TensorMajor.K,
            TensorMajor.MN,
        ):
            continue

        if dst_dtype == torch.float32 and not (ta and not tb):
            continue
        if (ta and not tb) and not dst_dtype == torch.float32 and group_mode_value > 0:
            continue
        if (
            quant_modes == (TensorQuantMode.GROUP, TensorQuantMode.GROUP)
            and nr_buffer > 2
        ):
            continue

        spec = GemmMubinSpec(
            asm_id=GemmMubinId(
                arch=arch,
                a_type=get_asm_dtype_from_torch_dtype(a_dtype),
                b_type=get_asm_dtype_from_torch_dtype(b_dtype),
                d_type=get_asm_dtype_from_torch_dtype(dst_dtype),
                dtype_bias_scale=get_asm_dtype_from_torch_dtype(bias_scale_dtype),
                group_mode=group_mode,
                quant_mode_a=a_quant_mode,
                quant_mode_b=b_quant_mode,
                quant_tile=quant_tile,
                kernel_block=GemmKernelBlock(
                    num_thread=thread_per_block,
                    tile_m=tile_m,
                    tile_n=tile_n,
                    tile_k=tile_k_bytes,
                    num_buffer=nr_buffer,
                    num_squad_m=tile_m // 128,
                    num_squad_n=tile_n // 128,
                ),
                major_a=major_a,
                major_b=major_b,
                tme_cache_hint_a=tme_nc_a,
                tme_cache_hint_b=tme_nc_b,
                fixed_scale_layout_a=fsl_a,
                fixed_scale_layout_b=fsl_b,
                enable_tme_split=enable_tme_split,
                enable_persistence=enable_persistence,
            ),
            kernel_name=f"pending_gemm_8bit_{conf_idx}",
        )
        specs.append(spec)
    return specs


def get_gemm_16bit_asm_specs():
    arch = MP31_ARCH

    tile_blocks = [
        (256, 256, 128, 512, 2),
        (128, 256, 128, 256, 4),
        (256, 128, 128, 256, 4),
        (384, 256, 128, 768, 2),
    ]

    data_dtypes = [
        (torch.float16, torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16, torch.float32),
        (torch.float16, torch.float16, torch.float32),
    ]
    bias_scale_dtypes = [torch.float32]

    major_ab = [
        (TensorMajor.K, TensorMajor.K),
        (TensorMajor.K, TensorMajor.MN),
        (TensorMajor.MN, TensorMajor.MN),
    ]
    tme_cache_hint = [(False, False), (False, True)]

    group_modes = [
        MoeGemmMode.RAGGED_EXPERT_LAYOUT,
        MoeGemmMode.RAGGED,
        MoeGemmMode.MASKED,
        MoeGemmMode.K_CONTIG,
    ]

    PerfCfg = namedtuple(
        "PerfCfg",
        [
            "tile_blocks",
            "data_dtypes",
            "bias_scale_dtype",
            "major_ab",
            "tme_cache_hint",
            "group_mode",
        ],
    )

    perf_configs = product(
        tile_blocks,
        data_dtypes,
        bias_scale_dtypes,
        major_ab,
        tme_cache_hint,
        group_modes,
    )

    specs = []

    for conf_idx, cfg in enumerate(
        PerfCfg(*perf_config) for perf_config in perf_configs
    ):
        tile_blocks = cfg.tile_blocks
        data_dtypes = cfg.data_dtypes
        bias_scale_dtype = cfg.bias_scale_dtype
        major_ab = cfg.major_ab
        tme_cache_hint = cfg.tme_cache_hint
        group_mode = cfg.group_mode

        tile_m, tile_n, tile_k_bytes, thread_per_block, nr_buffer = tile_blocks
        a_dtype, b_dtype, dst_dtype = data_dtypes
        major_a, major_b = major_ab
        ta = major_a == TensorMajor.MN
        tb = major_b == TensorMajor.K
        tme_nc_a, tme_nc_b = tme_cache_hint

        enable_tme_split = thread_per_block != 128
        enable_persistence = thread_per_block != 128

        is_384x256_block = (
            tile_m == 384
            and tile_n == 256
            and tile_k_bytes == 128
            and thread_per_block == 768
            and nr_buffer == 2
        )
        if is_384x256_block and not (
            group_mode == MoeGemmMode.K_CONTIG
            and a_dtype == torch.bfloat16
            and b_dtype == torch.bfloat16
            and dst_dtype == torch.float32
            and not tme_nc_a
            and not tme_nc_b
        ):
            continue

        if group_mode == MoeGemmMode.K_CONTIG and not (ta and not tb):
            continue
        if group_mode != MoeGemmMode.K_CONTIG and (ta and not tb):
            continue
        if dst_dtype == torch.float32 and group_mode != MoeGemmMode.K_CONTIG:
            continue
        k_contig_bf16_output = (
            a_dtype == torch.bfloat16
            and b_dtype == torch.bfloat16
            and dst_dtype == torch.bfloat16
        )
        if (
            group_mode == MoeGemmMode.K_CONTIG
            and dst_dtype != torch.float32
            and not k_contig_bf16_output
        ):
            continue

        if group_mode != MoeGemmMode.RAGGED_EXPERT_LAYOUT and (
            (tile_m, tile_n, tile_k_bytes) == (256, 128, 128)
            or (tile_m, tile_n, tile_k_bytes) == (128, 128, 128)
        ):
            continue
        if group_mode == MoeGemmMode.RAGGED_EXPERT_LAYOUT and ta:
            continue
        if group_mode != MoeGemmMode.RAGGED_EXPERT_LAYOUT and major_ab == (
            TensorMajor.K,
            TensorMajor.MN,
        ):
            continue

        spec = GemmMubinSpec(
            asm_id=GemmMubinId(
                arch=arch,
                a_type=get_asm_dtype_from_torch_dtype(a_dtype),
                b_type=get_asm_dtype_from_torch_dtype(b_dtype),
                d_type=get_asm_dtype_from_torch_dtype(dst_dtype),
                dtype_bias_scale=get_asm_dtype_from_torch_dtype(bias_scale_dtype),
                group_mode=group_mode,
                quant_mode_a=TensorQuantMode.NO_QUANT,
                quant_mode_b=TensorQuantMode.NO_QUANT,
                quant_tile=128,
                kernel_block=GemmKernelBlock(
                    num_thread=thread_per_block,
                    tile_m=tile_m,
                    tile_n=tile_n,
                    tile_k=tile_k_bytes,
                    num_buffer=nr_buffer,
                    num_squad_m=tile_m // 128,
                    num_squad_n=tile_n // 128,
                ),
                major_a=major_a,
                major_b=major_b,
                tme_cache_hint_a=tme_nc_a,
                tme_cache_hint_b=tme_nc_b,
                fixed_scale_layout_a=False,
                fixed_scale_layout_b=False,
                enable_tme_split=enable_tme_split,
                enable_persistence=enable_persistence,
            ),
            kernel_name=f"pending_gemm_16bit_{conf_idx}",
        )
        specs.append(spec)

    return specs


def get_gemm_4bit_asm_specs():
    arch = MP31_ARCH

    tile_blocks = [
        (256, 256, 128, 512, 2, True),
        (128, 256, 128, 256, 2, False),
    ]
    src_dtypes = [
        (
            get_asm_dtype_from_torch_dtype(torch.float8_e4m3fn),
            AsmDType.INT4.value,
        ),
        (
            get_asm_dtype_from_torch_dtype(torch.float8_e5m2),
            AsmDType.INT4.value,
        ),
    ]
    dst_dtypes = [
        get_asm_dtype_from_torch_dtype(torch.bfloat16),
        get_asm_dtype_from_torch_dtype(torch.float16),
    ]
    tme_cache_hint = [(False, False), (False, True)]
    group_modes = [MoeGemmMode.RAGGED, MoeGemmMode.MASKED]

    PerfCfg = namedtuple(
        "PerfCfg",
        [
            "tile_blocks",
            "src_dtypes",
            "dst_dtype",
            "bscale_dtype",
            "tme_cache_hint",
            "group_mode",
            "quant_tile",
            "mx_scale",
        ],
    )

    perf_configs = list(
        product(
            tile_blocks,
            src_dtypes,
            dst_dtypes,
            (get_asm_dtype_from_torch_dtype(torch.bfloat16),),
            tme_cache_hint,
            group_modes,
            (128,),
            (MxScaleMode.NONE,),
        )
    )
    perf_configs.extend(
        product(
            ((256, 256, 128, 512, 2, True),),
            (
                (
                    get_asm_dtype_from_torch_dtype(torch.float8_e4m3fn),
                    AsmDType.FP4_E2M1.value,
                ),
            ),
            (get_asm_dtype_from_torch_dtype(torch.bfloat16),),
            (AsmDType.FP8_E8M0.value,),
            tme_cache_hint,
            group_modes,
            (32,),
            (MxScaleMode.FP4_E8M0,),
        )
    )

    specs = []
    for conf_idx, cfg in enumerate(PerfCfg(*config) for config in perf_configs):
        tile_m, tile_n, tile_k_bytes, thread_per_block, nr_buffer, n_split = (
            cfg.tile_blocks
        )
        a_dtype, b_dtype = cfg.src_dtypes
        dst_dtype = cfg.dst_dtype
        tme_nc_a, tme_nc_b = cfg.tme_cache_hint
        uses_n_split = (
            n_split and tile_m == 256 and tile_n == 256 and thread_per_block == 512
        )
        num_squad_m = 1 if uses_n_split else tile_m // 128
        num_squad_n = 4 if uses_n_split else tile_n // 128

        spec = GemmMubinSpec(
            asm_id=GemmMubinId(
                arch=arch,
                a_type=a_dtype,
                b_type=b_dtype,
                d_type=dst_dtype,
                dtype_bias_scale=cfg.bscale_dtype,
                group_mode=cfg.group_mode,
                quant_mode_a=TensorQuantMode.CHANNEL,
                quant_mode_b=TensorQuantMode.GROUP,
                quant_tile=cfg.quant_tile,
                kernel_block=GemmKernelBlock(
                    num_thread=thread_per_block,
                    tile_m=tile_m,
                    tile_n=tile_n,
                    tile_k=tile_k_bytes,
                    num_buffer=nr_buffer,
                    num_squad_m=num_squad_m,
                    num_squad_n=num_squad_n,
                ),
                major_a=TensorMajor.K,
                major_b=TensorMajor.K,
                tme_cache_hint_a=tme_nc_a,
                tme_cache_hint_b=tme_nc_b,
                fixed_scale_layout_a=False,
                fixed_scale_layout_b=False,
                enable_tme_split=True,
                enable_persistence=True,
                b_pack_bits=4,
                mx_scale=cfg.mx_scale,
                n_split=uses_n_split,
            ),
            kernel_name=f"pending_gemm_4bit_{conf_idx}",
        )
        specs.append(spec)
    return specs


def get_gemm_asm_specs():
    specs_8bit = get_gemm_8bit_asm_specs()
    specs_16bit = get_gemm_16bit_asm_specs()
    specs_4bit = get_gemm_4bit_asm_specs()
    specs = specs_8bit + specs_16bit + specs_4bit

    return specs


def get_gemm_asm_kernel_config(specs: List[GemmMubinSpec]):
    asm_config = []

    for spec in specs:
        asm_id = spec.asm_id
        kernel_block = asm_id.kernel_block
        trans_a = asm_id.major_a == TensorMajor.MN
        trans_b = asm_id.major_b == TensorMajor.K

        mainloop_ldz = (
            asm_id.group_mode == MoeGemmMode.K_CONTIG and trans_a and not trans_b
        )
        scale_dual_buffer = (
            asm_id.group_mode == MoeGemmMode.K_CONTIG
            and asm_id.quant_mode_a == TensorQuantMode.GROUP
            and asm_id.quant_mode_b == TensorQuantMode.GROUP
        )
        quant_output = asm_id.d_type == "fp8_e4m3"

        asm_config.append(
            [
                "musa_tce_hgemm_multi_stage_musaasm.s",
                {
                    "trans_a": trans_a,
                    "trans_b": trans_b,
                    "thread_per_block": kernel_block.num_thread,
                    "a_dtype": asm_id.a_type,
                    "b_dtype": asm_id.b_type,
                    "bias_dtype": asm_id.d_type,
                    "c_dtype": asm_id.d_type,
                    "bscale_dtype": asm_id.dtype_bias_scale,
                    "tile_m": kernel_block.tile_m,
                    "tile_n": kernel_block.tile_n,
                    "tile_k_bytes": kernel_block.tile_k,
                    "nr_buffer": kernel_block.num_buffer,
                    "aqmode": asm_id.quant_mode_a.value,
                    "bqmode": asm_id.quant_mode_b.value,
                    "qtile": asm_id.quant_tile,
                    "fsla": asm_id.fixed_scale_layout_a,
                    "fslb": asm_id.fixed_scale_layout_b,
                    "quant_output": quant_output,
                    "gmode": asm_id.group_mode.value,
                    "tme_split": asm_id.enable_tme_split,
                    "persistence_mode": asm_id.enable_persistence,
                    "tme_lda_nc": asm_id.tme_cache_hint_a,
                    "tme_ldb_nc": asm_id.tme_cache_hint_b,
                    "mldz": mainloop_ldz,
                    "scale_dual_buffer": scale_dual_buffer,
                    "allow_scale_uncontig": False,
                    "mx_scale": asm_id.mx_scale.value,
                    "n_split": asm_id.n_split,
                },
                (asm_id.arch,),
                "musaasm",
                spec.kernel_name,
            ]
        )

    return asm_config


def get_mubin_gemm_kernel_map(specs: List[GemmMubinSpec]):
    rows = []
    kernel_by_hash = {}
    for spec in specs:
        asm_id_hash = get_gemm_mubin_id_hash(spec.asm_id)
        if asm_id_hash in kernel_by_hash:
            raise ValueError(
                f"Duplicate GEMM kernel hash {asm_id_hash}: "
                f"{kernel_by_hash[asm_id_hash]} and {spec.kernel_name}"
            )
        kernel_by_hash[asm_id_hash] = spec.kernel_name
        rows.append(
            {
                "kernel_name": spec.kernel_name,
                "dispatch_hash": asm_id_hash,
            }
        )
    return rows
