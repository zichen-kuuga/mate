import math
import torch
from typing import Optional
from functools import lru_cache
from itertools import product

try:
    import tvm_ffi.cpp
    from tvm_ffi.module import Module
except ImportError:
    pass

from ... import env as jit_env
from .fmha_utils import fmha_template_env
from .fmha_utils import _get_fwd_kernel_config as _get_metadata_kernel_config
from ...utils import TVM_HEADER, EXPORT_FUNC


kern_metadata = fmha_template_env.get_template("metadata_kern.j2")


# AOT configs
FMHA_METADATA_AOT_SET = set()

aot_metadata_config_options = {
    "has_cu_seqlens_q": [False, True],
    "has_cu_seqlens_k": [False],
    "has_seqused_q": [False],
    "has_seqused_k": [True],
    "has_cu_seqlens_k_new": [False],
    "has_leftpad_k": [False],
    "is_causal": [True, False],
    "is_packgqa": [False, True],
    "head_ratio": [1, 2, 4, 5, 8, 12, 16],
    "sort": [True],
    "num_warps": list(range(1, 6)),  # batch 1 - 31 * 5
}


@lru_cache()
def _fmha_get_metadata_encode(config_tuple: tuple) -> str:
    config = dict(config_tuple)
    name_list = ["fmha_get_metadata"]
    head_ratio, num_warps = config["head_ratio"], config["num_warps"]
    name_list.append(f"{head_ratio}x{num_warps}")
    if config["has_cu_seqlens_q"]:
        mode_q = "ragged_q"
        name_list.append(mode_q)
    elif config["has_seqused_q"]:
        mode_q = "padded_q"
        name_list.append(mode_q)

    if config["has_cu_seqlens_k"]:
        mode_k = "ragged_k"
        name_list.append(mode_k)
    elif config["has_seqused_k"]:
        mode_k = "padded_k"
        name_list.append(mode_k)

    if config["is_causal"]:
        mode_causal = "causal"
        name_list.append(mode_causal)
    if config["is_packgqa"]:
        mode_packgqa = "packgqa"
        name_list.append(mode_packgqa)

    name = "_".join(name_list)

    return name


@jit_env.check_force_jit()
def _create_aot_metadata_set():
    keys = list(aot_metadata_config_options.keys())
    values = list(aot_metadata_config_options.values())
    configs = list(product(*values))

    for config_vals in configs:
        current_config = dict(zip(keys, config_vals))

        render_config = {
            "has_cu_seqlens_q": current_config["has_cu_seqlens_q"],
            "has_cu_seqlens_k": current_config["has_cu_seqlens_k"],
            "has_seqused_q": current_config["has_seqused_q"],
            "has_seqused_k": current_config["has_seqused_k"],
            "has_cu_seqlens_k_new": current_config["has_cu_seqlens_k_new"],
            "has_leftpad_k": current_config["has_leftpad_k"],
            "is_causal": current_config["is_causal"],
            "head_ratio": current_config["head_ratio"],
            "is_packgqa": current_config["is_packgqa"],
            "num_warps": current_config["num_warps"],
            "sort": current_config["sort"],
        }

        dispatch_name = _fmha_get_metadata_encode(tuple(render_config.items()))

        FMHA_METADATA_AOT_SET.add(dispatch_name)


_create_aot_metadata_set()


def _fmha_get_metadata(
    batch_size: int,
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    num_heads_q: int,
    num_heads_kv: int,
    headdim: int,
    headdim_v: Optional[int],
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    causal: bool = False,
    num_splits: int = 1,
    packgqa: Optional[bool] = None,
    mp_margin: int = 0,
) -> torch.Tensor:
    if cu_seqlens_q is not None:
        assert max_seqlen_q is not None

    if cu_seqlens_k is not None:
        assert cu_seqlens_k.shape == (batch_size + 1,), (
            "cu_seqlens_k must have shape (batch_size + 1,)"
        )
    if cu_seqlens_q is not None:
        assert cu_seqlens_q.shape == (batch_size + 1,), (
            "cu_seqlens_q must have shape (batch_size + 1,)"
        )

    assert seqused_q is None or seqused_q.shape == (batch_size,), (
        "seqused_q must have shape (batch_size,)"
    )
    assert seqused_k is None or seqused_k.shape == (batch_size,), (
        "seqused_k must have shape (batch_size,)"
    )

    for t in [cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k]:
        if t is not None:
            assert t.dtype == torch.int32, (
                "cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k must be int32"
            )
            assert t.stride(0) == 1, (
                "cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k must be contiguous"
            )

    assert all(
        t is None or t.is_musa
        for t in (
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
        )
    ), "inputs must be on MUSA device"

    assert num_heads_q % num_heads_kv == 0, (
        "num_heads_q must be divisible by num_heads_kv"
    )

    qhead_per_kvhead = num_heads_q // num_heads_kv

    # Metadata
    metadata = torch.empty((batch_size * 4), dtype=torch.int32, device="musa")
    (
        num_splits_dynamic,
        batch_table,
        num_m_blocks,
        num_nheads_in_l2,
    ) = (metadata[batch_size * i : batch_size * (i + 1)] for i in range(4))

    (
        tile_m,
        tile_n,
        stages_k,
        stages_v,
        headdim_rounded,
        headdim_v_rounded,
        consumers_qk,
        consumers_pv,
        enable_packgqa,
    ) = _get_metadata_kernel_config(
        max_seqlen_q,
        qhead_per_kvhead,
        headdim,
        headdim_v,
        packgqa,
    )

    packgqa = enable_packgqa if packgqa is None else packgqa

    constexpr_dict = {
        "has_cu_seqlens_q": cu_seqlens_q is not None,
        "has_cu_seqlens_k": cu_seqlens_k is not None,
        "has_seqused_q": seqused_q is not None,
        "has_seqused_k": seqused_k is not None,
        "has_cu_seqlens_k_new": False,
        "has_leftpad_k": False,
        "is_causal": causal,
        "is_packgqa": packgqa,
        "head_ratio": qhead_per_kvhead,
        "sort": True,
        "num_warps": math.ceil(batch_size / 31),
    }

    dispatch_name = _fmha_get_metadata_encode(tuple(constexpr_dict.items()))

    if dispatch_name in FMHA_METADATA_AOT_SET:
        # print("Getting metadata kernel in AOT set...", end="", flush=True)
        mod: Module = tvm_ffi.load_module(
            jit_env.MATE_AOT_DIR / "fmha_get_metadata_aot.so"
        )  # type: ignore[no-redef]
    else:
        constexpr_dict["func_name"] = dispatch_name
        # print("Compiling metadata kernel JIT...", end="", flush=True)
        mod = tvm_ffi.cpp.load_inline(
            name="fmha_get_metadata",
            cuda_sources=kern_metadata.render(constexpr_dict),
            functions=[dispatch_name],
            extra_include_paths=[
                jit_env.MATE_INCLUDE_DIR.as_posix(),
                jit_env.MATE_CSRC_DIR.as_posix(),
                jit_env.MUTLASS_INCLUDE_DIR.as_posix(),
            ],
            extra_ldflags=["-lmusa"],
            extra_cuda_cflags=[
                "-Od3",
                "-DNDEBUG",
                "-fno-strict-aliasing",
                "-fno-signed-zeros",
                "-mllvm",
                "-mtgpu-load-cluster-mutation=1",
                "-mllvm",
                "--num-dwords-of-load-in-mutation=64",
                # "-mllvm",
                # "--mtgpu-enable-extend-live-range=1",
                # "-mllvm",
                # "--mtgpu-extend-liverange-sl=1",
            ],
        )
        # print("Done.")

    fmha_metadata_impl = mod.get_function(dispatch_name)

    fmha_metadata_impl(
        batch_size,
        num_heads_q,
        num_heads_kv,
        headdim,
        headdim_v,
        max_seqlen_q,
        max_seqlen_k,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        num_splits_dynamic,
        batch_table,
        num_m_blocks,
        num_nheads_in_l2,
        num_splits,
        tile_m,
        tile_n,
        mp_margin,
    )
    return metadata


def gen_fmha_metadata_aot():
    keys = list(aot_metadata_config_options.keys())
    values = list(aot_metadata_config_options.values())

    configs = list(product(*values))

    musa_instances = []

    for config_vals in configs:
        current_config = dict(zip(keys, config_vals))

        render_config = current_config

        dispatch_name = _fmha_get_metadata_encode(tuple(render_config.items()))
        render_config["func_name"] = dispatch_name

        with open(jit_env.MATE_GEN_SRC_DIR / f"{dispatch_name}.mu", "w") as f:
            f.write(
                TVM_HEADER
                + kern_metadata.render(render_config)
                + EXPORT_FUNC.render(render_config)
            )

        musa_instances.append(jit_env.MATE_GEN_SRC_DIR / f"{dispatch_name}.mu")

    print(
        f"MATE AOT Building {len(musa_instances)} fmha_get_metadata...",
        end="",
        flush=True,
    )
    tvm_ffi.cpp.build(
        name="fmha_get_metadata_aot",
        cuda_files=musa_instances,
        extra_include_paths=[
            jit_env.MATE_INCLUDE_DIR.as_posix(),
            jit_env.MATE_CSRC_DIR.as_posix(),
            jit_env.MUTLASS_INCLUDE_DIR.as_posix(),
        ],
        extra_ldflags=["-lmusa"],
        extra_cuda_cflags=[
            "-Od3",
            "-DNDEBUG",
            "-fno-strict-aliasing",
            "-fno-signed-zeros",
            "-mllvm",
            "-mtgpu-load-cluster-mutation=1",
            "-mllvm",
            "--num-dwords-of-load-in-mutation=64",
            # "-mllvm",
            # "--mtgpu-enable-extend-live-range=1",
            # "-mllvm",
            # "--mtgpu-extend-liverange-sl=1",
        ],
        build_directory=jit_env.MATE_AOT_DIR.as_posix(),
    )
    print("Done.")
