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
from ...utils import dtype_torch2mutlass_map, TVM_HEADER, EXPORT_FUNC


kern_fwd_combine = fmha_template_env.get_template("combine_kern.j2")


@lru_cache()
def _fmha_fwd_combine_encode(config_tuple: tuple) -> str:
    config = dict(config_tuple)

    name_list = ["fmha_fwd_combine"]
    if config["element"] == "mutlass::half_t":
        element = "f16"
    elif config["element"] == "mutlass::bfloat16_t":
        element = "bf16"
    else:
        raise ValueError(f"Unsupported element type: {config['element']}")
    name_list.append(element)

    tile_m, tile_n, max_splits = (
        config["tile_m"],
        config["tile_n"],
        config["max_splits"],
    )
    name_list.append(f"{tile_m}x{tile_n}x{max_splits}")

    if config["has_cu_seqlens_q"]:
        mode = "ragged_q"
        name_list.append(mode)
    elif config["has_seqused_q"]:
        mode = "padded_q"
        name_list.append(mode)

    name = "_".join(name_list)
    return name


@lru_cache
def _get_fwd_combine_kernel_config(tile_n: int, num_split: int):
    assert tile_n % 32 == 0, "tile_n must be multiple of 32"
    if tile_n % 128 == 0:
        tile_m = 8
    elif tile_n % 64 == 0:
        tile_m = 16
    else:
        tile_m = 32

    if tile_m >= 16:
        if num_split <= 16:
            max_splits = 16  # 16
    if num_split <= 32:
        max_splits = 32  # 32
    elif num_split <= 64:
        max_splits = 64  # 64
    elif num_split <= 128:
        max_splits = 128  # 128
    else:
        raise ValueError("num_split exceeds max supported splits 128")
        max_splits = 256  # 256

    return tile_m, max_splits


# AOT configs
FMHA_FWD_COMBINE_AOT_SET = set()

aot_fwd_combine_config_options = {
    "has_cu_seqlens_q": [False, True],
    "has_seqused_q": [False],
    "element": [dtype_torch2mutlass_map[x] for x in [torch.bfloat16]],
    "tile_n": [64],
    "num_split": [16, 32, 64, 128],
}


@jit_env.check_force_jit()
def _create_aot_fwd_combine_set():
    keys = list(aot_fwd_combine_config_options.keys())
    values = list(aot_fwd_combine_config_options.values())
    configs = list(product(*values))

    for config_vals in configs:
        current_config = dict(zip(keys, config_vals))

        tile_m, max_splits = _get_fwd_combine_kernel_config(
            current_config["tile_n"], current_config["num_split"]
        )
        current_config.pop("num_split")
        current_config.update(
            {
                "tile_m": tile_m,
                "max_splits": max_splits,
            }
        )

        dispatch_name = _fmha_fwd_combine_encode(tuple(current_config.items()))

        FMHA_FWD_COMBINE_AOT_SET.add(dispatch_name)


_create_aot_fwd_combine_set()


def _fmha_fwd_combine(
    out: torch.Tensor,
    lse: torch.Tensor,
    out_accum: torch.Tensor,
    lse_accum: torch.Tensor,
    tile_n: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    num_split: int = 0,
    metadata: Optional[torch.Tensor] = None,
) -> None:
    # If metadata not provided, No need to combine as no split happens.
    if metadata is None:
        return

    if cu_seqlens_q is None:
        batch_size = out_accum.shape[0]
    else:
        assert max_seqlen_q is not None
        batch_size = cu_seqlens_q.shape[0] - 1

    assert metadata.shape[0] >= batch_size * 4, "metadata buffer is too small"
    (
        num_splits_dynamic,
        batch_table,
        num_m_blocks,
        num_nheads_in_l2,
    ) = (metadata[batch_size * i : batch_size * (i + 1)] for i in range(4))

    tile_m, max_splits = _get_fwd_combine_kernel_config(tile_n, num_split=num_split)

    constexpr_dict = {
        "has_cu_seqlens_q": cu_seqlens_q is not None,
        "has_seqused_q": seqused_q is not None,
        "element": dtype_torch2mutlass_map[out.dtype],
        "tile_m": tile_m,
        "tile_n": tile_n,
        "max_splits": max_splits,
    }

    dispatch_name = _fmha_fwd_combine_encode(tuple(constexpr_dict.items()))

    if dispatch_name in FMHA_FWD_COMBINE_AOT_SET:
        # print("Getting combine kernel from AOT set...", end="", flush=True)
        mod: Module = tvm_ffi.load_module(
            jit_env.MATE_AOT_DIR / "fmha_fwd_combine_aot.so"
        )  # type: ignore[no-redef]
    else:
        constexpr_dict["func_name"] = dispatch_name
        # print("Compiling combine kernel JIT...", end="", flush=True)
        mod = tvm_ffi.cpp.load_inline(
            name="fmha_fwd_combine",
            cuda_sources=kern_fwd_combine.render(constexpr_dict),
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

    fmha_fwd_combine_impl = mod.get_function(dispatch_name)

    fmha_fwd_combine_impl(
        cu_seqlens_q,
        seqused_q,
        max_seqlen_q,
        out,
        lse,
        out_accum,
        lse_accum,
        num_splits_dynamic,
        batch_table,
        num_split,
    )


def gen_fmha_fwd_combine_aot():
    keys = list(aot_fwd_combine_config_options.keys())
    values = list(aot_fwd_combine_config_options.values())

    configs = list(product(*values))

    musa_instances = []
    musa_set = set()

    for config_vals in configs:
        current_config = dict(zip(keys, config_vals))
        render_config = current_config
        tile_n, num_split = current_config["tile_n"], current_config["num_split"]
        tile_m, max_splits = _get_fwd_combine_kernel_config(tile_n, num_split)
        render_config.update(
            {
                "tile_m": tile_m,
                "max_splits": max_splits,
            }
        )
        render_config.pop("num_split")

        dispatch_name = _fmha_fwd_combine_encode(tuple(render_config.items()))
        render_config["func_name"] = dispatch_name
        if dispatch_name not in musa_set:
            musa_set.add(dispatch_name)
        else:
            continue

        with open(jit_env.MATE_GEN_SRC_DIR / f"{dispatch_name}.mu", "w") as f:
            f.write(
                TVM_HEADER
                + kern_fwd_combine.render(render_config)
                + EXPORT_FUNC.render(render_config)
            )

        musa_instances.append(jit_env.MATE_GEN_SRC_DIR / f"{dispatch_name}.mu")
    print(
        f"MATE AOT Building {len(musa_instances)} fmha_fwd_combine...",
        end="",
        flush=True,
    )
    tvm_ffi.cpp.build(
        name="fmha_fwd_combine_aot",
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
