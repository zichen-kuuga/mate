import tvm_ffi.cpp

from jit.fmha_fwd import aot_config_options, kern, _get_kernel_config
from jit import env as jit_env

from jinja2 import Template
from pathlib import Path
import argparse
from typing import Optional

from itertools import product

import json
import hashlib

TVM_HEADER = """
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

"""

EXPORT_FUNC = Template("""
\n
TVM_FFI_DLL_EXPORT_TYPED_FUNC({{func_name}}, {{func_name}});
""")


def gen_fmha_aot():
    keys = list(aot_config_options.keys())
    values = list(aot_config_options.values())

    configs = list(product(*values))

    musa_instances = []

    for config_vals in configs:
        current_config = dict(zip(keys, config_vals))

        head_dim, head_dim_v = current_config["headdim"]

        if current_config["is_local"] and current_config["is_causal"]:
            continue

        (
            tile_m,
            tile_n,
            stages_k,
            stages_v,
            headdim_rounded,
            headdim_v_rounded,
            consumers_qk,
            consumers_pv,
        ) = _get_kernel_config(head_dim, head_dim_v, small_m=current_config["small_m"])

        render_config = {
            "has_cu_seqlens_q": current_config["has_cu_seqlens_q"],
            "has_cu_seqlens_k": current_config["has_cu_seqlens_k"],
            "has_seqused_q": current_config["has_seqused_q"],
            "has_seqused_k": current_config["has_seqused_k"],
            "paged_kv": current_config["paged_kv"],
            "has_softcap": current_config["has_softcap"],
            "has_learnable_sink": current_config["has_learnable_sink"],
            "is_local": current_config["is_local"],
            "is_causal": current_config["is_causal"],
            "is_packgqa": current_config["is_packgqa"],
            "head_ratio": current_config["head_ratio"],
            "element": current_config["element"],
            "use_lsu_kv": current_config["use_lsu_kv"],
            "tile_m": tile_m,
            "tile_n": tile_n,
            "stages_k": stages_k,
            "stages_v": stages_v,
            "head_dim_qk": headdim_rounded,
            "head_dim_vo": headdim_v_rounded,
            "consumers_qk": consumers_qk,
            "consumers_pv": consumers_pv,
            "is_even_headdim": headdim_v_rounded == head_dim_v,
        }

        uri = hashlib.sha256(
            json.dumps(render_config, sort_keys=True).encode()
        ).hexdigest()

        dispatch_name = f"fmha_fwd_{uri}"
        render_config["func_name"] = dispatch_name

        with open(jit_env.MATE_GEN_SRC_DIR / f"dispatch_fmha_{uri}.mu", "w") as f:
            f.write(
                TVM_HEADER
                + kern.render(render_config)
                + EXPORT_FUNC.render(render_config)
            )

        musa_instances.append(jit_env.MATE_GEN_SRC_DIR / f"dispatch_fmha_{uri}.mu")

    tvm_ffi.cpp.build(
        name="fmha_fwd_aot",
        musa_files=musa_instances,
        extra_include_paths=[
            jit_env.MATE_INCLUDE_DIR.as_posix(),
            jit_env.MUTLASS_INCLUDE_DIR.as_posix(),
        ],
        extra_ldflags=["-lmusa"],
        extra_musa_cflags=[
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


def compile_and_package_aot(
    output_dir: Path, build_dir: Path, project_root: Path
) -> None:
    # Override JIT ENV
    jit_env.MATE_INCLUDE_DIR = project_root / "include"
    jit_env.MUTLASS_INCLUDE_DIR = project_root / "3rdparty" / "mutlass" / "include"
    jit_env.MATE_GEN_SRC_DIR = build_dir
    jit_env.MATE_AOT_DIR = output_dir
    jit_env.MATE_AOT_DIR.mkdir(parents=True, exist_ok=True)
    jit_env.MATE_GEN_SRC_DIR.mkdir(parents=True, exist_ok=True)

    gen_fmha_aot()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ahead-of-Time (AOT) build all modules"
    )
    parser.add_argument("--out-dir", type=Path, help="Output directory")
    parser.add_argument("--build-dir", type=Path, help="Build directory")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]

    out_dir: Optional[Path] = None

    # Override with command line arguments
    if args.out_dir:
        out_dir = Path(args.out_dir)
    if args.build_dir:
        build_dir = Path(args.build_dir)

    compile_and_package_aot(out_dir, build_dir, project_root)


if __name__ == "__main__":
    main()
