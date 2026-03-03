import tvm_ffi.cpp  # noqa: F401

from jit.attention.fmha import (
    gen_fmha_metadata_aot,
    gen_fmha_fwd_aot,
    gen_fmha_fwd_combine_aot,
)
from jit import env as jit_env

from jinja2 import Template
from pathlib import Path
import argparse
from typing import Optional

from itertools import product  # noqa: F401

import json  # noqa: F401
import hashlib  # noqa: F401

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


def compile_and_package_aot(
    output_dir: Path, build_dir: Path, project_root: Path, aot_level: int
) -> None:
    # Override JIT ENV
    jit_env.MATE_INCLUDE_DIR = project_root / "include"
    jit_env.MUTLASS_INCLUDE_DIR = project_root / "3rdparty" / "mutlass" / "include"
    jit_env.MATE_GEN_SRC_DIR = build_dir
    jit_env.MATE_AOT_DIR = output_dir
    jit_env.MATE_AOT_DIR.mkdir(parents=True, exist_ok=True)
    jit_env.MATE_GEN_SRC_DIR.mkdir(parents=True, exist_ok=True)

    # Write the AOT level to a file
    aot_level_file = jit_env.MATE_AOT_DIR / "aot-level.py"
    # Delete the file if it exists
    aot_level_file.unlink(missing_ok=True)
    with open(aot_level_file, "w") as f:
        f.write(f"{aot_level}\n")

    gen_fmha_metadata_aot()
    gen_fmha_fwd_combine_aot()
    if aot_level > 0:
        gen_fmha_fwd_aot()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ahead-of-Time (AOT) build all modules"
    )
    parser.add_argument("--out-dir", type=Path, help="Output directory")
    parser.add_argument("--build-dir", type=Path, help="Build directory")

    def validate_fmha_aot_level(value):
        ivalue = int(value)
        if ivalue not in [0, 1, 2]:
            raise argparse.ArgumentTypeError("FMHA AOT level must be one of: 0, 1, 2")
        return ivalue

    parser.add_argument(
        "--fmha-aot-level",
        type=validate_fmha_aot_level,
        help="FMHA AOT level",
        default=0,
    )

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]

    out_dir: Optional[Path] = None

    # Override with command line arguments
    if args.out_dir:
        out_dir = Path(args.out_dir)
    if args.build_dir:
        build_dir = Path(args.build_dir)

    compile_and_package_aot(out_dir, build_dir, project_root, args.fmha_aot_level)


if __name__ == "__main__":
    main()
