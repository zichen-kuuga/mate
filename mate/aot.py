import argparse
from contextlib import contextmanager
from pathlib import Path

import tvm_ffi.cpp  # noqa: F401

from mate.jit import build_jit_specs, copy_built_kernels, env as jit_env
from mate.jit.attention.fmha import gen_fmha_aot
from mate.jit.deep_gemm_attention import gen_deep_gemm_attention_aot
from mate.jit.gemm_ops import gen_gemm_ops_aot
from mate.jit.mla_ops import gen_mla_ops_aot
from mate.jit.moe_fused_gate import gen_moe_fused_gate_aot


def parse_bool(value: str) -> bool:
    lowered = value.lower()
    if lowered in {"1", "true"}:
        return True
    if lowered in {"0", "false"}:
        return False
    raise argparse.ArgumentTypeError("Boolean flag must be one of: true/false/1/0")


@contextmanager
def override_jit_env(
    *,
    include_dir: Path,
    csrc_dir: Path,
    mutlass_include_dir: Path,
    gen_src_dir: Path,
    jit_dir: Path,
    aot_dir: Path,
):
    previous = {
        "MATE_INCLUDE_DIR": jit_env.MATE_INCLUDE_DIR,
        "MATE_CSRC_DIR": jit_env.MATE_CSRC_DIR,
        "MATE_TEMPLATE_DIR": jit_env.MATE_TEMPLATE_DIR,
        "MUTLASS_INCLUDE_DIR": jit_env.MUTLASS_INCLUDE_DIR,
        "MATE_GEN_SRC_DIR": jit_env.MATE_GEN_SRC_DIR,
        "MATE_JIT_DIR": jit_env.MATE_JIT_DIR,
        "MATE_AOT_DIR": jit_env.MATE_AOT_DIR,
    }
    jit_env.MATE_INCLUDE_DIR = include_dir
    jit_env.MATE_CSRC_DIR = csrc_dir
    jit_env.MATE_TEMPLATE_DIR = csrc_dir / "templates"
    jit_env.MUTLASS_INCLUDE_DIR = mutlass_include_dir
    jit_env.MATE_GEN_SRC_DIR = gen_src_dir
    jit_env.MATE_JIT_DIR = jit_dir
    jit_env.MATE_AOT_DIR = aot_dir
    try:
        yield
    finally:
        for name, value in previous.items():
            setattr(jit_env, name, value)


def compile_and_package_aot(
    output_dir: Path,
    build_dir: Path,
    project_root: Path,
    *,
    fmha_metadata_aot_level: int = 0,
    fmha_combine_aot_level: int = 0,
    fmha_fwd_aot_level: int = 0,
    add_gemm: bool = True,
    add_deep_gemm_attention: bool = True,
    add_mla: bool = True,
    add_moe: bool = True,
    jobs: int | None = None,
    dry_run: bool = False,
):
    with override_jit_env(
        include_dir=project_root / "include",
        csrc_dir=project_root / "csrc",
        mutlass_include_dir=project_root / "3rdparty" / "mutlass" / "include",
        gen_src_dir=build_dir / "generated",
        jit_dir=build_dir / "cached_ops",
        aot_dir=output_dir,
    ):
        jit_env.MATE_GEN_SRC_DIR.mkdir(parents=True, exist_ok=True)
        jit_env.MATE_JIT_DIR.mkdir(parents=True, exist_ok=True)

        specs = gen_fmha_aot(
            metadata_level=fmha_metadata_aot_level,
            combine_level=fmha_combine_aot_level,
            fwd_level=fmha_fwd_aot_level,
        )
        if add_deep_gemm_attention:
            specs.extend(gen_deep_gemm_attention_aot())
        if add_moe:
            specs.extend(gen_moe_fused_gate_aot())
        if add_gemm:
            specs.extend(gen_gemm_ops_aot())
        if add_mla:
            specs.extend(gen_mla_ops_aot())

        if dry_run:
            return specs

        build_jit_specs(specs, jobs=jobs, verbose=True, skip_prebuilt=False)
        copy_built_kernels(specs, output_dir)
        return specs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ahead-of-Time (AOT) build JIT-managed MATE modules"
    )
    parser.add_argument("--out-dir", type=Path, help="Output directory")
    parser.add_argument("--build-dir", type=Path, help="Build directory")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only resolve the spec list without compiling",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Maximum parallel ninja jobs",
    )
    parser.add_argument(
        "--add-mla",
        type=parse_bool,
        default=True,
        help="Whether to include MLA kernels in the AOT build",
    )
    parser.add_argument(
        "--add-gemm",
        type=parse_bool,
        default=True,
        help="Whether to include gemm-family legacy kernels in the AOT build",
    )
    parser.add_argument(
        "--add-deep-gemm-attention",
        type=parse_bool,
        default=True,
        help="Whether to include deep_gemm attention kernels in the AOT build",
    )
    parser.add_argument(
        "--add-moe",
        type=parse_bool,
        default=True,
        help="Whether to include moe_fused_gate in the AOT build",
    )

    def validate_aot_level(value):
        ivalue = int(value)
        if ivalue not in [0, 1, 2]:
            raise argparse.ArgumentTypeError("AOT level must be one of: 0, 1, 2")
        return ivalue

    parser.add_argument(
        "--fmha-aot-level",
        type=validate_aot_level,
        help="FMHA AOT level for all kernels (metadata, fwd, combine). "
        "If set, overrides individual kernel levels.",
        default=None,
    )
    parser.add_argument(
        "--fmha-metadata-aot-level",
        type=validate_aot_level,
        help="FMHA metadata AOT level",
        default=1,
    )
    parser.add_argument(
        "--fmha-fwd-aot-level",
        type=validate_aot_level,
        help="FMHA FWD AOT level",
        default=1,
    )
    parser.add_argument(
        "--fmha-combine-aot-level",
        type=validate_aot_level,
        help="FMHA combine AOT level",
        default=1,
    )

    args = parser.parse_args()

    if args.fmha_aot_level is not None:
        args.fmha_metadata_aot_level = args.fmha_aot_level
        args.fmha_fwd_aot_level = args.fmha_aot_level
        args.fmha_combine_aot_level = args.fmha_aot_level

    project_root = Path(__file__).resolve().parents[1]
    output_dir = args.out_dir or (project_root / "aot-ops")
    build_dir = args.build_dir or (project_root / "build" / "aot")

    specs = compile_and_package_aot(
        output_dir=output_dir,
        build_dir=build_dir,
        project_root=project_root,
        fmha_metadata_aot_level=args.fmha_metadata_aot_level,
        fmha_combine_aot_level=args.fmha_combine_aot_level,
        fmha_fwd_aot_level=args.fmha_fwd_aot_level,
        add_gemm=args.add_gemm,
        add_deep_gemm_attention=args.add_deep_gemm_attention,
        add_mla=args.add_mla,
        add_moe=args.add_moe,
        jobs=args.jobs,
        dry_run=args.dry_run,
    )
    print(f"Resolved {len(specs)} JIT specs")
    if not args.dry_run:
        print(f"AOT kernels saved to: {output_dir}")


if __name__ == "__main__":
    main()
