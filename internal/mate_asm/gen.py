import shutil
import argparse
import os

ALL_MODULES = [
    "gemm",
    "flash_attention",
    "flash_attention_bwd",
    "flash_mla",
    "sage_attention",
]


def clean_directories():
    from mate_mubin_gen import get_base_dir
    from mate_mubin_gen.utils import get_artifact_root

    print("Cleaning directories...")
    artifact_dir = get_artifact_root(get_base_dir())
    if os.path.exists(artifact_dir):
        shutil.rmtree(artifact_dir)
        print(f"Removed directory: {artifact_dir}")
    else:
        print(f"Directory {artifact_dir} does not exist, skipping cleaning")
    print("Clean completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate and build MUSA ASM modules for various computational kernels"
    )
    parser.add_argument(
        "--module",
        type=str,
        required=False,
        default="all",
        help="Specify module(s) to build. Available options: gemm, flash_attention, "
        "flash_attention_bwd, flash_mla, sage_attention. "
        "Use 'all' to build all modules (default). For multiple modules, separate with commas. "
        "Example: --module gemm,flash_attention,flash_mla",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        default=False,
        help="Enable verbose output for detailed build process information (default: False)",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove generated artifact/ directory before starting build process",
    )
    args = parser.parse_args()

    # Clean directories if requested
    if args.clean:
        clean_directories()

    # Simplified module processing logic
    module_input = [m.strip() for m in args.module.split(",")]
    if "all" in module_input:
        modules = ALL_MODULES
    else:
        modules = [m for m in module_input if m in ALL_MODULES]
        # Warn about invalid modules
        for m in module_input:
            if m not in ALL_MODULES:
                print(f"Warning: Unknown module '{m}' will be skipped")
    modules = list(dict.fromkeys(modules))

    from mate_mubin_gen import gen_asm

    for module in modules:
        if args.verbose:
            print(f"Building module: {module}")
        arch = "mp31"
        gen_asm(module, arch, verbose=args.verbose)
