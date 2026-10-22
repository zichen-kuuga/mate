from dataclasses import dataclass
import hashlib
import os
import re
import shutil

import torch


@dataclass(frozen=True)
class Arch:
    major: int
    minor: int


MP31_ARCH = Arch(major=3, minor=1)


def get_asm_dtype_from_torch_dtype(
    tensor_dtype: torch.dtype,
    pack_bits: int = 8,
) -> str:
    if pack_bits == 4:
        if tensor_dtype != torch.int8:
            raise ValueError("4-bit packed ASM dtype requires torch.int8 storage")
        return "int4"
    if pack_bits != 8:
        raise ValueError(f"pack_bits must be 4 or 8, got {pack_bits}")

    return {
        torch.float16: "half",
        torch.bfloat16: "bfloat16",
        torch.float32: "float",
        torch.float8_e4m3fn: "fp8_e4m3",
        torch.float8_e5m2: "fp8_e5m2",
        torch.int8: "int8",
    }[tensor_dtype]


def get_base_dir():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)

    return base_dir


def get_mate_root():
    return os.path.dirname(os.path.dirname(get_base_dir()))


def get_asm_render_dir():
    return os.path.join(get_mate_root(), "3rdparty", "asm_render")


ARTIFACT_DIR_NAME = "artifact"
FAMILY_SUBDIRS = ("asm", "mubin")
ALL_MODULES = {
    "gemm",
    "flash_attention",
    "flash_attention_bwd",
    "flash_mla",
    "sage_attention",
}

SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def get_family_name(module_name):
    if module_name not in ALL_MODULES:
        raise ValueError(f"Unknown module '{module_name}'")
    return module_name


def get_artifact_root(base_dir=None):
    return os.path.join(
        get_base_dir() if base_dir is None else base_dir, ARTIFACT_DIR_NAME
    )


def init_family_dirs(base_dir, module_name, remove_exist=False):
    family_dir = os.path.join(get_artifact_root(base_dir), get_family_name(module_name))
    if remove_exist and os.path.exists(family_dir):
        shutil.rmtree(family_dir)

    paths = {}
    for subdir in FAMILY_SUBDIRS:
        path = os.path.join(family_dir, subdir)
        init_directory(path)
        paths[subdir] = path
    return paths


def stable_provisional_name(module_name, index, conf):
    asm_src, render_config, accept_arch_list, asm_mode_str, original_name = conf
    seed = repr(
        (
            module_name,
            index,
            asm_src,
            render_config,
            accept_arch_list,
            asm_mode_str,
            original_name,
        )
    )
    return "asm_" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]


def parse_actual_kernel_symbol(asm_file):
    with open(asm_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    patterns = [
        re.compile(r"^\s*\.globl\s+([A-Za-z_][A-Za-z0-9_]*)\s*$"),
        re.compile(r"^\s*\.protected\s+([A-Za-z_][A-Za-z0-9_]*)\s*$"),
        re.compile(r"^\s*\.type\s+([A-Za-z_][A-Za-z0-9_]*),\s*@function\s*$"),
        re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*$"),
    ]
    for pattern in patterns:
        matches = []
        for line in lines:
            match = pattern.match(line)
            if match:
                matches.append(match.group(1))
        unique = sorted(set(matches))
        if len(unique) == 1:
            return unique[0]
        if len(unique) > 1:
            raise ValueError(f"Ambiguous kernel symbols in {asm_file}: {unique}")
    raise ValueError(f"No kernel symbol found in {asm_file}")


def validate_unique_actual_names(names):
    seen = set()
    for name in names:
        if not SYMBOL_RE.match(name):
            raise ValueError(f"Unsafe kernel symbol '{name}'")
        if name in seen:
            raise ValueError(f"Duplicate actual kernel symbol '{name}'")
        seen.add(name)


def init_directory(dir_path, remove_exist=False):
    if os.path.exists(dir_path):
        if remove_exist:
            shutil.rmtree(dir_path)
        else:
            return
    os.makedirs(dir_path)
