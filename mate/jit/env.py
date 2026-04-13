import importlib.util
import os
import pathlib
import re
from collections.abc import Sequence

import tvm_ffi.cpp.extension as tvm_ffi_ext
from packaging.version import InvalidVersion, Version

_package_root: pathlib.Path = pathlib.Path(__file__).resolve().parents[1]
_repo_root: pathlib.Path = _package_root.parent


def _load_build_meta_version() -> str | None:
    build_meta_path = _package_root / "_build_meta.py"
    if not build_meta_path.exists():
        return None

    spec = importlib.util.spec_from_file_location("mate._build_meta_runtime", build_meta_path)
    if spec is None or spec.loader is None:
        return None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    version = getattr(module, "__version__", None)
    return version if isinstance(version, str) and version else None


def _load_installed_package_version() -> str | None:
    try:
        from importlib.metadata import version as package_version

        resolved = package_version("mate")
        return resolved if resolved else None
    except Exception:
        return None


def _load_repo_version() -> str | None:
    version_file = _repo_root / "version.txt"
    if not version_file.exists():
        return None
    version = version_file.read_text().strip()
    return version if version else None


def _prefer_repo_tree() -> bool:
    return (_repo_root / ".git").exists()


def resolve_runtime_version_string() -> str:
    candidates = (
        (
            _load_repo_version(),
            _load_build_meta_version(),
            _load_installed_package_version(),
        )
        if _prefer_repo_tree()
        else (
            _load_build_meta_version(),
            _load_installed_package_version(),
            _load_repo_version(),
        )
    )

    for candidate in candidates:
        if not candidate:
            continue
        try:
            Version(candidate)
        except InvalidVersion:
            continue
        return candidate
    return "0.0.0"


def _resolve_mate_base_version(version_string: str | None = None) -> str:
    return Version(version_string or resolve_runtime_version_string()).base_version


def _normalize_musa_arch_list(arch_list: str) -> str:
    normalized = []
    for arch in arch_list.split():
        parts = arch.split(".")
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            raise ValueError(f"Invalid MUSA architecture: {arch}")
        major, minor = parts
        normalized.append(f"mp{major}{minor}")
    if not normalized:
        raise ValueError("No MUSA architectures resolved for JIT cache namespace")
    return "_".join(sorted(dict.fromkeys(normalized)))


def _stringify_musa_target_flags(target_flags: str | Sequence[str]) -> str:
    if isinstance(target_flags, str):
        return target_flags
    if isinstance(target_flags, Sequence):
        return " ".join(str(flag) for flag in target_flags)
    return str(target_flags)


def _parse_musa_target_flags(target_flags: str | Sequence[str]) -> str:
    target_flags = _stringify_musa_target_flags(target_flags)
    normalized = [f"mp{match}" for match in re.findall(r"--offload-arch=mp_(\d+)", target_flags)]
    if not normalized:
        raise ValueError(f"No MUSA architectures found in target flags: {target_flags}")
    return "_".join(sorted(dict.fromkeys(normalized)))


def resolve_musa_arch_key() -> str:
    arch_list = os.environ.get("TVM_FFI_MUSA_ARCH_LIST")
    if arch_list:
        return _normalize_musa_arch_list(arch_list)
    return _parse_musa_target_flags(tvm_ffi_ext._get_musa_target())


MATE_VERSION = Version(resolve_runtime_version_string())
MATE_BASE_VERSION = MATE_VERSION.base_version
MATE_MUSA_ARCH_KEY = resolve_musa_arch_key()

MATE_BASE_DIR: pathlib.Path = pathlib.Path(
    os.getenv("MATE_WORKSPACE_BASE", pathlib.Path.home().as_posix())
)

MATE_CACHE_DIR: pathlib.Path = MATE_BASE_DIR / ".cache" / "mate"


def _resolve_repo_or_packaged(repo_relative: str, packaged_relative: str) -> pathlib.Path:
    repo_path = _repo_root / repo_relative
    packaged_path = _package_root / "data" / packaged_relative
    if _prefer_repo_tree() and repo_path.exists():
        return repo_path
    if packaged_path.exists():
        return packaged_path
    return repo_path


def resolve_csrc_dir() -> pathlib.Path:
    return _resolve_repo_or_packaged("csrc", "csrc")

MATE_WORKSPACE_DIR: pathlib.Path = MATE_CACHE_DIR / MATE_BASE_VERSION / MATE_MUSA_ARCH_KEY
MATE_GEN_SRC_DIR: pathlib.Path = MATE_WORKSPACE_DIR / "generated"
MATE_JIT_DIR: pathlib.Path = MATE_WORKSPACE_DIR / "cached_ops"
MATE_DATA: pathlib.Path = _package_root / "data"
MATE_CSRC_DIR: pathlib.Path = resolve_csrc_dir()
MATE_TEMPLATE_DIR: pathlib.Path = MATE_CSRC_DIR / "templates"
MATE_INCLUDE_DIR: pathlib.Path = _resolve_repo_or_packaged("include", "include")
MUTLASS_INCLUDE_DIR: pathlib.Path = _resolve_repo_or_packaged("3rdparty/mutlass/include", "mutlass/include")
MUALG_INCLUDE_DIR: pathlib.Path = _resolve_repo_or_packaged("3rdparty/muAlg", "muAlg")
MUTHRUST_INCLUDE_DIR: pathlib.Path = _resolve_repo_or_packaged("3rdparty/muThrust", "muThrust")
MATE_AOT_DIR: pathlib.Path = MATE_DATA / "aot"


def disable_jit_enabled() -> bool:
    return os.environ.get("MATE_DISABLE_JIT", "0") == "1"
