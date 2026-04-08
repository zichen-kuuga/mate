import os
import pathlib
import functools

from packaging.version import Version
# from version import __version__ as mate_version

MATE_VERSION = Version("0.1.0")


MATE_BASE_DIR: pathlib.Path = pathlib.Path(
    os.getenv("MATE_WORKSPACE_BASE", pathlib.Path.home().as_posix())
)

MATE_CACHE_DIR: pathlib.Path = MATE_BASE_DIR / ".cache" / "mate"

_package_root: pathlib.Path = pathlib.Path(__file__).resolve().parents[1]


def resolve_csrc_dir() -> pathlib.Path:
    packaged_csrc = _package_root / "data" / "csrc"
    if packaged_csrc.exists():
        return packaged_csrc
    return _package_root.parent / "csrc"

MATE_WORKSPACE_DIR: pathlib.Path = MATE_CACHE_DIR / MATE_VERSION.base_version
MATE_GEN_SRC_DIR: pathlib.Path = MATE_WORKSPACE_DIR / "generated"
MATE_JIT_DIR: pathlib.Path = MATE_WORKSPACE_DIR / "cached_ops"
MATE_DATA: pathlib.Path = _package_root / "data"
MATE_CSRC_DIR: pathlib.Path = resolve_csrc_dir()
MATE_TEMPLATE_DIR: pathlib.Path = MATE_CSRC_DIR / "templates"
MATE_INCLUDE_DIR: pathlib.Path = MATE_DATA / "include"
MUTLASS_INCLUDE_DIR: pathlib.Path = MATE_DATA / "mutlass" / "include"
MUALG_INCLUDE_DIR: pathlib.Path = MATE_DATA / "muAlg"
MUTHRUST_INCLUDE_DIR: pathlib.Path = MATE_DATA / "muThrust"
MATE_AOT_DIR: pathlib.Path = MATE_DATA / "aot"


def force_jit_enabled() -> bool:
    return os.environ.get("MATE_FORCE_JIT", "0") == "1"


def disable_jit_enabled() -> bool:
    return os.environ.get("MATE_DISABLE_JIT", "0") == "1"


def check_force_jit():
    """
    Decorator to check if JIT should be enforced.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if force_jit_enabled():
                return None
            else:
                return func(*args, **kwargs)

        return wrapper

    return decorator
