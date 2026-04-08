from importlib import import_module

# Try to get version from installed package, fall back to build meta
try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("mate")
except Exception:
    try:
        from ._build_meta import __version__
    except Exception:
        __version__ = "unknown"

from . import jit as jit
from mate.api_logging import mate_api

_LAZY_SUBMODULES = {
    "aot",
    "api_logging",
    "deep_gemm",
    "flashinfer",
    "flashmla",
    "gemm",
    "mha_interface",
    "mla_interface",
    "testing",
    "version",
}

_LAZY_ATTR_MODULES = {
    "flash_attn_varlen_func": "mha_interface",
    "flash_attn_with_kvcache": "mha_interface",
    "get_scheduler_metadata": "mha_interface",
    "mla": "mla_interface",
    "get_mla_metadata": "flashmla",
    "flash_mla_with_kvcache": "flashmla",
    "moe_fused_gate": "moe_fused_gate",
}

__all__ = [
    "aot",
    "api_logging",
    "deep_gemm",
    "flash_attn_varlen_func",
    "flash_attn_with_kvcache",
    "flash_mla_with_kvcache",
    "flashinfer",
    "flashmla",
    "gemm",
    "get_mla_metadata",
    "get_scheduler_metadata",
    "jit",
    "mate_api",
    "mha_interface",
    "mla",
    "mla_interface",
    "moe_fused_gate",
    "testing",
    "version",
    "__version__",
]


def _load_relative_module(name):
    module = import_module(f".{name}", __name__)
    return module


def __getattr__(name):
    if name in _LAZY_SUBMODULES:
        module = _load_relative_module(name)
        globals()[name] = module
        return module
    if name in _LAZY_ATTR_MODULES:
        module = _load_relative_module(_LAZY_ATTR_MODULES[name])
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
