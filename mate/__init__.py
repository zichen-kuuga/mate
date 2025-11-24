from importlib.metadata import version

import mate.gemm  # noqa: F401
import mate.deep_gemm  # noqa: F401
from mate.fused_attn_interface import flash_attn_varlen_func, flash_attn_with_kvcache
from mate.mla_interface import mla, get_mla_metadata

__all__ = [
    "flash_attn_varlen_func",
    "flash_attn_with_kvcache",
    "mla",
    "get_mla_metadata",
]

__version__ = version("mate")
