from importlib.metadata import version

import mate.gemm  # noqa: F401
from mate.fused_attn_interface import flash_attn_varlen_func, flash_attn_with_kvcache
from mate.mla_interface import mla

__all__ = [
    "flash_attn_varlen_func",
    "flash_attn_with_kvcache",
    "mla",
]

__version__ = version("mate")
