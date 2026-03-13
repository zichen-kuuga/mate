from .fmha_get_metadata import (
    _fmha_get_metadata,  # noqa: F401
    gen_fmha_metadata_aot,
)
from .fmha_fwd import (
    _fmha_fwd,  # noqa: F401
    gen_fmha_fwd_aot,
)

from .fmha_combine import (
    _fmha_fwd_combine,  # noqa: F401
    gen_fmha_fwd_combine_aot,
)


def gen_fmha_aot():
    gen_fmha_metadata_aot()
    gen_fmha_fwd_combine_aot()
    gen_fmha_fwd_aot()


__all__ = [
    "_fmha_get_metadata",
    "_fmha_fwd",
    "_fmha_fwd_combine",
    "gen_fmha_aot",
]
