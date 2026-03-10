import torch
from typing import Optional
_num_sms: Optional[int] = None

def get_num_sms() -> int:
    """Return the effective SM count for kernel dispatch.

    Returns the value set by set_num_sms() if called,
    otherwise returns the physical SM count of the current device.
    """
    if _num_sms is not None:
        return _num_sms
    return torch.musa.get_device_properties(
        torch.musa.current_device()
    ).multi_processor_count


def set_num_sms(num: Optional[int]) -> None:
    """Limit the maximum SM count available to kernel dispatch.

    Pass None to reset to device default.

    NOTE: Currently a stub. To take effect requires plumbing through
    to the C++ kernel launch layer. Tracked as a follow-up task.
    """
    global _num_sms
    assert num is None or (isinstance(num, int) and num > 0), \
        f"num_sms must be a positive int or None, got {num}"
    _num_sms = num


_tc_util: float = 1.0


def get_tc_util() -> float:
    """Return the tensor-core utilization ratio used by heuristics.

    mate kernels do not consume it internally.
    """
    return _tc_util


def set_tc_util(ratio: float) -> None:
    """Set the tensor-core utilization ratio used by heuristics.

    get_tc_util(). Has no effect on kernel dispatch on MUSA.
    """
    global _tc_util
    assert 0.0 < ratio <= 1.0, f"tc_util ratio must be in (0, 1], got {ratio}"
    _tc_util = ratio


def get_mk_alignment_for_contiguous_layout() -> int:
    """Return the M-axis alignment requirement for contiguous grouped GEMM.

    Each expert segment in a contiguous-layout grouped GEMM must have its 
    token count padded to a multiple of this value before being passed to
    m_grouped_{fp8,bf16}_gemm_nt_contiguous.

    Returns 256, matching the BlockM tile size used by MP31 kernels.
    """
    return 256



def get_col_major_tma_aligned_tensor(x: torch.Tensor) -> torch.Tensor:
    """Return a column-major, TMA-aligned view of a scale tensor.

    This function returns a contiguous copy of x without reordering data.

    Callers porting DeepGEMM code should call this on the LHS FP32 scale
    tensor (shape [m, ceil(k/128)]) before packaging it as a (fp8, scale)
    tuple — the call is a no-op here but keeps the call-site portable.
    """
    return x.contiguous()

get_mn_major_tma_aligned_tensor = get_col_major_tma_aligned_tensor