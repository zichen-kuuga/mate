import torch


dtype_torch2mutlass_map = {
    torch.float16: "mutlass::half_t",
    torch.bfloat16: "mutlass::bfloat16_t",
}


def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x
