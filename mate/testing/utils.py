import torch
import einops

from typing import Optional, Literal


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def align(x: int, y: int) -> int:
    return ceil_div(x, y) * y


def per_token_cast_to_fp8(x: torch.Tensor, dtype):
    """
    Import from DeepGEMM
    """

    assert x.dim() == 2 and x.size(1) % 128 == 0
    m, n = x.shape
    x_view = x.view(m, -1, 128)
    x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
    sf = x_amax / 448.0

    return (x_view * (1.0 / sf.unsqueeze(2))).to(dtype).view(m, n), sf


def per_block_cast_to_fp8(x: torch.Tensor, dtype):
    """
    Import from DeepGEMM
    """

    assert x.dim() == 2
    m, n = x.shape
    x_padded = torch.zeros(
        (align(m, 128), align(n, 128)), dtype=x.dtype, device=x.device
    )
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, 128, x_padded.size(1) // 128, 128)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    x_scaled = (x_view * (1.0 / sf)).to(dtype)

    return x_scaled.view_as(x_padded)[:m, :n].contiguous(), sf.view(
        x_view.size(0), x_view.size(2)
    )


def tensor_quantize_fp8(x: torch.Tensor, scale_type=None):
    if scale_type is None:
        scale_type = torch.float8_e4m3fn

    finfo = torch.finfo(scale_type)
    x_min, x_max = x.aminmax()

    amax = torch.max(x_min.abs(), x_max.abs()).clamp(min=1e-8)
    scale = finfo.max / amax

    x_scale_sat = (x * scale).clamp(min=finfo.min, max=finfo.max)

    return x_scale_sat.to(scale_type), scale.float().reciprocal()


def group_quantize_fp8(x, scale_shape, tile_shape, out_dtype=None, scale_major=None):
    if out_dtype is None:
        out_dtype = torch.float8_e4m3fn

    if scale_major is None:
        scale_major = "K"

    ndim = x.ndim
    assert ndim in [2, 3], f"x.ndim must be 2 or 3, but got {ndim}"
    assert ndim == len(scale_shape) == len(tile_shape)

    fp8_info = torch.finfo(out_dtype)
    fp8_amax = torch.tensor(fp8_info.max, device=x.device, dtype=torch.float32)

    # 2. Tiling and Scale Calculation
    if ndim == 2:
        s0, s1 = scale_shape
        t0, t1 = tile_shape
        if scale_major == "K":
            # Tile x and find the max absolute value in each tile
            x_tiled = einops.rearrange(
                x, "(s0 t0) (s1 t1) -> s0 s1 t0 t1", s0=s0, s1=s1
            )
            abs_max = einops.reduce(x_tiled.abs(), "s0 s1 t0 t1 -> s0 s1", "max").clamp(
                1e-4
            )
            x_scale = abs_max / fp8_amax
            x_scale = torch.pow(2.0, torch.ceil(torch.log2(x_scale.abs())))

            # Broadcast scales back to the original tensor shape
            scales_repeated = einops.repeat(
                x_scale, "s0 s1 -> (s0 t0) (s1 t1)", t0=t0, t1=t1
            )
        else:
            # Handle column-major tiling
            x_tiled = einops.rearrange(
                x, "(s1 t0) (s0 t1) -> s0 s1 t0 t1", s0=s0, s1=s1
            )
            abs_max = einops.reduce(x_tiled.abs(), "s0 s1 t0 t1 -> s0 s1", "max").clamp(
                1e-4
            )
            x_scale = abs_max / fp8_amax
            x_scale = torch.pow(2.0, torch.ceil(torch.log2(x_scale.abs())))

            # Permute scale axes before repeating to match layout
            scales_permuted = einops.rearrange(x_scale, "s0 s1 -> s1 s0")
            scales_repeated = einops.repeat(
                scales_permuted, "s1 s0 -> (s1 t0) (s0 t1)", t0=t0, t1=t1
            )

    elif ndim == 3:
        s0, s1, s2 = scale_shape
        t0, t1, t2 = tile_shape
        if scale_major == "K":
            # Tile x and find the max absolute value in each tile
            x_tiled = einops.rearrange(
                x, "(s0 t0) (s1 t1) (s2 t2) -> s0 s1 s2 t0 t1 t2", s0=s0, s1=s1, s2=s2
            )
            abs_max = einops.reduce(
                x_tiled.abs(), "s0 s1 s2 t0 t1 t2 -> s0 s1 s2", "max"
            ).clamp(1e-4)
            x_scale = abs_max / fp8_amax
            x_scale = torch.pow(2.0, torch.ceil(torch.log2(x_scale.abs())))

            # Broadcast scales back to the original tensor shape
            scales_repeated = einops.repeat(
                x_scale, "s0 s1 s2 -> (s0 t0) (s1 t1) (s2 t2)", t0=t0, t1=t1, t2=t2
            )
        else:
            # Handle layout where the last two axes are swapped
            x_tiled = einops.rearrange(
                x, "(s0 t0) (s2 t1) (s1 t2) -> s0 s1 s2 t0 t1 t2", s0=s0, s1=s1, s2=s2
            )
            abs_max = einops.reduce(
                x_tiled.abs(), "s0 s1 s2 t0 t1 t2 -> s0 s1 s2", "max"
            ).clamp(1e-4)
            x_scale = abs_max / fp8_amax
            x_scale = torch.pow(2.0, torch.ceil(torch.log2(x_scale.abs())))

            # Permute scale axes before repeating to match layout
            scales_permuted = einops.rearrange(x_scale, "s0 s1 s2 -> s0 s2 s1")
            scales_repeated = einops.repeat(
                scales_permuted,
                "s0 s2 s1 -> (s0 t0) (s2 t1) (s1 t2)",
                t0=t0,
                t1=t1,
                t2=t2,
            )

    # 3. Final Quantization
    # Divide the original tensor by the broadcasted scales
    x_fp32 = x / (scales_repeated + 1e-8)

    # Convert the result to the target FP8 format
    x_fp8 = x_fp32.to(out_dtype)

    return x_fp8, x_scale


def group_dequantize_fp8(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    scale_major: Optional[Literal["MN", "K"]] = None,
):
    if scale_major is None:
        scale_major = "K"

    ndim = x.ndim

    assert ndim in [2, 3], f"ndim of input tensor must be 2 or 3, got {ndim}"
    assert x.ndim == x_scale.ndim, (
        f"ndim of input tensor must be equal to ndim of scale tensor, got {x.ndim} and {x_scale.ndim}"
    )

    if ndim == 2:
        if scale_major == "K":
            # m k
            s0, s1 = x_scale.shape
        else:
            # k m
            s1, s0 = x_scale.shape

        x = einops.rearrange(
            x.to(torch.float32), "(s0 t0) (s1 t1) -> s0 s1 t0 t1", s0=s0, s1=s1
        )

        if scale_major == "K":
            x_scale = einops.rearrange(x_scale, "s0 s1 -> s0 s1 1 1")
        else:
            x_scale = einops.rearrange(x_scale, "s0 s1 -> s1 s0 1 1")

        out = einops.rearrange(x * x_scale, "s0 s1 t0 t1 -> (s0 t0) (s1 t1)")

    elif ndim == 3:
        if scale_major == "K":
            s0, s1, s2 = x_scale.shape
        else:
            s0, s2, s1 = x_scale.shape
        x = einops.rearrange(
            x.to(torch.float32),
            "(s0 t0) (s1 t1) (s2 t2)-> s0 s1 s2 t0 t1 t2",
            s0=s0,
            s1=s1,
            s2=s2,
        )
        if scale_major == "K":
            x_scale = einops.rearrange(x_scale, "s0 s1 s2 -> s0 s1 s2 1 1 1")
        else:
            x_scale = einops.rearrange(x_scale, "s0 s1 s2 -> s0 s2 s1 1 1 1")
        out = einops.rearrange(
            x * x_scale, "s0 s1 s2 t0 t1 t2 -> (s0 t0) (s1 t1) (s2 t2)"
        )

    return out


def _test():
    quant_tile = 128
    dim0 = 2048
    dim1 = 1024
    # dim2 = 512

    x = torch.rand((dim0, dim1))
    x_fp8, x_scale = group_quantize_fp8(x, (quant_tile, quant_tile))

    assert x_fp8.ndim == 2
    assert x_fp8.shape[0] == dim0
    assert x_fp8.shape[1] == dim1

    assert x_scale.ndim == 2
    assert x_scale.shape[0] == torch.ceil(torch.tensor(dim0 / quant_tile))
    assert x_scale.shape[1] == torch.ceil(torch.tensor(dim1 / quant_tile))

    print("group_quantize_fp8 2D example done!")


if __name__ == "__main__":
    _test()
