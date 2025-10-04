import torch
import torch_musa  # noqa: F401
import pytest

import mate
import mate.gemm
from mate.testing.utils import tensor_quantize_fp8


@pytest.mark.parametrize("batch", [1, 4, 8])
@pytest.mark.parametrize("m", [128, 256, 512, 1024])
@pytest.mark.parametrize("n", [256, 512, 1024, 2048])
@pytest.mark.parametrize("k", [128, 256, 512, 2048])
@pytest.mark.parametrize("a_fp8_type", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("b_fp8_type", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.half])
@pytest.mark.parametrize("use_graph", [True, False])
def test_bmm_fp8(batch, m, n, k, a_fp8_type, b_fp8_type, out_dtype, use_graph):
    a = torch.rand((batch, m, k), device="musa", dtype=torch.float)
    b = torch.rand((batch, n, k), device="musa", dtype=torch.float)

    d = torch.empty((batch, m, n), device="musa", dtype=out_dtype)

    fp8_a, scale_a = tensor_quantize_fp8(a, a_fp8_type)
    fp8_b, scale_b = tensor_quantize_fp8(b, b_fp8_type)

    if use_graph:
        g = torch.musa.MUSAGraph()

        # capture
        with torch.musa.graph(g):
            mate.gemm.bmm_fp8(
                fp8_a,
                fp8_b.transpose(-2, -1),
                scale_a,
                scale_b,
                out_dtype=out_dtype,
                out=d,
            )

        a.uniform_(0, 1)
        b.uniform_(0, 1)

        new_fp8_a, new_scale_a = tensor_quantize_fp8(a, a_fp8_type)
        new_fp8_b, new_scale_b = tensor_quantize_fp8(b, b_fp8_type)

        fp8_a.copy_(new_fp8_a)
        fp8_b.copy_(new_fp8_b)
        scale_a.copy_(new_scale_a)
        scale_b.copy_(new_scale_b)

        ref_d = (
            torch.bmm(fp8_a.float(), fp8_b.float().transpose(-2, -1))
            * scale_a
            * scale_b
        )

        g.replay()

    else:
        ref_d = (
            torch.bmm(fp8_a.float(), fp8_b.float().transpose(-2, -1))
            * scale_a
            * scale_b
        )
        mate.gemm.bmm_fp8(
            fp8_a, fp8_b.transpose(-2, -1), scale_a, scale_b, out_dtype=out_dtype, out=d
        )

    torch.testing.assert_close(d.float(), ref_d, rtol=5e-3, atol=5e-3)
