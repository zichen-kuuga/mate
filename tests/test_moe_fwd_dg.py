import pytest
import torch

from mate.testing import supported_musa_compute_capability
from moe_fwd import (
    DG_ATOL,
    DG_RTOL,
    MoeConfig,
    _pack_routed_tokens_for_dg,
    _unpack_routed_tokens_from_dg,
    build_inputs,
    deepgemm_sparse_moe,
    reference_sparse_moe,
)


@supported_musa_compute_capability([31])
@pytest.mark.parametrize("alignment_m", [128, 256])
def test_pack_routed_tokens_for_dg(alignment_m: int) -> None:
    counts = [3, 129, 0, 17]
    expert_ids = torch.cat(
        [
            torch.full((count,), expert, dtype=torch.int64)
            for expert, count in enumerate(counts)
        ]
    )
    generator = torch.Generator().manual_seed(7)
    permutation = torch.randperm(expert_ids.numel(), generator=generator)
    expert_ids = expert_ids.index_select(0, permutation).musa()
    inputs = torch.arange(
        expert_ids.numel() * 4, dtype=torch.bfloat16, device="musa"
    ).view(-1, 4)

    routing = _pack_routed_tokens_for_dg(
        inputs,
        expert_ids,
        num_experts=len(counts),
        alignment_m=alignment_m,
    )

    restored = _unpack_routed_tokens_from_dg(routing.packed_inputs, routing)
    torch.testing.assert_close(restored, inputs, rtol=0, atol=0)
    for expert, count in enumerate(counts):
        rows = torch.nonzero(routing.m_indices == expert, as_tuple=False).squeeze(-1)
        assert rows.numel() == count
        if count == 0:
            continue
        first = int(rows[0].item())
        assert first % alignment_m == 0
        torch.testing.assert_close(
            rows,
            torch.arange(first, first + count, device="musa", dtype=rows.dtype),
            rtol=0,
            atol=0,
        )


@supported_musa_compute_capability([31])
@pytest.mark.parametrize(
    "alignment_m,dim,inter_dim,has_shared,use_shared_ln",
    [
        (128, 320, 640, False, False),
        (128, 336, 672, True, True),
        (256, 320, 640, True, False),
        (256, 336, 672, False, False),
    ],
)
def test_moe_forward_dg_matches_bf16_reference(
    alignment_m: int,
    dim: int,
    inter_dim: int,
    has_shared: bool,
    use_shared_ln: bool,
) -> None:
    cfg = MoeConfig(
        tokens=3,
        top_k=2,
        num_experts=5,
        has_shared=has_shared,
        dim=dim,
        inter_dim=inter_dim,
        dtype="bf16",
        quant="none",
        use_shared_ln=use_shared_ln,
        batch_size=6,
        implementation="deepgemm",
        alignment_m=alignment_m,
    )
    bundle = build_inputs(cfg, torch.device("musa:0"))

    expected = reference_sparse_moe(bundle)
    actual = deepgemm_sparse_moe(bundle)

    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=DG_RTOL, atol=DG_ATOL)
