# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_musa  # noqa: F401
from mate import flash_attn_varlen_func


def attention_ref(
    q,
    k,
    v,
    query_padding_mask=None,
    key_padding_mask=None,
    attn_bias=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite window size
    softcap=0.0,
    upcast=True,
    reorder_ops=False,
    key_leftpad=None,
):
    """
    Arguments:
        q: (batch_size, seqlen_q, nheads, head_dim)
        k: (batch_size, seqlen_k, nheads_k, head_dim)
        v: (batch_size, seqlen_k, nheads_k, head_dim)
        query_padding_mask: (batch_size, seqlen_q)
        key_padding_mask: (batch_size, seqlen_k)
        attn_bias: broadcastable to (batch_size, nheads, seqlen_q, seqlen_k)
        dropout_p: float
        dropout_mask: (batch_size, nheads, seqlen_q, seqlen_k)
        causal: whether to apply causal masking
        window_size: (int, int), left and right window size
        upcast: whether to cast all inputs to fp32, do all computation in fp32, then cast
            output back to fp16/bf16.
        reorder_ops: whether to change the order of operations (scaling k instead of scaling q, etc.)
            without changing the math. This is to estimate the numerical error from operation
            reordering.
    Output:
        output: (batch_size, seqlen_q, nheads, head_dim)
        attention: (batch_size, nheads, seqlen_q, seqlen_k), softmax after dropout
    """
    if causal:
        window_size = (window_size[0], 0)
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    k = repeat(k, "b s h d -> b s (h g) d", g=q.shape[2] // k.shape[2])
    v = repeat(v, "b s h d -> b s (h g) d", g=q.shape[2] // v.shape[2])
    d = q.shape[-1]
    if not reorder_ops:
        scores = torch.einsum("bthd,bshd->bhts", q / math.sqrt(d), k)
    else:
        scores = torch.einsum("bthd,bshd->bhts", q, k / math.sqrt(d))
    if softcap > 0:
        scores = scores / softcap
        scores = scores.tanh()
        scores = scores * softcap
    if key_padding_mask is not None:
        scores.masked_fill_(rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf"))
    if window_size[0] >= 0 or window_size[1] >= 0:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            query_padding_mask,
            key_padding_mask,
            q.device,
            key_leftpad=key_leftpad,
        )
        scores.masked_fill_(local_mask, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias
    attention = torch.softmax(scores, dim=-1).to(v.dtype)
    # Some rows might be completely masked out so we fill them with zero instead of NaN
    if window_size[0] >= 0 or window_size[1] >= 0:
        attention = attention.masked_fill(torch.all(local_mask, dim=-1, keepdim=True), 0.0)
    # We want to mask here so that the attention matrix doesn't have any NaNs
    # Otherwise we'll get NaN in dV
    if query_padding_mask is not None:
        attention = attention.masked_fill(rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0)
    dropout_scaling = 1.0 / (1 - dropout_p)
    # attention_drop = attention.masked_fill(~dropout_mask, 0.0) * dropout_scaling
    # output = torch.einsum('bhts,bshd->bthd', attention_drop , v)
    if dropout_mask is not None:
        attention_drop = attention.masked_fill(~dropout_mask, 0.0)
    else:
        attention_drop = attention
    output = torch.einsum("bhts,bshd->bthd", attention_drop, v * dropout_scaling)
    if query_padding_mask is not None:
        output.masked_fill_(rearrange(~query_padding_mask, "b s -> b s 1 1"), 0.0)
    return output.to(dtype=dtype_og), attention.to(dtype=dtype_og)

@pytest.mark.parametrize("seq_lens", [[(1024, 1024), (523, 523), (4063, 4063)]])
@pytest.mark.parametrize("num_heads", [(4, 4), (8, 2), (16, 2), (16, 1)])
@pytest.mark.parametrize("head_size", [(128, 128), (192, 128)])
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("is_causal", [False])
@pytest.mark.parametrize("batch", [8])
@pytest.mark.parametrize("is_varlen", [True, False])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 147),
        (113, 203),
        (128, 217),
        (113, 211),
        (108, 256),
        (256, 512),
        (512, 256),
        (1024, 1024),
        (1023, 1024),
        (1024, 1023),
        (2048, 2048),
    ],
)
@torch.inference_mode()
def test_varlen_with_paged_kv(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: tuple[int, int],
    dtype: torch.dtype,
    is_causal: bool,
    batch: int,
    is_varlen: bool,
    seqlen_q, seqlen_k,
) -> None:
    torch.set_default_device("musa")
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    head_size_qk = head_size[0]
    head_size_v = head_size[1]
    scale = head_size_qk**-0.5

    if not is_varlen:
        query = torch.randn(
            batch, max_query_len, num_query_heads, head_size_qk, dtype=dtype
        )
        key_cache = (
            torch.randn(batch, max_kv_len, num_kv_heads, head_size_qk, dtype=dtype) / 10
        )
        value_cache = (
            torch.randn(batch, max_kv_len, num_kv_heads, head_size_v, dtype=dtype) / 10
        )
    else:
        query = torch.randn(
            (batch, seqlen_q, num_query_heads, head_size_qk), dtype=dtype
        )
        key_cache = (
            torch.randn((batch, seqlen_k, num_kv_heads, head_size_qk), dtype=dtype) / 10
        )
        value_cache = (
            torch.randn((batch, seqlen_k, num_kv_heads, head_size_v), dtype=dtype) / 10
        )
        import pdb; pdb.set_trace()
    

    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )

    # cu_kv_lens = torch.tensor([0] + kv_lens, dtype=torch.int32).cumsum(
    #     dim=0, dtype=torch.int32
    # )

    # output, lse = flash_attn_varlen_func(
    #     query,
    #     key_cache,
    #     value_cache,
    #     cu_query_lens if is_varlen else None,
    #     cu_kv_lens if is_varlen else None,
    #     max_query_len if is_varlen else None,
    #     max_kv_len if is_varlen else None,  # max_seqlen_q/k
    #     None,  # seqused_q
    #     None,  # seqused_k
    #     None,  # softmax_scale
    #     is_causal,
    #     None,  # qv
    #     None, None, None,  # q_descale, k_descale, v_descale,
    #     window_size=(-1, -1),
    #     attention_chunk=0,
    #     softcap=0.0,
    #     num_splits=1,
    #     pack_gqa=None,
    #     deterministic=False,
    #     sm_margin=0,
    #     return_attn_probs=True,
    # )

    # ref_output, ref_lse = ref_paged_attn(
    #     query=query,
    #     key_cache=key_cache,
    #     value_cache=value_cache,
    #     cu_query_lens=cu_query_lens,
    #     cu_kv_lens=cu_kv_lens,
    #     max_query_len=max_query_len,
    #     max_kv_len=max_kv_len,
    #     is_causal=is_causal,
    #     is_varlen=is_varlen,
    #     scale=scale,
    # )
    # atol, rtol = 1.5e-2, 1e-2
    # torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol)
    # torch.testing.assert_close(lse, ref_lse, atol=atol, rtol=rtol)
