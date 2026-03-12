import math

import torch
import torch.nn.functional as F

from einops import rearrange, repeat
from typing import Optional, Tuple
from .utils import ceil_div


def _get_seqlen(batch_idx, seqused, cu_seqlens, seqlen):
    if seqused is not None:
        return seqused[batch_idx]

    if cu_seqlens is not None:
        return cu_seqlens[batch_idx + 1] - cu_seqlens[batch_idx]

    return seqlen


def mask_unused(out, seqused):
    if seqused is None:
        return out

    assert out.shape[0] == seqused.shape[0]

    batch_size = out.shape[0]
    for b in range(batch_size):
        out[b, seqused[b] :, :, :] = 0.0

    return out


def gen_seqlen_data(seqlens, device):
    assert len(seqlens) > 0

    is_used_seqlen = len(seqlens[0]) == 4
    if is_used_seqlen:
        assert all([len(s) == 4 for s in seqlens])
    else:
        assert all([len(s) == 2 for s in seqlens])

    seqused_q = None
    seqused_k = None

    seqlen_q = [s[0] for s in seqlens]
    cu_seqlens_q = torch.tensor(
        [0] + seqlen_q, dtype=torch.int32, device=device
    ).cumsum(dim=0, dtype=torch.int32)

    seqlen_k = [s[1] for s in seqlens]
    cu_seqlens_k = torch.tensor(
        [0] + seqlen_k, dtype=torch.int32, device=device
    ).cumsum(dim=0, dtype=torch.int32)

    if is_used_seqlen:
        used_q_ = [s[2] for s in seqlens]
        invalid_used_q = all([s == -1 for s in used_q_])
        if not invalid_used_q:
            used_q = list(
                map(
                    lambda x: min(x[0], x[1]) if x[1] >= 0 else x[0],
                    zip(seqlen_q, used_q_),
                )
            )
            seqused_q = torch.tensor(used_q, dtype=torch.int32, device=device)

        used_k_ = [s[3] for s in seqlens]
        invalid_used_k = all([s == -1 for s in used_k_])
        if not invalid_used_k:
            used_k = list(
                map(
                    lambda x: min(x[0], x[1]) if x[1] >= 0 else x[0],
                    zip(seqlen_k, used_k_),
                )
            )
            seqused_k = torch.tensor(used_k, dtype=torch.int32, device=device)

    return seqlen_q, seqlen_k, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k


def gen_padding_mask_from_seqlens(seqlen, batch_size, seqused=None, device="musa"):
    max_seqlen = max(seqlen)
    lengths = torch.tensor(seqlen, dtype=torch.int32, device=device).reshape(
        batch_size, 1
    )
    if seqused is not None:
        lengths = torch.min(lengths, seqused.reshape(batch_size, 1))

    padding_mask = (
        repeat(torch.arange(max_seqlen, device=device), "s -> b s", b=batch_size)
        < lengths
    )
    return padding_mask


def gen_input_tensor(
    batch_size,
    seqlens,
    num_head,
    headdim,
    use_cu_seqlens,
    datatype,
    device,
    randop=torch.randn,
):
    data = None
    cu_seqlens = None
    seqused = None

    if isinstance(seqlens, int):
        # bshd
        data = randop(
            batch_size, seqlens, num_head, headdim, device=device, dtype=datatype
        )

    elif isinstance(seqlens, list):
        # use cu_seqlen/seqused
        if use_cu_seqlens:
            total_seqlen = sum(seqlens)
            data = randop(
                total_seqlen, num_head, headdim, device=device, dtype=datatype
            )
            cu_seqlens = torch.tensor(
                [0] + seqlens, dtype=torch.int32, device=device
            ).cumsum(dim=0, dtype=torch.int32)
        else:
            data = randop(
                batch_size, seqlens, num_head, headdim, device=device, dtype=datatype
            )
            seqused = torch.tensor(seqlens, dtype=torch.int32, device=device)
    else:
        raise TypeError(f"seqlens must be either int or list, got {type(seqlens)}")

    return data, cu_seqlens, seqused


def gen_page_table(num_page, batch_size, device, mode="fa"):
    assert num_page % batch_size == 0
    page_per_batch = num_page // batch_size

    page_table = None
    if mode == "fa":
        page_table = rearrange(
            torch.randperm(num_page, dtype=torch.int32, device=device),
            "(b p) -> b p",
            b=batch_size,
        )
    elif mode == "arange":
        page_table = repeat(
            torch.arange(page_per_batch, dtype=torch.int32, device=device),
            "p -> b p",
            b=batch_size,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return page_table


def gen_kvcache_tensor(
    num_page,
    page_size,
    batch_size,
    max_seqlen_kv,
    head_kv,
    headdim_vo,
    datatype,
    device,
    page_mode="fa",
    init_page_table=None,
):
    assert max_seqlen_kv // page_size == 0

    min_page_per_batch = max_seqlen_kv // page_size
    min_page = min_page_per_batch * batch_size

    assert num_page >= min_page

    k_paged, _, _ = gen_input_tensor(
        batch_size=num_page,
        seqlens=page_size,
        num_head=head_kv,
        headdim=headdim_vo,
        use_cu_seqlens=False,
        datatype=datatype,
        device=device,
        randop=torch.randn,
    )
    v_paged, _, _ = gen_input_tensor(
        batch_size=num_page,
        seqlens=page_size,
        num_head=head_kv,
        headdim=headdim_vo,
        use_cu_seqlens=False,
        datatype=datatype,
        device=device,
        randop=torch.randn,
    )
    page_table = (
        gen_page_table(
            num_page=num_page, batch_size=batch_size, device=device, mode=page_mode
        )
        if init_page_table is None
        else init_page_table
    )

    assert page_table.shape[0] == batch_size
    assert page_table.shape[1] >= min_page_per_batch

    k = rearrange(
        k_paged[page_table.flatten()],
        "(b p) ps ... -> b (p ps) ...",
        b=batch_size,
    )[:, :max_seqlen_kv]

    v = rearrange(
        v_paged[page_table.flatten()],
        "(b p) ps ... -> b (p ps) ...",
        b=batch_size,
    )[:, :max_seqlen_kv]

    return k_paged, v_paged, page_table, k, v


def _mask_score(
    score,
    batch_idx,
    cu_seqlens_q: torch.Tensor = None,
    cu_seqlens_k: torch.Tensor = None,
    seqused_q: torch.Tensor = None,
    seqused_k: torch.Tensor = None,
):
    if (
        cu_seqlens_q is None
        and cu_seqlens_k is None
        and seqused_q is None
        and seqused_k is None
    ):
        return score[batch_idx], score.shape[2], score.shape[3]

    seqlen_q = _get_seqlen(
        batch_idx=batch_idx,
        seqused=seqused_q,
        cu_seqlens=cu_seqlens_q,
        seqlen=score.shape[2],
    )
    seqlen_k = _get_seqlen(
        batch_idx=batch_idx,
        seqused=seqused_k,
        cu_seqlens=cu_seqlens_k,
        seqlen=score.shape[3],
    )

    return score[batch_idx, :, :seqlen_q, :seqlen_k], seqlen_q, seqlen_k


def lse_ref_from_score(
    score: torch.Tensor,  # shape (batch, head, seqlen_q, seqlen_k)
    is_causal: bool = False,
    cu_seqlens_q: torch.Tensor = None,
    cu_seqlens_k: torch.Tensor = None,
    seqused_q: torch.Tensor = None,
    seqused_k: torch.Tensor = None,
    learnable_sink: Optional[torch.Tensor] = None,
):
    batch_size = score.shape[0]

    if learnable_sink is not None:
        learnable_sink = rearrange(learnable_sink, "h -> h 1")

    head_qo = score.shape[1]
    max_seqlen_q = score.shape[2]
    lse_ref_pad = torch.full((batch_size, head_qo, max_seqlen_q), float("-inf"))

    lse_refs = []
    for b in range(batch_size):
        s, seqlen_q, seqlen_k = _mask_score(
            score, b, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k
        )

        lse_ref = torch.logsumexp(s, dim=-1)
        if learnable_sink is not None:
            lse_ref = torch.logaddexp(lse_ref, learnable_sink)

        lse_ref = torch.nan_to_num(lse_ref)

        if is_causal and seqlen_q > seqlen_k:
            lse_ref[:, : seqlen_q - seqlen_k] = float("-inf")

        lse_ref_pad[b, :, :seqlen_q] = lse_ref
        lse_refs.append(lse_ref)

    lse_ref_unpad = torch.cat(lse_refs, dim=1)

    return lse_ref_unpad.to(score.device), lse_ref_pad.to(score.device)


class IndexFirstAxis(torch.autograd.Function):
    """
    Adapted from FlashAttention
    """

    @staticmethod
    def forward(ctx, input, indices):
        ctx.save_for_backward(indices)
        assert input.ndim >= 2
        ctx.first_axis_dim, other_shape = input.shape[0], input.shape[1:]
        second_dim = other_shape.numel()
        return torch.gather(
            rearrange(input, "b ... -> b (...)"),
            0,
            repeat(indices, "z -> z d", d=second_dim),
        ).reshape(-1, *other_shape)

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        assert grad_output.ndim >= 2
        other_shape = grad_output.shape[1:]
        grad_output = rearrange(grad_output, "b ... -> b (...)")
        grad_input = torch.zeros(
            [ctx.first_axis_dim, grad_output.shape[1]],
            device=grad_output.device,
            dtype=grad_output.dtype,
        )
        grad_input.scatter_(
            0, repeat(indices, "z -> z d", d=grad_output.shape[1]), grad_output
        )
        return grad_input.reshape(ctx.first_axis_dim, *other_shape), None


class IndexPutFirstAxis(torch.autograd.Function):
    """
    Adapted from FlashAttention
    """

    @staticmethod
    def forward(ctx, values, indices, first_axis_dim):
        ctx.save_for_backward(indices)
        assert indices.ndim == 1
        assert values.ndim >= 2
        output = torch.zeros(
            first_axis_dim, *values.shape[1:], device=values.device, dtype=values.dtype
        )
        output[indices] = values
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        grad_values = grad_output[indices]
        return grad_values, None, None


def unpad_input(hidden_states, attention_mask, unused_mask=None):
    all_masks = (
        (attention_mask + unused_mask) if unused_mask is not None else attention_mask
    )
    seqlens_in_batch = all_masks.sum(dim=-1, dtype=torch.int32)
    used_seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(all_masks.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    return (
        IndexFirstAxis.apply(rearrange(hidden_states, "b s ... -> (b s) ..."), indices),
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
        used_seqlens_in_batch,
    )


def pad_input(hidden_states, indices, batch, seqlen):
    """
    Adapted from FlashAttention
    """
    output = IndexPutFirstAxis.apply(hidden_states, indices, batch * seqlen)
    return rearrange(output, "(b s) ... -> b s ...", b=batch)


def construct_chunk_mask(
    seqlen_q,
    seqlen_k,
    attention_chunk,
    query_padding_mask=None,
    key_padding_mask=None,
    key_leftpad=None,
    device=None,
):
    """
    Adapted from FlashAttention
    """
    row_idx = rearrange(
        torch.arange(seqlen_q, device=device, dtype=torch.long), "s -> s 1"
    )
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    if key_leftpad is not None:
        key_leftpad = rearrange(key_leftpad, "b -> b 1 1 1")
        col_idx = repeat(col_idx, "s -> b 1 1 s", b=key_leftpad.shape[0])
        col_idx = torch.where(col_idx >= key_leftpad, col_idx - key_leftpad, 2**32)
    sk = (
        seqlen_k
        if key_padding_mask is None
        else rearrange(key_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    sq = (
        seqlen_q
        if query_padding_mask is None
        else rearrange(query_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    sk = torch.full_like(col_idx, seqlen_k) if key_padding_mask is None else sk
    col_limit_left_chunk = row_idx + sk - sq - (row_idx + sk - sq) % attention_chunk
    return torch.logical_or(
        col_idx < col_limit_left_chunk,
        col_idx >= col_limit_left_chunk + attention_chunk,
    )


def generate_block_kvcache(
    max_seqlen_kv,
    page_size,
    batch_size,
    head_kv,
    headdim_qk,
    headdim_vo,
    device,
    dtype,
    rand_op=torch.randn,
):
    """
    Adapted from FlashAttention
    """
    num_blocks = math.ceil(max_seqlen_kv / page_size) * batch_size * 3
    k_cache_paged = rand_op(
        num_blocks, page_size, head_kv, headdim_qk, device=device, dtype=dtype
    )
    v_cache_paged = rand_op(
        num_blocks, page_size, head_kv, headdim_vo, device=device, dtype=dtype
    )
    page_table = rearrange(
        torch.randperm(num_blocks, dtype=torch.int32, device=device),
        "(b nblocks) -> b nblocks",
        b=batch_size,
    )
    k_cache = rearrange(
        k_cache_paged[page_table.flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :max_seqlen_kv]
    v_cache = rearrange(
        v_cache_paged[page_table.flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :max_seqlen_kv]

    return k_cache, v_cache, page_table, k_cache_paged, v_cache_paged, num_blocks


def construct_local_mask(
    seqlen_q,
    seqlen_k,
    window_size=(None, None),
    sink_token_length=0,
    query_padding_mask=None,
    key_padding_mask=None,
    key_leftpad=None,
    device=None,
):
    """
    Adapted from FlashAttention
    """
    row_idx = rearrange(
        torch.arange(seqlen_q, device=device, dtype=torch.long), "s -> s 1"
    )
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    if key_leftpad is not None:
        key_leftpad = rearrange(key_leftpad, "b -> b 1 1 1")
        col_idx = repeat(col_idx, "s -> b 1 1 s", b=key_leftpad.shape[0])
        col_idx = torch.where(col_idx >= key_leftpad, col_idx - key_leftpad, 2**32)
    sk = (
        seqlen_k
        if key_padding_mask is None
        else rearrange(key_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    sq = (
        seqlen_q
        if query_padding_mask is None
        else rearrange(query_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    if window_size[0] is None:
        return col_idx > row_idx + sk - sq + window_size[1]
    else:
        sk = torch.full_like(col_idx, seqlen_k) if key_padding_mask is None else sk
        if window_size[1] is None:
            local_mask_left = col_idx > sk
        else:
            local_mask_left = col_idx > torch.minimum(
                row_idx + sk - sq + window_size[1], sk
            )
        return torch.logical_or(
            local_mask_left,
            torch.logical_and(
                col_idx < row_idx + sk - sq - window_size[0],
                col_idx >= sink_token_length,
            ),
        )


def attention_ref(
    q,
    k,
    v,
    query_padding_mask=None,
    key_padding_mask=None,
    key_leftpad=None,
    attn_bias=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(None, None),
    attention_chunk=0,
    sink_token_length=0,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap=0.0,
    upcast=True,
    reorder_ops=False,
    intermediate_dtype=None,
):
    """
    Adapted from FlashAttention
    """
    pass
    if causal:
        window_size = (window_size[0], 0)
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
        qv = qv.float() if qv is not None else None
    if q_descale is not None:
        q_descale = repeat(q_descale, "b h -> b 1 (h g) 1", g=q.shape[2] // k.shape[2])
        q = (q.float() * q_descale).to(q.dtype)
        qv = (qv.float() * q_descale).to(qv.dtype) if qv is not None else None
    if k_descale is not None:
        k = (k.float() * rearrange(k_descale, "b h -> b 1 h 1")).to(dtype=k.dtype)
    if v_descale is not None:
        v = (v.float() * rearrange(v_descale, "b h -> b 1 h 1")).to(dtype=v.dtype)
    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    k = repeat(k, "b s h d -> b s (h g) d", g=q.shape[2] // k.shape[2])
    v = repeat(v, "b s h d -> b s (h g) d", g=q.shape[2] // v.shape[2])
    d = q.shape[-1]
    dv = v.shape[-1]
    softmax_scale = 1.0 / math.sqrt(d if qv is None else d + dv)
    if not reorder_ops:
        scores = torch.einsum("bthd,bshd->bhts", q * softmax_scale, k)
    else:
        scores = torch.einsum("bthd,bshd->bhts", q, k * softmax_scale)
    if qv is not None:
        scores = scores + torch.einsum("bthd,bshd->bhts", qv * softmax_scale, v)
    if softcap > 0:
        scores = torch.tanh(scores / softcap) * softcap
    if key_padding_mask is not None:
        scores.masked_fill_(
            rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf")
        )
    local_mask = None
    if window_size[0] is not None or window_size[1] is not None:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            sink_token_length,
            query_padding_mask,
            key_padding_mask,
            key_leftpad=key_leftpad,
            device=q.device,
        )
    if attention_chunk > 0:
        chunk_mask = construct_chunk_mask(
            seqlen_q,
            seqlen_k,
            attention_chunk,
            query_padding_mask,
            key_padding_mask,
            key_leftpad=key_leftpad,
            device=q.device,
        )
        local_mask = (
            torch.logical_or(local_mask, chunk_mask)
            if local_mask is not None
            else chunk_mask
        )
    if local_mask is not None:
        scores.masked_fill_(local_mask, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias
    if learnable_sink is None:
        attention = torch.softmax(scores, dim=-1).to(v.dtype)
    else:
        scores_fp32 = scores.to(torch.float32)
        logits_max = torch.amax(scores_fp32, dim=-1, keepdim=True)
        learnable_sink = rearrange(learnable_sink, "h -> h 1 1")
        logits_or_sinks_max = torch.maximum(learnable_sink, logits_max)
        unnormalized_scores = torch.exp(scores_fp32 - logits_or_sinks_max)
        normalizer = unnormalized_scores.sum(dim=-1, keepdim=True) + torch.exp(
            learnable_sink - logits_or_sinks_max
        )
        attention = (unnormalized_scores / normalizer).to(v.dtype)
    if query_padding_mask is not None:
        attention = attention.masked_fill(
            rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0
        )
    if key_padding_mask is not None:
        attention = attention.masked_fill(
            rearrange(~key_padding_mask, "b s -> b 1 1 s"), 0.0
        )
    if local_mask is not None:
        attention = attention.masked_fill(
            torch.all(local_mask, dim=-1, keepdim=True), 0.0
        )
    dropout_scaling = 1.0 / (1 - dropout_p)
    if dropout_mask is not None:
        attention_drop = attention.masked_fill(~dropout_mask, 0.0)
    else:
        attention_drop = attention
    if intermediate_dtype is not None:
        attention_drop = attention_drop.to(intermediate_dtype).to(attention_drop.dtype)
    output = torch.einsum("bhts,bshd->bthd", attention_drop, v * dropout_scaling)
    if query_padding_mask is not None:
        output.masked_fill_(rearrange(~query_padding_mask, "b s -> b s 1 1"), 0.0)

    return output.to(dtype=dtype_og), attention.to(dtype=dtype_og), scores


def attention_accum_ref(
    query: torch.Tensor,  # bshd
    key: torch.Tensor,  # bshd
    value: torch.Tensor,  # bshd
    metadata: torch.Tensor,
    num_splits=0,
    softmax_scale=None,
    seqused_q=None,
    seqused_kv=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    causal=False,
    window_size=(None, None),
    sink_token_length=0,
    learnable_sink: Optional[torch.Tensor] = None,
    tile_n=64,
):
    # TODO: unsupported
    assert causal is False
    assert window_size == (None, None)
    assert sink_token_length == 0
    assert learnable_sink is None

    device = query.device
    batch_size = query.shape[0]

    seqlen_q = query.shape[1]
    head_q = query.shape[2]
    headdim_q = query.shape[3]

    softmax_scale = (
        1.0 / math.sqrt(headdim_q) if softmax_scale is None else softmax_scale
    )

    assert key.shape[0] == batch_size
    assert value.shape[0] == batch_size
    seqlen_kv = key.shape[1]
    # head_kv = value.shape[2]

    metadata = metadata.view(4, -1)
    num_splits = torch.max(metadata[0]).item() if num_splits == 0 else num_splits

    assert seqused_q is None or seqused_q.shape[0] == batch_size
    assert seqused_kv is None or seqused_kv.shape[0] == batch_size
    assert cu_seqlens_q is None or cu_seqlens_q.shape[0] == batch_size + 1
    assert cu_seqlens_kv is None or cu_seqlens_kv.shape[0] == batch_size + 1

    ref_o_accum = torch.zeros(
        (batch_size, head_q, num_splits, seqlen_q, headdim_q),
        dtype=torch.float,
        device=device,
    )
    ref_lse_accum = torch.zeros(
        (batch_size, head_q, num_splits, seqlen_q), dtype=torch.float, device=device
    )

    # print(
    #     f"batch: {batch_size} seqlen_q: {seqlen_q} seqlen_kv: {seqlen_kv} seqused_kv: {seqused_kv} cu_seqlens_q: {cu_seqlens_q}"
    # )

    for b in range(batch_size):
        real_batch_idx = metadata[1, b]

        real_seqlen_q = _get_seqlen(real_batch_idx, seqused_q, cu_seqlens_q, seqlen_q)
        real_seqlen_kv = _get_seqlen(
            real_batch_idx, seqused_kv, cu_seqlens_kv, seqlen_kv
        )

        real_splits = metadata[0, b]
        # num_blk_per_tile = ceil_div(seqlen_kv, tile_n)
        # num_tile_per_split = ceil_div(num_blk_per_tile, real_splits)

        if real_splits <= 1:
            continue
        kv_len_per_split = ceil_div(real_seqlen_kv, real_splits)

        # print(f"Batch {b}, seqlen_q: {real_seqlen_q}, seqlen_kv: {real_seqlen_kv}, splits: {real_splits}")

        q = query[real_batch_idx, :real_seqlen_q, :, :]

        for split in range(real_splits):
            k = key[
                real_batch_idx,
                split * kv_len_per_split : (split + 1) * kv_len_per_split,
                :,
                :,
            ]
            v = value[
                real_batch_idx,
                split * kv_len_per_split : (split + 1) * kv_len_per_split,
                :,
                :,
            ]

            score = torch.einsum("thd,shd->hts", q * softmax_scale, k).to(torch.float)
            attn = torch.softmax(score, dim=-1).to(v.dtype)

            lse = torch.logsumexp(score, dim=-1)
            output = torch.einsum("hts,shd->htd", attn, v).to(torch.float)

            ref_o_accum[real_batch_idx, :, split, :real_seqlen_q, :] = output
            ref_lse_accum[real_batch_idx, :, split, :real_seqlen_q] = lse

    return ref_o_accum, ref_lse_accum


def attention_combine_ref(
    out_accum: torch.Tensor,
    lse_accum: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculates reference combine result for split-kv attention.

    Parameters
    ----------
    out_accum : torch.Tensor
        (batch, head, split, seqlen_q, dv) / (1, head, split, total_q, dv)
    lse_accum : torch.Tensor
        (batch, head, split, seqlen_q) / (1, head, split, total_q)

    Returns
    -------
    out : torch.Tensor
        (batch, head, seqlen_q, dv) or (1, head, total_q, dv)
    lse : torch.Tensor
        (batch, head, seqlen_q) or (1, head, total_q)
    """
    lse = torch.logsumexp(lse_accum, dim=2)
    scale = torch.exp(lse_accum - lse.unsqueeze(2))
    scale = torch.where(
        torch.isinf(scale) | torch.isnan(scale), torch.zeros_like(scale), scale
    )
    out = (scale.unsqueeze(-1) * out_accum).sum(dim=2).transpose(1, 2)
    return out, lse


def pad_accum(
    out_accum,
    lse_accum,
    seqused_q=None,
    cu_seqlens_q=None,
):
    assert seqused_q is not None or cu_seqlens_q is not None

    if seqused_q is not None:
        batch_size = seqused_q.shape[0]
        max_seqlen = torch.max(seqused_q).item()
    else:
        batch_size = cu_seqlens_q.shape[0] - 1
        max_seqlen = max(
            [cu_seqlens_q[i + 1] - cu_seqlens_q[i] for i in range(batch_size)]
        )

    head = out_accum.shape[1]
    num_splits = out_accum.shape[2]
    headdim = out_accum.shape[4]

    o_accum_pad = torch.zeros(
        (batch_size, head, num_splits, max_seqlen, headdim),
        dtype=out_accum.dtype,
        device=out_accum.device,
    )
    lse_accum_pad = torch.zeros(
        (batch_size, head, num_splits, max_seqlen),
        dtype=out_accum.dtype,
        device=out_accum.device,
    )
    seqlen_base = 0
    for b in range(batch_size):
        seqlen = _get_seqlen(b, seqused_q, cu_seqlens_q, max_seqlen)
        o_accum_pad[b, :, :, :seqlen, :] = out_accum[
            0, :, :, seqlen_base : seqlen_base + seqlen, :
        ]
        lse_accum_pad[b, :, :, :seqlen] = lse_accum[
            0, :, :, seqlen_base : seqlen_base + seqlen
        ]
        seqlen_base += seqlen

    return o_accum_pad, lse_accum_pad
