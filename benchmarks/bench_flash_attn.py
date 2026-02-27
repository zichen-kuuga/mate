from itertools import product
from collections import namedtuple
from einops import repeat

import torch

from mate.testing.utils import bench_kineto
from mate.testing.flash_attn import unpad_input, generate_block_kvcache
from mate import flash_attn_with_kvcache
from mate.mha_interface import get_scheduler_metadata


def gen_padding_mask_from_seqlen(seqlen, batch_size, device="musa"):
    max_seqlen = max(seqlen)
    lengths = torch.tensor(seqlen, dtype=torch.int32, device=device).reshape(
        batch_size, 1
    )
    padding_mask = (
        repeat(torch.arange(max_seqlen, device=device), "s -> b s", b=batch_size)
        < lengths
    )
    return padding_mask


PerfCfg = namedtuple(
    "PerfCfg",
    [
        "seqlen_q",
        "head_q",
        "headdim_qk",
        "seqlen_kv",
        "head_kv",
        "headdim_vo",
        "is_varlen_q",
        "is_packgqa",
        "is_causal",
        "window_size",
    ],
)

gen_trace = True
verbose = False

device = "musa"

dtype = torch.bfloat16
dtype_gen = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype

page_size = 64

# Perf Config
batch_size = 56
seqlens_q = [[4096 for _ in range(batch_size)]]
head_q = [64]
seqlens_kv = [[4096 for _ in range(batch_size)]]
head_kv = [4]

# batch_size = 2
# seqlens_q = [[4 for _ in range(batch_size)]]
# head_q = [12]
# seqlens_kv = [[65536 for _ in range(batch_size)]]
# head_kv = [1]

headdim_qk = [128]
headdim_vo = [128]

varlen_q = [True]
packgqa = [True, False]
causal = [True, False]
window_size = [[None, None]]  # left, right

perf_configs = product(
    seqlens_q,
    head_q,
    headdim_qk,
    seqlens_kv,
    head_kv,
    headdim_vo,
    varlen_q,
    packgqa,
    causal,
    window_size,
)

for conf_idx, cfg in enumerate(PerfCfg(*perf_config) for perf_config in perf_configs):
    seqlen_q = cfg.seqlen_q
    head_q = cfg.head_q
    headdim_qk = cfg.headdim_qk
    seqlen_kv = cfg.seqlen_kv
    head_kv = cfg.head_kv
    headdim_vo = cfg.headdim_vo

    window_size = cfg.window_size

    is_varlen_q = cfg.is_varlen_q
    is_varlen_kv = False
    is_packgqa = cfg.is_packgqa
    is_causal = cfg.is_causal
    is_local = False
    is_paged_kv = page_size is not None

    # TODO: verbose warning for unsupported cases
    if is_varlen_q and (is_paged_kv or is_varlen_kv):
        if len(seqlen_q) != len(seqlen_kv):
            # print(f"Get Q Len: {len(seqlen_q)} KV Len: {len(seqlen_kv)}!")
            continue

    # TODO: FP8
    assert dtype == dtype_gen

    batch_size = len(seqlen_q)

    # gen Q data
    max_seqlen_q = max(seqlen_q)
    if is_varlen_q:
        q = torch.randn(
            batch_size,
            max_seqlen_q,
            head_q,
            headdim_qk,
            device=device,
            dtype=dtype_gen,
            requires_grad=True,
        )
        q_mask = gen_padding_mask_from_seqlen(seqlen_q, batch_size, device)
        q_unpad, indices_q, cu_seqlens_q, _, *rest = unpad_input(q, q_mask)
    else:
        q = torch.randn(
            batch_size,
            max_seqlen_q,
            head_q,
            headdim_qk,
            device=device,
            dtype=dtype_gen,
            requires_grad=True,
        )

    # gen KV data
    max_seqlen_kv = max(seqlen_kv)
    if is_paged_kv:
        (
            k,
            v,
            page_table,
            k_paged,
            v_paged,
            num_blocks,
        ) = generate_block_kvcache(
            max_seqlen_kv,
            page_size,
            batch_size,
            head_kv,
            headdim_qk,
            headdim_vo,
            device,
            dtype_gen,
        )
        seqused_k = torch.tensor(seqlen_kv, device=device, dtype=torch.int32)
    elif is_varlen_kv:
        # TODO: impl
        # cache_seqlens = torch.tensor(seqlen_kv ,device=device, dtype=dtype_gen)
        pass
    else:
        k = torch.randn(
            batch_size,
            max_seqlen_kv,
            head_kv,
            headdim_qk,
            device=device,
            dtype=dtype_gen,
            requires_grad=True,
        )
        v = torch.randn(
            batch_size,
            max_seqlen_kv,
            head_kv,
            headdim_vo,
            device=device,
            dtype=dtype_gen,
            requires_grad=True,
        )
        seqused_k = torch.full(
            (batch_size,), max_seqlen_kv, device=device, dtype=torch.int32
        )

    num_splits = 0
    metadata = get_scheduler_metadata(
        batch_size=batch_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_kv,
        num_heads_q=head_q,
        num_heads_kv=head_kv,
        headdim=headdim_qk,
        cache_seqlens=seqused_k,
        headdim_v=headdim_vo,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k_new=None,
        cache_leftpad=None,
        page_size=page_size,
        max_seqlen_k_new=None,
        causal=is_causal,
        window_size=(-1, -1),
        attention_chunk=0,
        has_softcap=False,
        num_splits=num_splits,
        pack_gqa=is_packgqa,
        mp_margin=0,
    )

    # print(metadata.view(4, -1))
    # metadata = None

    def fn():
        return flash_attn_with_kvcache(
            q=q if not varlen_q else q_unpad,
            k_cache=k if not is_paged_kv else k_paged,
            v_cache=v if not is_paged_kv else v_paged,
            k=None,
            v=None,
            qv=None,
            rotary_cos=None,
            rotary_sin=None,
            cache_seqlens=seqused_k,
            cache_batch_idx=None,
            cache_leftpad=None,
            page_table=page_table,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k_new=None,
            max_seqlen_q=max_seqlen_q,
            rotary_seqlens=None,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            softmax_scale=None,
            causal=is_causal,
            window_size=window_size,
            attention_chunk=0,
            softcap=0.0,
            rotary_interleaved=False,
            scheduler_metadata=metadata,
            num_splits=num_splits,
            pack_gqa=is_packgqa,
            sm_margin=0,
            return_softmax_lse=True,
        )

    t = bench_kineto(
        fn,
        ("FmhaFwdKernelWarpSpecialized"),
        num_tests=10,
        suppress_kineto_output=False,
        trace_path=f"trace_{conf_idx:02d}.json" if gen_trace else None,
        flush_l2=True,
        with_multiple_kernels=True,
    )

    # calc benchmark result
    bench_seqlens_q = (
        seqlen_q if is_varlen_q else [max(seqlen_q) for _ in range(batch_size)]
    )
    bench_avg_seqlens_kv = (
        seqlen_kv
        if is_varlen_kv or is_paged_kv
        else [max(seqlen_kv) for _ in range(batch_size)]
    )

    if is_causal:
        bench_avg_seqlens_kv = [
            (max(0, k - q) + k) / 2 for q, k in zip(seqlen_q, seqlen_kv)
        ]
    elif is_local:
        bench_avg_seqlens_kv = []
        for b in range(batch_size):
            row_idx = torch.arange(seqlen_q[b], device="musa")
            col_left = torch.maximum(
                row_idx + seqlen_kv[b] - seqlen_q[b] - window_size[0], torch.tensor(0)
            )
            col_right = torch.minimum(
                row_idx + seqlen_kv[b] - seqlen_q[b] + window_size[1],
                torch.tensor(seqlen_kv[b] - 1),
            )
            avg_seqlen = (col_right - col_left + 1).float().mean().item()

            bench_avg_seqlens_kv.append(avg_seqlen)

    elem_size = 2
    elem_to_float = 2
    total_bench_seqlen_q = sum(bench_seqlens_q)
    total_bench_seqlen_kv = sum(bench_avg_seqlens_kv)
    io_byte = (
        total_bench_seqlen_q * head_q * headdim_qk  # Load Q
        + total_bench_seqlen_kv * head_kv * headdim_qk  # Load K
        + total_bench_seqlen_kv * head_kv * headdim_vo  # Load V
        + total_bench_seqlen_q * head_q * elem_to_float  # Store LSE
        + total_bench_seqlen_q * head_q * headdim_vo  # Store O
    ) * elem_size

    flops = (
        2
        * head_q
        * (headdim_qk + headdim_vo)
        * sum([q * k for q, k in zip(bench_seqlens_q, bench_avg_seqlens_kv)])
    )

    print(
        f"IsVarlenQ: {is_varlen_q} IsVarlenKV: {is_varlen_kv} IsPagedKV: {is_paged_kv} IsPackGQA: {is_packgqa} IsCausal: {is_causal} IsLocal: {is_local}"
    )
    # print(f"SeqlenQ: {seqlen_q}")
    # print(f"SeqlenKV: {seqlen_kv}")
    print(
        f"BatchSize: {batch_size} TotalSeqlenQ: {sum(seqlen_q)} MaxSeqlenQ: {max(seqlen_q)} HeadQ: {head_q} HeadDimQK: {headdim_qk} TotalSeqlenKV: {sum(seqlen_kv)} MaxSeqlenQ: {max(seqlen_q)} HeadKV: {head_kv} HeadDimVO: {headdim_vo}"
    )
    print(f"Time (ms): {t * 1000}")
    print(f"FLOP: {flops}")
    print(f"TFLOPs: {flops * 1e-12 / t}")
    print(f"I/O Bytes: {io_byte}")
    print(f"GB/s: {io_byte * 1e-9 / t}")
