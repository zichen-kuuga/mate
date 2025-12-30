# Copyright (c) 2025, Ted Zadouri, Tri Dao.

# We recommend locking GPU clocks before running the benchmark to ensure consistent results.
# This can be done using the following commands (1830 MHz is the clock for H100):
# sudo nvidia-smi -i 0 -pm 1
# sudo nvidia-smi -i 0 --lock-gpu-clocks 1830,1830
# See more here: https://github.com/triton-lang/triton/blob/d9f10ebdc5da53f73eb852fde73d8d7d80b679d1/python/triton/testing.py#L487

import time
import torch

from triton.testing import do_bench

from einops import rearrange

import mate

from torch.profiler import profile, ProfilerActivity  # noqa: F401


device = "musa"
dtype = torch.bfloat16
seqlen = 4096
seqlen_q = 1
nheads_q = 128
sm_scale = 1 / ((512 + 64) ** 0.5)

use_bench_musagraph = False

attn_variants = ["mla"]
for attn_variant in attn_variants:
    nheads_kv = 1
    headdim = 64
    headdim_v = 512
    has_qv = headdim == 64 and headdim_v > 64
    page_size = 64

    torch.manual_seed(0)

    interface = "fa"

    for batch_size in [1, 2, 4, 8, 10, 16, 32]:
        for seqlen_q in [1, 2]:
            causal = False if seqlen_q == 1 else True
            print(
                f"\n{attn_variant.upper()}, nheads_q = {nheads_q}, nheads_kv = {nheads_kv}, headdim = {headdim}, headdim_v = {headdim_v}, page_size = {page_size}, causal = {causal}, seqlen_q = {seqlen_q}"
            )

            # for seqlen in [s * 1024 for s in [1, 2, 4, 8, 16, 32, 64]]:
            for seqlen in [s * 1024 for s in [4]]:
                cache_seqlens = torch.tensor(
                    [seqlen] * batch_size, device=device, dtype=torch.int
                )
                num_splits = 1
                q = torch.randn(
                    batch_size, seqlen_q, nheads_q, headdim, dtype=dtype, device=device
                )
                try:
                    v_cache = torch.randn(
                        batch_size,
                        seqlen,
                        nheads_kv,
                        headdim_v,
                        dtype=dtype,
                        device=device,
                    )
                    k_cache = torch.randn(
                        batch_size,
                        seqlen,
                        nheads_kv,
                        headdim,
                        dtype=dtype,
                        device=device,
                    )
                    if page_size is not None:
                        assert seqlen % page_size == 0
                        k_cache, v_cache = [
                            rearrange(x, "b (n p) h d -> (b n) p h d", p=page_size)
                            for x in [k_cache, v_cache]
                        ]
                        page_table = rearrange(
                            torch.arange(
                                batch_size * seqlen // page_size,
                                device=device,
                                dtype=torch.int32,
                            ),
                            "(b s) -> b s",
                            s=seqlen // page_size,
                        )
                    else:
                        page_table = None
                    concat_kv = torch.cat([v_cache, k_cache], dim=-1).contiguous()
                except torch.OutOfMemoryError:
                    continue
                qv = (
                    torch.randn(
                        batch_size,
                        seqlen_q,
                        nheads_q,
                        headdim_v,
                        dtype=dtype,
                        device=device,
                    )
                    if has_qv
                    else None
                )

                q = torch.cat([qv, q], dim=-1)
                kv = torch.cat([v_cache, k_cache], dim=-1)

                q_seq_per_hk = seqlen_q * nheads_q // nheads_kv

                tile_scheduler_metadata, num_splits = mate.flashmla.get_mla_metadata(
                    cache_seqlens, q_seq_per_hk, nheads_kv
                )

                time.sleep(1)  # to avoid power throttling

                def fn0():
                    return mate.flashmla.flash_mla_with_kvcache(
                        q,
                        kv,
                        page_table,
                        cache_seqlens,
                        headdim_v,
                        tile_scheduler_metadata,
                        num_splits,
                        sm_scale,
                        causal,
                    )

                # with profile(
                #    activities=[ProfilerActivity.CPU, ProfilerActivity.MUSA]
                # ) as prof:
                #    t0 = do_bench(fn0, warmup=5, rep=20)
                # prof.export_chrome_trace("trace.json")

                t0 = do_bench(fn0, warmup=3, rep=10)
                # with torch.musa.stream(torch.musa.Stream()):
                #     t0 = do_bench_cudagraph(fn0, rep=10)
                # graph = torch.musa.MUSAGraph()
                # with torch.musa.graph(graph):
                #     fn0()

                # def g():
                #     return graph.replay()

                # t0 = do_bench(graph.replay, warmup=1, rep=10)

                total_seqlen = (
                    seqlen * batch_size
                    if cache_seqlens is None
                    else cache_seqlens.sum().item()
                )
                qv_numel = qv.numel() if qv is not None else 0
                mem_io = (
                    total_seqlen * nheads_kv * (headdim + headdim_v) * 2
                    + q.numel() * 2
                    + qv_numel * 2
                    + q.numel() * headdim_v // headdim * 2
                )  # last term is for the output
                flops = (
                    seqlen_q
                    * total_seqlen
                    * nheads_q
                    * (headdim + headdim_v * (2 if has_qv else 1))
                    * 2
                )
                print(
                    f"[FLASHMLA hNTERFACE] Batch = {batch_size}, Seqlen = {seqlen}, mla time: {t0 * 1e3:.1f} us, {mem_io * 1e-9 / (t0 * 1e-3):.0f} GB/s, {flops * 1e-12 / (t0 * 1e-3):.0f} TFLOPS/s"
                )
