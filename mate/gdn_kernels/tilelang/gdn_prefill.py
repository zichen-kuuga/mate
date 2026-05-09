import math
from typing import NamedTuple

import torch
from mate.api_logging import get_api_logger
from mate.gdn_kernels.tilelang.gdn_utils import prepare_chunk_offsets
from mate.utils import cosize
import tilelang
import tilelang.language as T

MULTI_PROCESSOR_COUNT = 56
TARGET_NUM_CTAS = int(MULTI_PROCESSOR_COUNT * 0.7)
_LOGGER = get_api_logger()
_STATIC_SMEM_ALIGNMENT_BYTES = 4096

__all__ = ["fused_chunk_gdn_prefill"]


class _PrefillSmemStats(NamedTuple):
    dynamic_bytes: int
    static_bytes: int
    total_bytes: int


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _estimate_prefill_smem_stats(
    chunk_size: int,
    K: int,
    block_DV: int,
    qkva_itemsize: int,
) -> _PrefillSmemStats:
    accum_itemsize = 4
    dynamic_bytes = sum(
        [
            2 * chunk_size * K * qkva_itemsize,  # q_shared
            2 * chunk_size * K * qkva_itemsize,  # k_shared
            chunk_size * K * qkva_itemsize,  # aux_k_shared
            2 * chunk_size * block_DV * qkva_itemsize,  # v_shared + o_shared
            2 * chunk_size * chunk_size * qkva_itemsize,  # a_shared
            K * block_DV * qkva_itemsize,  # h_shared
            chunk_size * block_DV * qkva_itemsize,  # vd_shared
            chunk_size * chunk_size * qkva_itemsize,  # p_shared
        ]
    )
    static_bytes = _align_up(
        sum(
            [
                2 * chunk_size * accum_itemsize,  # g_shared
                2 * chunk_size * accum_itemsize,  # b_shared
                2 * chunk_size * accum_itemsize,  # g_exp_shared + g_exp_rev_shared
            ]
        ),
        _STATIC_SMEM_ALIGNMENT_BYTES,
    )
    return _PrefillSmemStats(
        dynamic_bytes=dynamic_bytes,
        static_bytes=static_bytes,
        total_bytes=dynamic_bytes + static_bytes,
    )


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
        tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
    compile_flags=[
        "-Od3",
        "-fno-signed-zeros",
        "-mllvm",
        "-mtgpu-if-convert=1",
        "-mllvm",
        "-misched=mtgpu-max-ilp",
        "-mllvm",
        "-mtgpu-tiny-offset-hint=1",
        "-mllvm",
        "-misched-recompute-slotindex=1",
        "-mllvm",
        "-mtgpu-combine-fop-instr=1",
    ],
)
def tilelang_fused_chunk_gdn_prefill(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    o_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    is_varlen,
    block_DV=128,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    raw_batch_size = T.dynamic("raw_batch_size")
    block_S = chunk_size

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        o_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        h_shape = (1, num_chunks, H, DK, DV)
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        o_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
        h_shape = (batch_size, num_chunks, H, DK, DV)
    h0_shape = (raw_batch_size if is_varlen else batch_size, H, DK, DV)
    ht_shape = (raw_batch_size, H, DK, DV)
    seqlens_shape = (raw_batch_size + 1,) if is_varlen else (batch_size + 1,)

    @T.macro
    def perm_dv(i):
        stride = block_DV // 8
        return (i % 8) * stride + (i // 8)

    @T.macro
    def perm_s(i):
        stride = block_S // 8
        return (i % 8) * stride + (i // 8)

    @T.macro
    def producer_phase(i):
        return T.bitwise_xor((i // 2) % 2, 1)

    @T.macro
    def consumer_phase(i):
        return (i // 2) % 2

    @T.prim_func
    def tilelang_fused_chunk_gdn_prefill_kernel(
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor(seqlens_shape, dtype=seqlen_dtype),
        chunk_offsets: T.Tensor(seqlens_shape, dtype=seqlen_dtype),
        o: T.Tensor(o_shape, dtype=o_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
    ):
        launch_batch_size = raw_batch_size if is_varlen else batch_size
        with T.Kernel(T.ceildiv(DV, block_DV) * launch_batch_size * H, threads=512) as (
            bbhv,
        ):
            bbh, bv = bbhv // T.ceildiv(DV, block_DV), bbhv % T.ceildiv(DV, block_DV)
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens

            num_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)

            q_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            aux_k_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            o_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((2, block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")

            h_shared = T.alloc_shared((DK, block_DV), dtype=qkva_dtype)
            vd_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            p_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            g_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_exp_rev_shared = T.alloc_shared(
                (block_S), dtype=accum_dtype, scope="shared"
            )

            h_fragment = T.alloc_fragment((DK, block_DV), dtype=accum_dtype)
            o_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            uv_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)

            qkgb_is_ready = T.alloc_barrier(arrive_count=[64] * 2)
            qkgb_is_free = T.alloc_barrier(arrive_count=[256] * 2)
            auxk_is_ready = T.alloc_barrier(arrive_count=32)
            auxk_is_free = T.alloc_barrier(arrive_count=128)
            v_is_ready = T.alloc_barrier(arrive_count=32)
            v_is_free = T.alloc_barrier(arrive_count=128)
            o_is_ready = T.alloc_barrier(arrive_count=128)
            o_is_free = T.alloc_barrier(arrive_count=128)

            a_is_ready = T.alloc_barrier(arrive_count=128)
            vd_is_ready = T.alloc_barrier(arrive_count=128)
            g_exp_bar_is_ready = T.alloc_barrier(arrive_count=256)
            h_is_ready = T.alloc_barrier(arrive_count=128)

            qkva_bytes = 4 if qkva_dtype in (torch.float32, "float32") else 2
            k_robust_desc = T.make_robust_desc(
                T.address_of(k[batch_idx, seq_start_idx, 0, 0]),
                cosize((seq_end_idx - seq_start_idx, Hg, DK)) * qkva_bytes,
            )
            b_bytes = 4 if b_dtype in (torch.float32, "float32") else 2
            b_robust_desc = T.make_robust_desc(
                T.address_of(b[batch_idx, seq_start_idx, 0]),
                cosize((seq_end_idx - seq_start_idx, H)) * b_bytes,
            )
            g_bytes = 4 if g_dtype in (torch.float32, "float32") else 2
            g_robust_desc = T.make_robust_desc(
                T.address_of(g[batch_idx, seq_start_idx, 0]),
                cosize((seq_end_idx - seq_start_idx, H)) * g_bytes,
            )

            tx = T.get_thread_binding()

            with T.ws(0):
                # Initialize S
                if use_initial_state:
                    for j_k, j_v in T.Parallel(DK, block_DV):
                        h_fragment[j_k, perm_dv(j_v)] = h0[
                            bb, bh, j_k, bv * block_DV + j_v
                        ]
                else:
                    T.clear(h_fragment)

                # Main Loop
                for i_s in T.serial(num_iters):
                    valid_seqs = T.min(
                        seq_end_idx - seq_start_idx - i_s * block_S, block_S
                    )
                    for j_k, j_v in T.Parallel(DK, block_DV):
                        h_shared[j_k, j_v] = h_fragment[j_k, j_v]
                    T.lma_wait()
                    T.barrier_arrive(h_is_ready)

                    T.barrier_wait(qkgb_is_ready[i_s % 2], consumer_phase(i_s))
                    # U = K @ S
                    T.gemm(
                        k_shared[i_s % 2, :, :],
                        h_shared,
                        uv_fragment,
                        clear_accum=True,
                        wg_wait=-1,
                    )
                    T.warpgroup_commit_batch()

                    for j_s in T.Parallel(block_S):
                        g_exp_rev_shared[j_s] = T.exp2(
                            (g_shared[i_s % 2, valid_seqs - 1] - g_shared[i_s % 2, j_s])
                            * 1.442695
                        )
                    T.barrier_arrive(g_exp_bar_is_ready)
                    T.barrier_wait(g_exp_bar_is_ready, i_s % 2)

                    # W = V - g * U
                    T.warpgroup_wait(0)
                    T.barrier_wait(v_is_ready, i_s % 2)
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        uv_fragment[j_s, j_v] = (
                            v_shared[perm_s(j_s), perm_dv(j_v)]
                            - g_exp_shared[perm_s(j_s)] * uv_fragment[j_s, j_v]
                        )
                    # S2[V] W
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        v_shared[perm_s(j_s), perm_dv(j_v)] = uv_fragment[j_s, j_v]
                    T.lma_wait()

                    # [STAGE 0] 3
                    T.barrier_wait(a_is_ready, i_s % 2)
                    # Vd = Ag @ W
                    T.gemm(
                        a_shared[i_s % 2, :, :],
                        v_shared,
                        uv_fragment,  # [_, _]
                        clear_accum=True,
                        wg_wait=-1,
                    )
                    T.warpgroup_commit_batch()

                    g_last_local = g_exp_shared[valid_seqs - 1]
                    for j_k, j_v in T.Parallel(DK, block_DV):
                        h_fragment[j_k, j_v] *= g_last_local
                    # S2[2] Vd
                    T.warpgroup_wait(0)
                    T.barrier_arrive(qkgb_is_free[i_s % 2])

                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        vd_shared[j_s, perm_dv(j_v)] = uv_fragment[j_s, j_v]
                        v_shared[j_s, perm_dv(j_v)] = (
                            uv_fragment[j_s, j_v] * g_exp_rev_shared[j_s]
                        )
                    T.lma_wait()
                    T.barrier_arrive(vd_is_ready)

                    # [STAGE 0] 5
                    # S += K^T @ V'
                    # S = g_last * S

                    T.barrier_wait(auxk_is_ready, i_s % 2)
                    T.gemm(
                        aux_k_shared,
                        v_shared,
                        h_fragment,
                        transpose_A=True,
                        clear_accum=False,
                        wg_wait=-1,
                    )
                    T.warpgroup_commit_batch()
                    T.warpgroup_wait(0)
                    T.barrier_arrive(v_is_free)
                    T.barrier_arrive(auxk_is_free)
                # Store final S
                if store_final_state:
                    for j_k, j_v in T.Parallel(DK, block_DV):
                        ht[bb, bh, j_k, bv * block_DV + j_v] = h_fragment[
                            j_k, perm_dv(j_v)
                        ]

            with T.ws(1):
                # Main Loop
                for i_s in T.serial(num_iters):
                    valid_seqs = T.min(
                        seq_end_idx - seq_start_idx - i_s * block_S, block_S
                    )
                    T.barrier_wait(qkgb_is_ready[i_s % 2], consumer_phase(i_s))
                    T.barrier_wait(h_is_ready, i_s % 2)
                    T.gemm(
                        q_shared[i_s % 2, :, :],
                        h_shared,
                        o_fragment,
                        clear_accum=True,
                        wg_wait=-1,
                    )
                    T.warpgroup_commit_batch()
                    for j_s in T.Parallel(block_S):
                        g_exp_shared[j_s] = T.exp2(g_shared[i_s % 2, j_s] * 1.442695)
                    T.barrier_arrive(g_exp_bar_is_ready)
                    T.barrier_wait(g_exp_bar_is_ready, i_s % 2)

                    # [STAGE 0] 1
                    # G = Lower(diag(g) @ I @ diag(1/g))
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        g_fragment[j_s, j_t] = (
                            g_shared[i_s % 2, j_s] - g_shared[i_s % 2, perm_s(j_t)]
                        )
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        g_fragment[j_s, j_t] = T.exp2(g_fragment[j_s, j_t] * 1.442695)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        g_fragment[j_s, j_t] = T.if_then_else(
                            j_s >= perm_s(j_t), g_fragment[j_s, j_t], 0.0
                        )
                    # Ag = G * Ar * b
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        p_fragment[j_s, j_t] = (
                            g_fragment[j_s, j_t]
                            * a_shared[i_s % 2, j_s, perm_s(j_t)]
                            * b_shared[i_s % 2, perm_s(j_t)]
                        )
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_shared[i_s % 2, j_s, perm_s(j_t)] = p_fragment[j_s, j_t]
                    T.lma_wait()
                    T.warpgroup_wait(0)
                    T.barrier_arrive(a_is_ready)

                    # [STAGE 0] 3
                    # O = Q @ S
                    T.gemm(
                        q_shared[i_s % 2, :, :],
                        k_shared[i_s % 2, :, :],
                        p_fragment,
                        transpose_B=True,
                        clear_accum=True,
                        wg_wait=-1,
                    )
                    T.warpgroup_commit_batch()
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        o_fragment[j_s, j_v] *= g_exp_shared[j_s] * scale
                    T.warpgroup_wait(0)
                    T.barrier_arrive(qkgb_is_free[i_s % 2])

                    # Pg = s * G * P
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        p_shared[j_s, perm_s(j_t)] = (
                            p_fragment[j_s, j_t] * scale * g_fragment[j_s, j_t]
                        )
                    T.lma_wait()
                    # [STAGE 0] 4
                    T.barrier_wait(vd_is_ready, i_s % 2)
                    # O += Pg @ Vd
                    T.gemm(
                        p_shared,  # [_, ]
                        vd_shared,
                        o_fragment,
                        clear_accum=False,
                        wg_wait=-1,
                    )
                    T.warpgroup_commit_batch()
                    T.barrier_wait(o_is_free, T.bitwise_xor(i_s % 2, 1))
                    T.warpgroup_wait(0)
                    # S2[S] O
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        o_shared[j_s, perm_dv(j_v)] = o_fragment[j_s, j_v]
                    T.lma_wait()
                    T.barrier_arrive(o_is_ready)

            with T.ws(2):
                if tx < 320:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(qkgb_is_free[i_s % 2], producer_phase(i_s))
                        load_left = seq_start_idx + i_s * block_S
                        load_right = load_left + block_S
                        if tx == 256:
                            T.copy(
                                q[batch_idx, load_left:load_right, bhg, 0:DK],
                                q_shared[i_s % 2, :, :],
                            )
                            T.copy(
                                a[batch_idx, load_left:load_right, bh, 0:block_S],
                                a_shared[i_s % 2, :, :],
                            )
                        for j_s, j_k in T.Parallel(block_S, DK):
                            T.copy(
                                k[batch_idx, load_left + perm_s(j_s), bhg, j_k],
                                k_shared[i_s % 2, j_s, j_k],
                                force_async_copy=True,
                                src_robust_desc=k_robust_desc,
                            )
                        T.copy(
                            g[batch_idx, load_left:load_right, bh],
                            g_shared[i_s % 2, :],
                            force_async_copy=True,
                            src_robust_desc=g_robust_desc,
                        )
                        T.copy(
                            b[batch_idx, load_left:load_right, bh],
                            b_shared[i_s % 2, :],
                            force_async_copy=True,
                            src_robust_desc=b_robust_desc,
                        )
                        T.ptx_commit_group()
                        T.ptx_wait_group(0)
                        T.barrier_arrive(qkgb_is_ready[i_s % 2])
                elif tx < 352:
                    if num_iters > 0:
                        for i_s in T.serial(num_iters - 1):
                            T.barrier_wait(auxk_is_free, T.bitwise_xor(i_s % 2, 1))
                            load_left = seq_start_idx + i_s * block_S
                            load_right = load_left + block_S
                            if tx == 320:
                                T.copy(
                                    k[batch_idx, load_left:load_right, bhg, :],
                                    aux_k_shared,
                                )
                            T.barrier_arrive(auxk_is_ready)

                        i_s = num_iters - 1
                        T.barrier_wait(auxk_is_free, T.bitwise_xor(i_s % 2, 1))
                        load_left = seq_start_idx + i_s * block_S
                        load_right = load_left + block_S
                        if load_right <= seq_end_idx:
                            if tx == 320:
                                T.copy(
                                    k[batch_idx, load_left:load_right, bhg, :],
                                    aux_k_shared,
                                )
                        else:
                            for j_s, j_k in T.Parallel(block_S, DK):
                                T.copy(
                                    k[batch_idx, load_left + j_s, bhg, j_k],
                                    aux_k_shared[j_s, j_k],
                                    force_async_copy=True,
                                    src_robust_desc=k_robust_desc,
                                )
                            T.ptx_commit_group()
                            T.ptx_wait_group(0)
                        T.barrier_arrive(auxk_is_ready)
                elif tx < 384:
                    for i_s in T.serial(num_iters):
                        load_left = seq_start_idx + i_s * block_S
                        load_right = load_left + block_S
                        T.barrier_wait(v_is_free, T.bitwise_xor(i_s % 2, 1))
                        if tx == 352:
                            T.copy(
                                v[
                                    batch_idx,
                                    load_left:load_right,
                                    bh,
                                    bv * block_DV : (bv + 1) * block_DV,
                                ],
                                v_shared,
                            )
                        T.barrier_arrive(v_is_ready)
            with T.ws(3):
                if num_iters > 0:
                    for i_s in T.serial(num_iters - 1):
                        T.barrier_wait(o_is_ready, i_s % 2)
                        store_left = seq_start_idx + i_s * block_S
                        store_right = store_left + block_S
                        if tx == 384:
                            T.copy(
                                o_shared,
                                o[
                                    batch_idx,
                                    store_left:store_right,
                                    bh,
                                    bv * block_DV : (bv + 1) * block_DV,
                                ],
                            )
                        T.tma_store_wait()
                        T.barrier_arrive(o_is_free)

                    i_s = num_iters - 1
                    store_left = seq_start_idx + i_s * block_S
                    valid_seqs = T.min(seq_end_idx - store_left, block_S)
                    T.barrier_wait(o_is_ready, i_s % 2)
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        if j_s < valid_seqs:
                            o[
                                batch_idx,
                                store_left + j_s,
                                bh,
                                bv * block_DV + j_v,
                            ] = o_shared[j_s, j_v]

                T.barrier_arrive(o_is_free)

    return tilelang_fused_chunk_gdn_prefill_kernel


def fused_chunk_gdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    output: torch.Tensor | None = None,
    output_state: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = False,
    output_o: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    scale = scale or K ** (-0.5)
    assert K == V == 128
    assert chunk_size == 64

    if cu_seqlens is None:
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_h else 0
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        seqlen_dtype = torch.int32
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, chunk_size).to(
            cu_seqlens.dtype
        )
        num_chunks = chunk_offsets[-1].item() if output_h else 0
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    use_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = torch.empty(
            (real_batch_size, H, K, V), dtype=torch.float32, device=k.device
        )
    h = torch.empty((batch_size, num_chunks, H, K, V), dtype=k.dtype, device=k.device)

    if output is None:
        o = torch.empty_like(v)
    else:
        if output.shape != v.shape:
            raise ValueError(f"Expected output shape {v.shape}, got {output.shape}.")
        if output.dtype != v.dtype:
            raise ValueError(f"Expected output dtype {v.dtype}, got {output.dtype}.")
        if output.device != v.device:
            raise ValueError(f"Expected output device {v.device}, got {output.device}.")
        o = output

    final_state_shape = (real_batch_size, H, K, V)
    if output_state is None:
        final_state = torch.empty(
            final_state_shape, dtype=torch.float32, device=k.device
        )
    else:
        if output_state.shape != final_state_shape:
            raise ValueError(
                f"Expected output_state shape {final_state_shape}, got {output_state.shape}."
            )
        if output_state.dtype != torch.float32:
            raise ValueError(
                f"Expected output_state dtype torch.float32, got {output_state.dtype}."
            )
        if output_state.device != k.device:
            raise ValueError(
                f"Expected output_state device {k.device}, got {output_state.device}."
            )
        final_state = output_state

    if real_batch_size * H * 2 < TARGET_NUM_CTAS:
        block_DV = 64
    else:
        block_DV = 128
    # TODO: fix panic when block_DV = 128!
    block_DV = 64
    dv_tiles = math.ceil(V / block_DV)
    total_ctas = real_batch_size * H * dv_tiles
    waves_at_one_cta_per_sm = math.ceil(total_ctas / MULTI_PROCESSOR_COUNT)
    smem_stats = _estimate_prefill_smem_stats(
        chunk_size=chunk_size,
        K=K,
        block_DV=block_DV,
        qkva_itemsize=q.element_size(),
    )
    _LOGGER.debug(
        "[gdn_prefill debug] "
        f"batch_size={batch_size} real_batch_size={real_batch_size} "
        f"num_tokens={num_tokens} H={H} Hg={Hg} K={K} V={V} "
        f"chunk_size={chunk_size} is_varlen={is_varlen} "
        f"selector={real_batch_size * H * 2}/{TARGET_NUM_CTAS} "
        f"block_DV={block_DV} dv_tiles={dv_tiles} "
        f"total_ctas={total_ctas} "
        f"waves_at_1cta_per_sm={waves_at_one_cta_per_sm} "
        f"estimated_total_smem={smem_stats.total_bytes}B/{smem_stats.total_bytes / 1024:.1f}KiB "
        f"estimated_dynamic_smem={smem_stats.dynamic_bytes}B/{smem_stats.dynamic_bytes / 1024:.1f}KiB "
        f"estimated_static_smem={smem_stats.static_bytes}B/{smem_stats.static_bytes / 1024:.1f}KiB"
    )

    tilelang_fused_chunk_gdn_prefill_kernel = tilelang_fused_chunk_gdn_prefill(
        H,
        Hg,
        K,
        V,
        chunk_size,
        scale,
        qkva_dtype=q.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        h_dtype=h.dtype,
        o_dtype=o.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        is_varlen=is_varlen,
        block_DV=block_DV,
    )
    tilelang_fused_chunk_gdn_prefill_kernel(
        q,
        k,
        v,
        a,
        g,
        b,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        o,
        h,
        final_state,
    )

    if not output_final_state:
        final_state = None
    if not output_h:
        h = None
    if not output_o:
        o = None

    return o, h, final_state


if __name__ == "__main__":
    tilelang_fused_chunk_gdn_prefill_kernel = tilelang_fused_chunk_gdn_prefill(
        1,
        1,
        128,
        128,
        64,
        1,
        qkva_dtype=torch.float16,
        g_dtype=torch.float32,
        b_dtype=torch.float32,
        h0_dtype=torch.float32,
        ht_dtype=torch.float32,
        h_dtype=torch.float32,
        o_dtype=torch.float16,
        seqlen_dtype=torch.int32,
        accum_dtype="float32",
        use_initial_state=True,
        store_final_state=True,
        is_varlen=True,
        block_DV=128,
    )
