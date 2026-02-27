import torch
from typing import Optional
import math
from jinja2 import Template
from functools import lru_cache
from itertools import product

try:
    import tvm_ffi.cpp
    from tvm_ffi.module import Module
except ImportError:
    pass

import hashlib
import json

from . import env as jit_env


dtype_torch2mutlass_map = {
    torch.float16: "half_t",
    torch.bfloat16: "bfloat16_t",
}


kern = Template("""

#include <mute/tensor.hpp>

#include <mutlass/mutlass.h>
#include <mutlass/device_kernel.h>

#include "mate/attention/fmha/fmha.hpp"
#include "mate/attention/fmha/fmha_fwd_kernel.hpp"
#include "mate/attention/fmha/mp31_fmha_fwd_tme_warpspecialized.hpp"
#include "mate/attention/fmha/epilogue_fwd.hpp"
#include "mate/attention/fmha/tile_scheduler.hpp"

using namespace mute;
using namespace tvm;
using namespace mutlass;

void {{ func_name }} (
  ffi::TensorView q,
  ffi::TensorView k,
  ffi::TensorView v,
  ffi::Optional<ffi::TensorView> cu_seqlens_q,
  ffi::Optional<ffi::TensorView> cu_seqlens_k,
  ffi::Optional<ffi::TensorView> seqused_q,
  ffi::Optional<ffi::TensorView> seqused_k,
  ffi::Optional<ffi::TensorView> page_table,
  ffi::Optional<int> max_seqlen_q,
  float const softmax_scale,
  int const window_size_left,
  int const window_size_right,
  ffi::Optional<ffi::TensorView> learnable_sink,
  ffi::TensorView out,
  ffi::TensorView lse
) {
  // FMHA config
  constexpr bool HasCuseqlensQ = {{ 'true' if has_cu_seqlens_q else 'false' }};
  constexpr bool HasCuseqlensK = {{ 'true' if has_cu_seqlens_k else 'false' }};
  constexpr bool HasSequsedQ = {{ 'true' if has_seqused_q else 'false' }};
  constexpr bool HasSequsedK = {{ 'true' if has_seqused_k else 'false' }};
  constexpr bool PagedKV = {{ 'true' if paged_kv else 'false' }};
  constexpr bool HasSoftcap = {{ 'true' if has_softcap else 'false' }};
  constexpr bool HasLearnableSink = {{ 'true' if has_learnable_sink else 'false' }};
  constexpr bool IsCausal = {{ 'true' if is_causal else 'false' }};
  constexpr bool IsLocal = {{ 'true' if is_local else 'false' }};
  constexpr int HeadRatio = {{ head_ratio }};
  constexpr bool UseLsuKV = {{ 'true' if use_lsu_kv else 'false' }};

  constexpr int TileM = {{ tile_m }};
  constexpr int TileN = {{ tile_n }};
  constexpr int HeadDimQK = {{ head_dim_qk }};
  constexpr int HeadDimVO = {{ head_dim_vo }};
  constexpr int StagesK = {{ stages_k }};
  constexpr int StagesV = {{ stages_v }};
  constexpr int NumQKConsumers = {{ consumers_qk }};
  constexpr int NumPVConsumers = {{ consumers_pv }};
  constexpr bool IsPackGQA = {{ 'true' if is_packgqa else 'false' }};
  constexpr bool IsSplit = false;
  constexpr bool IsEvenHeadDim = {{ 'true' if is_even_headdim else 'false' }};

  using Element = {{ element }};
  using ElementAccumulator = float;

  using TileShape = Shape<Int<TileM>, Int<TileN>, Int<HeadDimQK>>;

  using CollectiveMainloop =
    mate::attention::fmha::Mp31FmhaFwdTmeWarpSpecialized<Element,
                                                         ElementAccumulator,
                                                         TileShape,
                                                         StagesK,
                                                         StagesV,
                                                         HeadDimVO,
                                                         NumQKConsumers,
                                                         HasCuseqlensQ,
                                                         HasCuseqlensK,
                                                         HasSequsedQ,
                                                         HasSequsedK,
                                                         PagedKV,
                                                         UseLsuKV,
                                                         IsCausal,
                                                         IsLocal,
                                                         HasLearnableSink,
                                                         HasSoftcap,
                                                         HeadRatio,
                                                         IsPackGQA,
                                                         NumPVConsumers>;
  using CollectiveEpilogue =
    mate::attention::fmha::CollectiveEpilogueFwd<Element,
                                                 CollectiveMainloop::TileShapePDV,
                                                 HasCuseqlensQ,
                                                 HasSequsedQ,
                                                 IsPackGQA,
                                                 CollectiveMainloop::NumMmaThreads,
                                                 IsEvenHeadDim,
                                                 HeadRatio>;





  using TileScheduler = mate::attention::fmha::SingleTileScheduler<HasCuseqlensQ,
                                                                   HasSequsedQ,
                                                                   IsPackGQA,
                                                                   TileM,
                                                                   IsSplit>;

  using Kernel = mate::attention::fmha::FmhaFwdKernelWarpSpecialized<
    CollectiveMainloop,
    CollectiveEpilogue,
    TileScheduler>;

  int const num_head = static_cast<int>(q.size(-2));
  int const num_head_kv = static_cast<int>(k.size(-2));
  int const batch_size = static_cast<int>(HasCuseqlensQ ? cu_seqlens_q.value().size(0) - 1 : q.size(0));
  int const seqlen_q = static_cast<int>(HasCuseqlensQ ? max_seqlen_q.value() : q.size(1));
  int const max_num_pages_per_seq = PagedKV ? page_table.value().size(1) : 1;
  int const num_pages = PagedKV ? static_cast<int>(k.size(0)) : 0;
  int const page_size = PagedKV ? static_cast<int>(k.size(1)) : 1;
  int const seqlen_k = PagedKV ? max_num_pages_per_seq * page_size : static_cast<int>(k.size(1));
  int const total_q = static_cast<int>(HasCuseqlensQ ? q.size(0) : batch_size * q.size(1));
  int const total_k = static_cast<int>(HasCuseqlensK ? k.size(0) : batch_size * k.size(1));
  int const headdim = static_cast<int>(q.size(-1));
  int const headdim_rounded = mate::attention::fmha::round_up_headdim(headdim);
  int const headdim_v = static_cast<int>(v.size(-1));
  int const headdim_v_rounded = mate::attention::fmha::round_up_headdim(headdim_v);

  // Set Params
  mate::attention::fmha::FmhaFwdParams params {
     // QKV params
    .q_ptr = q.data_ptr(),
    .k_ptr = k.data_ptr(),
    .v_ptr = v.data_ptr(),
    .q_batch_stride = HasCuseqlensQ ? 0 : q.stride(0),
    .k_batch_stride = HasCuseqlensK ? 0 : k.stride(0),
    .v_batch_stride = HasCuseqlensK ? 0 : v.stride(0),
    .q_row_stride = q.stride(-3),
    .k_row_stride = k.stride(-3),
    .v_row_stride = v.stride(-3),
    .q_head_stride = q.stride(-2),
    .k_head_stride = k.stride(-2),
    .v_head_stride = v.stride(-2),
    .v_dim_stride = v.stride(-1),
    .h = num_head,
    .h_k = num_head_kv,

    // Output
    .o_ptr = out.data_ptr(),
    .o_batch_stride = HasCuseqlensQ ? 0 : out.stride(0),
    .o_row_stride = out.stride(-3),
    .o_head_stride = out.stride(-2),

    // LSE
    .softmax_lse_ptr = lse.data_ptr(),
    .lse_batch_stride = HasCuseqlensQ ? 0 : lse.stride(0),
    .lse_head_stride = lse.stride(-2),

    // Shape params
    .b = batch_size,
    .seqlen_q = seqlen_q,
    .seqlen_k = seqlen_k,
    .total_q = total_q,
    .total_k = total_k,
    .d = headdim,
    .d_rounded = headdim_rounded,
    .dv = headdim_v,
    .dv_rounded = headdim_v_rounded,

    // Scale factor
    .scale_softmax = softmax_scale,

    // Ragged params
    .cu_seqlens_q = HasCuseqlensQ ? static_cast<uint32_t*>(cu_seqlens_q.value().data_ptr()) : nullptr,
    .cu_seqlens_k = HasCuseqlensK ? static_cast<uint32_t*>(cu_seqlens_k.value().data_ptr()) : nullptr,
    .seqused_q = HasSequsedQ ? static_cast<uint32_t*>(seqused_q.value().data_ptr()) : nullptr,
    .seqused_k = HasSequsedK ? static_cast<uint32_t*>(seqused_k.value().data_ptr()) : nullptr,

    // Learnable Sink
    .learnable_sink_ptr =  HasLearnableSink ? learnable_sink.value().data_ptr() : nullptr,

    // Paged parms
    .page_table = PagedKV ? static_cast<int*>(page_table.value().data_ptr()) : nullptr,
    .page_table_batch_stride = page_table.value().stride(0),
    .page_size = page_size,
    .num_pages = num_pages,

    .num_splits = 1,
  };

  // std::cout << params << std::endl;


  // Set Mainloop Args
  typename CollectiveMainloop::Arguments mainloop_args {
     // QKV Args
    .ptr_Q = static_cast<Element const*>(params.q_ptr),
    .shape_Q = {HasCuseqlensQ ? params.total_q : params.seqlen_q, params.d, params.h, HasCuseqlensQ ? 1 : params.b},
    .stride_Q = {params.q_row_stride, _1{}, params.q_head_stride, HasCuseqlensQ ? 0 : params.q_batch_stride},
    .ptr_K = static_cast<Element*>(params.k_ptr),
    .shape_K = {PagedKV ? params.page_size : (HasCuseqlensK ? params.total_k : params.seqlen_k), params.d, params.h_k,
                PagedKV ? params.num_pages : (HasCuseqlensK ? 1 : params.b)}, // FIXME: change batch if kv_batch is different
    .stride_K = {params.k_row_stride, _1{}, params.k_head_stride, HasCuseqlensK ? 0 : params.k_batch_stride},
    .ptr_V = static_cast<Element*>(params.v_ptr),
    .headdim_V = params.dv,
    .stride_V = {params.v_row_stride, _1{}, params.v_head_stride, HasCuseqlensK ? 0 : params.v_batch_stride},

    // AppendKV
    // Rotary

    // PageTable Args
    .ptr_pagetable = params.page_table,
    .shape_pagetable = {params.b, PagedKV ? params.seqlen_k / params.page_size : 0},
    .stride_pagetable = {params.page_table_batch_stride, _1{}},

    // Scale
    .softmax_scale = params.scale_softmax,

    // LocalMask
    .window_size_left = window_size_left,
    .window_size_right = window_size_right,

    // Sink Tensor
    .ptr_learnable_sink = static_cast<Element const*>(params.learnable_sink_ptr),

    .cu_seqlens_q = static_cast<uint32_t const*>(params.cu_seqlens_q),
    .cu_seqlens_k = static_cast<uint32_t const*>(params.cu_seqlens_k),
    .seqused_q = static_cast<uint32_t const*>(params.seqused_q),
    .seqused_k = static_cast<uint32_t const*>(params.seqused_k),
  };

  typename CollectiveEpilogue::Arguments epilogue_args {
    .ptr_O = static_cast<Element*>(params.o_ptr),
    .shape_O = {HasCuseqlensQ ? params.total_q : params.seqlen_q, params.dv, params.h, HasCuseqlensQ ? 1 : params.b, params.num_splits},
    .stride_O = {params.o_row_stride, _1{}, params.o_head_stride, HasCuseqlensQ ? 0 : params.o_batch_stride, 0},
    .ptr_O_partial = static_cast<float*>(params.oaccum_ptr),
    .stride_O_partial = {params.oaccum_row_stride, _1{}, params.oaccum_head_stride, HasCuseqlensQ ? 0 : params.oaccum_batch_stride, params.oaccum_split_stride},

    .ptr_LSE = static_cast<float*>(params.softmax_lse_ptr),
    .stride_LSE = {_1{}, params.lse_head_stride, HasCuseqlensQ ? 0 : params.lse_batch_stride, 0},
    .ptr_LSE_partial = static_cast<float*>(params.softmax_lseaccum_ptr),
    .stride_LSE_partial = {_1{}, params.lseaccum_head_stride, HasCuseqlensQ ? 0 : params.lseaccum_batch_stride, params.lseaccum_split_stride},
    .nheads_kv = params.h_k,
    .cu_seqlens = static_cast<uint32_t const*>(params.cu_seqlens_q),
    .seqused = static_cast<uint32_t const*>(params.seqused_q),
  };

  typename TileScheduler::Arguments scheduler_args {
    .num_blocks = mutlass::ceil_div(params.seqlen_q * (IsPackGQA ? HeadRatio : 1), TileM),
    .num_head = IsPackGQA ? params.h_k : params.h,
    .num_batch = params.b,
    .num_splits = 1,
    .qhead_per_khead = HeadRatio,
    .seqlen_q = params.seqlen_q,
    .seqlen_k = params.seqlen_k,
    .headdim = params.d,
    .headdim_v = params.dv,
    .element_size = sizeof(Element),
    .cu_seqlens = params.cu_seqlens_q,
    .seqused = params.seqused_q
  };

  typename Kernel::Arguments kernel_arguments {
    .mainloop = mainloop_args,
    .epilogue = epilogue_args,
    .scheduler = scheduler_args,
  };

  typename Kernel::Params kernel_params = Kernel::to_underlying_arguments(kernel_arguments);

  int mp_count = mutlass::KernelHardwareInfo::query_device_multiprocessor_count();

  musaStream_t stream = static_cast<musaStream_t>(TVMFFIEnvGetStream(q.device().device_type, q.device().device_id));
  dim3 grid_dim = TileScheduler::get_grid_shape(kernel_params.scheduler, mp_count);
  mutlass::device_kernel<Kernel><<<grid_dim, Kernel::MaxThreadsPerBlock, Kernel::SharedStorageSize, stream>>>(kernel_params);
}

""")


def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


@lru_cache
def _roundup_headdim(headdim: int, headdim_v: int):
    # round up headdim
    if headdim <= 64:
        headdim = 64
    elif headdim <= 128:
        headdim = 128
    elif headdim <= 192:
        headdim = 192
    elif headdim <= 256:
        headdim = 256
    elif headdim <= 384:
        headdim = 384
    else:
        headdim = 512

    if headdim_v <= 64:
        headdim_v = 64
    elif headdim_v <= 128:
        headdim_v = 128
    elif headdim_v <= 192:
        headdim_v = 192
    elif headdim_v <= 256:
        headdim_v = 256
    elif headdim_v <= 384:
        headdim_v = 384
    else:
        headdim_v = 512

    return (headdim, headdim_v)


@lru_cache
def _get_kernel_config(headdim: int, headdim_v: int, small_m: bool):
    headdim, headdim_v = _roundup_headdim(headdim, headdim_v)

    # Adhoc for decode case judgement (max_seqlen_q * head_ratio <= 32)
    decode_phase = small_m

    if headdim == 128 and headdim_v == 128:
        tile_m = 256 if not decode_phase else 32
        tile_n = 64
        stages_k = 2
        stages_v = 2
        consumers_qk = 4 if not decode_phase else 1
        consumers_pv = consumers_qk
    elif headdim == 256 and headdim_v == 256:
        tile_m = 192 if not decode_phase else 32
        tile_n = 64
        stages_k = 1 if not decode_phase else 2
        stages_v = 1 if not decode_phase else 2
        consumers_qk = 3 if not decode_phase else 1
        consumers_pv = consumers_qk
    elif headdim == 384 and headdim_v == 384:
        tile_m = 64
        tile_n = 64
        stages_k = 1
        stages_v = 1
        consumers_qk = 1
        consumers_pv = consumers_qk
    else:
        assert False, f"Add config for headdim {headdim}-{headdim_v}"

    return (
        tile_m,
        tile_n,
        stages_k,
        stages_v,
        headdim,
        headdim_v,
        consumers_qk,
        consumers_pv,
    )


# AOT configs
FMHA_AOT_SET = set()

aot_config_options = {
    "has_cu_seqlens_q": [False, True],
    "has_cu_seqlens_k": [False],
    "has_seqused_q": [False],
    "has_seqused_k": [True],
    "paged_kv": [True],
    "has_softcap": [False],
    "has_learnable_sink": [False],
    "is_local": [False, True],
    "is_causal": [False, True],
    "is_packgqa": [False, True],
    "head_ratio": [1, 2, 4, 5, 8, 12, 16],
    "headdim": [(128, 128), (256, 256)],
    "use_lsu_kv": [False, True],
    "element": [dtype_torch2mutlass_map[x] for x in [torch.bfloat16]],
    # aux info
    "small_m": [False, True],
}


def _create_aot_set():
    keys = list(aot_config_options.keys())
    values = list(aot_config_options.values())
    configs = list(product(*values))

    for config_vals in configs:
        current_config = dict(zip(keys, config_vals))

        head_dim, head_dim_v = current_config["headdim"]

        if current_config["is_local"] and current_config["is_causal"]:
            continue

        (
            tile_m,
            tile_n,
            stages_k,
            stages_v,
            headdim_rounded,
            headdim_v_rounded,
            consumers_qk,
            consumers_pv,
        ) = _get_kernel_config(head_dim, head_dim_v, small_m=current_config["small_m"])

        render_config = {
            "has_cu_seqlens_q": current_config["has_cu_seqlens_q"],
            "has_cu_seqlens_k": current_config["has_cu_seqlens_k"],
            "has_seqused_q": current_config["has_seqused_q"],
            "has_seqused_k": current_config["has_seqused_k"],
            "paged_kv": current_config["paged_kv"],
            "has_softcap": current_config["has_softcap"],
            "has_learnable_sink": current_config["has_learnable_sink"],
            "is_local": current_config["is_local"],
            "is_causal": current_config["is_causal"],
            "is_packgqa": current_config["is_packgqa"],
            "head_ratio": current_config["head_ratio"],
            "element": current_config["element"],
            "use_lsu_kv": current_config["use_lsu_kv"],
            "tile_m": tile_m,
            "tile_n": tile_n,
            "stages_k": stages_k,
            "stages_v": stages_v,
            "head_dim_qk": headdim_rounded,
            "head_dim_vo": headdim_v_rounded,
            "consumers_qk": consumers_qk,
            "consumers_pv": consumers_pv,
            "is_even_headdim": headdim_v_rounded == head_dim_v,
        }

        uri = hashlib.sha256(
            json.dumps(render_config, sort_keys=True).encode()
        ).hexdigest()

        dispatch_name = f"fmha_fwd_{uri}"

        FMHA_AOT_SET.add(dispatch_name)


_create_aot_set()


def _fmha_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    softcap: Optional[float] = None,
    window_size_left: Optional[int] = None,
    window_size_right: Optional[int] = None,
    learnable_sink: Optional[torch.Tensor] = None,
    packgqa: Optional[bool] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
):
    q, k, v = [maybe_contiguous(t) for t in (q, k, v)]
    num_head, head_dim = q.shape[-2:]

    if cu_seqlens_q is None:
        batch_size, seqlen_q = q.shape[:2]
        total_q = batch_size * seqlen_q
    else:
        assert max_seqlen_q is not None
        batch_size = cu_seqlens_q.shape[0] - 1
        seqlen_q = max_seqlen_q
        total_q = q.shape[0]

    if page_table is not None:
        assert cu_seqlens_k is None, "page_table is not supported with cu_seqlens_k"
        assert page_table.dtype == torch.int32, "page_table must be int32"
        assert page_table.stride(-1) == 1, "page_table must be contiguous"
        max_num_pages_per_seq = page_table.shape[1]
        assert page_table.shape == (batch_size, max_num_pages_per_seq)
        num_pages, page_size = k.shape[:2]
        assert page_size <= 64, "page size must be <= 64 now"
        seqlen_k = num_pages * page_size
    else:
        seqlen_k = k.shape[-3]
        num_pages, page_size = 0, 1

    num_head_kv = k.shape[-2]
    head_dim_v = v.shape[-1]

    if cu_seqlens_k is None:
        if page_table is None:
            assert k.shape == (batch_size, seqlen_k, num_head_kv, head_dim)
            assert v.shape == (batch_size, seqlen_k, num_head_kv, head_dim_v)
        else:
            assert k.shape == (num_pages, page_size, num_head_kv, head_dim)
            assert v.shape == (num_pages, page_size, num_head_kv, head_dim_v)
    else:
        assert k.shape == (seqlen_k, num_head_kv, head_dim)
        assert v.shape == (seqlen_k, num_head_kv, head_dim_v)
        assert cu_seqlens_k.shape == (batch_size + 1,), (
            "cu_seqlens_k must have shape (batch_size + 1,)"
        )

    if cu_seqlens_q is not None:
        assert cu_seqlens_q.shape == (batch_size + 1,), (
            "cu_seqlens_q must have shape (batch_size + 1,)"
        )

    assert seqused_q is None or seqused_q.shape == (batch_size,), (
        "seqused_q must have shape (batch_size,)"
    )
    assert seqused_k is None or seqused_k.shape == (batch_size,), (
        "seqused_k must have shape (batch_size,)"
    )

    assert q.dtype in [torch.float16, torch.bfloat16], (
        "inputs must be float16 or bfloat16"
    )
    assert q.dtype == k.dtype == v.dtype, "inputs must have the same dtype"
    for t in [cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k]:
        if t is not None:
            assert t.dtype == torch.int32, (
                "cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k must be int32"
            )
            assert t.stride(0) == 1, (
                "cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k must be contiguous"
            )

    if learnable_sink is not None:
        assert learnable_sink.shape == (num_head,)
        assert learnable_sink.dtype == torch.bfloat16, "learnable_sink must be bfloat16"

    assert all(
        t is None or t.is_musa
        for t in (
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            page_table,
            learnable_sink,
        )
    ), "inputs must be on MUSA device"

    assert num_head % num_head_kv == 0, "num_head must be divisible by num_head_kv"

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    if softcap == 0.0:
        softcap = None

    qhead_per_kvhead = num_head // num_head_kv

    local = False
    if window_size_left is not None and window_size_right is not None:
        if window_size_left >= 0 and window_size_right >= 0:
            local = True
    if causal:
        local = False
    if not local:
        window_size_left = -1
        window_size_right = -1

    out_torch_dtype = q.dtype
    q_batch_seqlen_shape = (
        (batch_size, seqlen_q) if cu_seqlens_q is None else (total_q,)
    )
    lse_shape = (
        (batch_size, num_head, seqlen_q)
        if cu_seqlens_q is None
        else (num_head, total_q)
    )

    if out is None:
        out = torch.empty(
            *q_batch_seqlen_shape,
            num_head,
            head_dim_v,
            dtype=out_torch_dtype,
            device=q.device,
        )
    else:
        assert out.shape == (*q_batch_seqlen_shape, num_head, head_dim_v)
        assert out.dtype == out_torch_dtype
        assert out.device == q.device

    if lse is None:
        lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
    else:
        assert lse.shape == lse_shape
        assert lse.dtype == torch.float32
        assert lse.device == q.device

    # adhoc judgement
    max_q_per_hr = max_seqlen_q * qhead_per_kvhead
    enable_packgqa = max_q_per_hr <= 32

    (
        tile_m,
        tile_n,
        stages_k,
        stages_v,
        headdim_rounded,
        headdim_v_rounded,
        consumers_qk,
        consumers_pv,
    ) = _get_kernel_config(head_dim, head_dim_v, enable_packgqa)

    packgqa = enable_packgqa if packgqa is None else packgqa

    constexpr_dict = {
        "has_cu_seqlens_q": cu_seqlens_q is not None,
        "has_cu_seqlens_k": cu_seqlens_k is not None,
        "has_seqused_q": seqused_q is not None,
        "has_seqused_k": seqused_k is not None,
        "paged_kv": page_table is not None,
        "has_softcap": softcap is not None,
        "has_learnable_sink": learnable_sink is not None,
        "is_local": local,
        "is_causal": causal,
        "is_packgqa": packgqa,
        "head_ratio": qhead_per_kvhead,
        "element": dtype_torch2mutlass_map[q.dtype],
        "use_lsu_kv": page_table is not None and page_size < 64,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "stages_k": stages_k,
        "stages_v": stages_v,
        "head_dim_qk": headdim_rounded,
        "head_dim_vo": headdim_v_rounded,
        "consumers_qk": consumers_qk,
        "consumers_pv": consumers_pv,
        "is_even_headdim": headdim_v_rounded == head_dim_v,
    }

    uri = hashlib.sha256(
        json.dumps(constexpr_dict, sort_keys=True).encode()
    ).hexdigest()

    dispatch_name = f"fmha_fwd_{uri}"

    if dispatch_name in FMHA_AOT_SET:
        mod: Module = tvm_ffi.load_module(jit_env.MATE_AOT_DIR / "fmha_fwd_aot.so")  # type: ignore[no-redef]
    else:
        constexpr_dict["func_name"] = dispatch_name
        mod = tvm_ffi.cpp.load_inline(
            name="fmha_fwd",
            musa_sources=kern.render(constexpr_dict),
            functions=[dispatch_name],
            extra_include_paths=[
                jit_env.MATE_INCLUDE_DIR.as_posix(),
                jit_env.MUTLASS_INCLUDE_DIR.as_posix(),
            ],
            extra_ldflags=["-lmusa"],
            extra_musa_cflags=[
                "-Od3",
                "-DNDEBUG",
                "-fno-strict-aliasing",
                "-fno-signed-zeros",
                "-mllvm",
                "-mtgpu-load-cluster-mutation=1",
                "-mllvm",
                "--num-dwords-of-load-in-mutation=64",
                # "-mllvm",
                # "--mtgpu-enable-extend-live-range=1",
                # "-mllvm",
                # "--mtgpu-extend-liverange-sl=1",
            ],
        )

    fmha_fwd_impl = mod.get_function(dispatch_name)

    fmha_fwd_impl(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        page_table,
        max_seqlen_q,
        softmax_scale,
        window_size_left,
        window_size_right,
        learnable_sink,
        out,
        lse,
    )

    # TODO: for load balance
    out_accum = None
    lse_accum = None

    return (out, lse, out_accum, lse_accum) if return_lse else (out, out_accum)


if __name__ == "__main__":
    batch_size = 1
    seqlen_q = 256
    total_q = batch_size * seqlen_q

    headdim = 128
    headdim_v = 128
    num_head = 1
    num_head_kv = 1

    num_pages = 8
    page_size = 64

    device = "musa"

    torch.manual_seed(1234)

    q = torch.randn(total_q, num_head, headdim, dtype=torch.float16, device=device)
    k = torch.randn(
        num_pages, page_size, num_head_kv, headdim, dtype=torch.float16, device=device
    )
    v = torch.randn(
        num_pages, page_size, num_head_kv, headdim_v, dtype=torch.float16, device=device
    )

    cu_seqlens_q = (
        torch.arange(batch_size + 1, dtype=torch.int32, device=device) * seqlen_q
    )

    seqused_k = torch.tensor([3], dtype=torch.int32, device=device)

    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).reshape(
        batch_size, -1
    )

    _fmha_fwd(
        q,
        k,
        v,
        cu_seqlens_q,
        seqused_k=seqused_k,
        page_table=page_table,
        max_seqlen_q=seqlen_q,
    )
