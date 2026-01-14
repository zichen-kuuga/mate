#pragma once

#include <cstdint>

namespace mate::attention::fmha {

struct TileSchedulerArguments {
  int32_t const         num_blocks;
  int32_t const         num_head;
  int32_t const         num_batch;
  int32_t const         num_splits;
  int32_t const         qhead_per_khead;
  int32_t const         seqlen_q;
  int32_t const         seqlen_k;
  int32_t const         headdim;
  int32_t const         headdim_v;
  int32_t const         element_size;
  uint32_t const* const cu_seqlens = nullptr;
  uint32_t const* const seqused    = nullptr;
};

template <bool HasCuseqlensQ, bool HasSequsedQ, bool PackGQA, int TileM, bool IsSplit>
struct SingleTileScheduler {
  using Arguments = TileSchedulerArguments;

  struct Params {
    int32_t const         num_blocks;
    int32_t const         num_head;
    int32_t const         num_batch;
    int32_t const         num_splits;
    int32_t const         qhead_per_khead;
    mutlass::FastDivmod   nsplits_divmod;
    int32_t               seqlen_q;
    uint32_t const* const cu_seqlens;
    uint32_t const* const seqused;
  };

  static Params to_underlying_arguments(TileSchedulerArguments const& args) {
    return Params{.num_blocks      = args.num_blocks,
                  .num_head        = args.num_head,
                  .num_batch       = args.num_batch,
                  .num_splits      = args.num_splits,
                  .qhead_per_khead = args.qhead_per_khead,
                  .nsplits_divmod  = mutlass::FastDivmod(!IsSplit ? 1 : args.num_splits),
                  .seqlen_q        = args.seqlen_q,
                  .cu_seqlens      = args.cu_seqlens,
                  .seqused         = args.seqused};
  }

  static dim3 get_grid_shape(Params const& params, int num_mp) {
    return {static_cast<uint32_t>(params.num_blocks),
            static_cast<uint32_t>((IsSplit ? 1 : params.num_splits) * params.num_head),
            static_cast<uint32_t>(params.num_batch)};
  }

  struct WorkTileInfo {
    int32_t block_idx = 0;
    int32_t head_idx  = 0;
    int32_t batch_idx = 0;
    int32_t split_idx = 0;

    MUTLASS_DEVICE
    bool is_valid(Params const& params) const {
      return batch_idx >= 0;
    }

    MUTLASS_DEVICE
    mute::tuple<int32_t, int32_t, int32_t, int32_t> get_block_coord(Params const& params) const {
      return {block_idx, head_idx, batch_idx, !IsSplit ? 0 : split_idx};
    }
  };

  MUTLASS_DEVICE
  WorkTileInfo get_initial_work(Params const& params) const {
    WorkTileInfo work_info{
        static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y), static_cast<int32_t>(blockIdx.z), 0};

    if constexpr (IsSplit) {
      int32_t split_idx;
      work_info.batch_idx = params.nsplits_divmod.divmod(split_idx, work_info.batch_idx);
      work_info.split_idx = split_idx;
    }
    bool is_valid_tile = true;
    if constexpr (HasCuseqlensQ || HasSequsedQ) {
      uint32_t seqlen = HasCuseqlensQ
                            ? (params.cu_seqlens[work_info.batch_idx + 1] - params.cu_seqlens[work_info.batch_idx])
                        : HasSequsedQ ? params.seqused[work_info.batch_idx]
                                      : params.seqlen_q;
      if constexpr (PackGQA) {
        seqlen *= params.qhead_per_khead;
      }
      is_valid_tile = work_info.block_idx * TileM < seqlen;
    }
    work_info.batch_idx = is_valid_tile ? work_info.batch_idx : -1;
    return work_info;
  }

  MUTLASS_DEVICE
  WorkTileInfo get_next_work(Params const& params, WorkTileInfo const& current_work) const {
    return {0, 0, -1, 0};
  }
};

}  // namespace mate::attention::fmha
