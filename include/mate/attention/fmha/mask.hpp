#pragma once

#include <mute/tensor.hpp>

#include "utils.hpp"

namespace mate::attention::fmha {

using namespace mute;

namespace detail {

template <class TileMN, class ThrMMA>
MUTLASS_HOST_DEVICE auto make_identity_tensor_acc_qk(TileMN const& tile_mn, ThrMMA const& thr_mma) {
  Tensor cS      = make_identity_tensor(TileMN{});
  Tensor tScS    = thr_mma.partition_C(cS);
  Tensor tScS_mn = make_tensor(tScS.data(), layout_acc_mn(thr_mma, tScS.layout()));

  return tScS_mn;
}

}  // namespace detail

template <class TiledMmaQK,
          class SeqlenInfo,
          int  TileM,
          int  TileN,
          int  HeadRatio,
          bool IsPackGQA,
          bool IsCausal,
          bool IsLocal>
struct Mask {
  static_assert(!(IsCausal && IsLocal), "IsCausal and IsLocal cannot be both true");

  using Element = float;
  using TileMN  = Shape<Int<TileM>, Int<TileN>>;

  using ThrMMAQK  = decltype(TiledMmaQK{}.get_thread_slice(0));
  using ThrMMAQK0 = decltype(TiledMmaQK{}.get_thread_slice(_0{}));

  using IndexTensor = decltype(detail::make_identity_tensor_acc_qk(TileMN{}, ThrMMAQK{}));

  int seqlen_k_limit_base;
  int causal_limit_base;
  int local_limit_left_base;
  int local_limit_right_base;
  int sink_limit_base;

  int mma_thread_idx;

  ThrMMAQK    thr_mma_qk;
  IndexTensor tScS_mn;

  MUTLASS_DEVICE
  Mask(int const         mma_thread_idx_,
       SeqlenInfo const& seqlen_info,
       int const         window_size_left,
       int const         window_size_right,
       int const         sink_token_length) {
    auto thr_mma_qk_ = TiledMmaQK{}.get_thread_slice(mma_thread_idx_);

    Tensor tScS_mn_ = detail::make_identity_tensor_acc_qk(TileMN{}, thr_mma_qk_);

    seqlen_k_limit_base = seqlen_info.seqlen_k - get<1>(tScS_mn_(_0{}, _0{}));

    causal_limit_base = seqlen_info.seqlen_k - seqlen_info.seqlen_q - get<1>(tScS_mn_(_0{}, _0{})) + 1;

    local_limit_left_base  = causal_limit_base - window_size_left - 1;
    local_limit_right_base = causal_limit_base + window_size_right;

    sink_limit_base = sink_token_length;

    mma_thread_idx = mma_thread_idx_;

    thr_mma_qk = thr_mma_qk_;
    tScS_mn    = tScS_mn_;
  }

  template <bool IsSeqlenKMask, class SEngine, class SLayout>
  MUTLASS_DEVICE void apply(Tensor<SEngine, SLayout>& tSrS, int const m_blk_idx, int const n_blk_idx) {
    auto   thr_mma_qk0 = TiledMmaQK{}.get_thread_slice(_0{});
    Tensor tS0cS_mn    = detail::make_identity_tensor_acc_qk(TileMN{}, thr_mma_qk0);

    Tensor tSrS_mn = make_tensor(tSrS.data(), layout_acc_mn(thr_mma_qk, tSrS.layout()));

    int seqlen_k_limit;
    if constexpr (IsSeqlenKMask) {
      seqlen_k_limit = seqlen_k_limit_base - n_blk_idx * TileN;
    }

    if constexpr (IsSeqlenKMask && !IsCausal && !IsLocal) {
      // SeqlenKMask  ONLY

      MUTE_UNROLL
      for (int n = 0; n < size<1>(tSrS_mn); ++n) {
        if (static_cast<int>(get<1>(tS0cS_mn(_0{}, n))) >= seqlen_k_limit) {
          MUTE_UNROLL
          for (int m = 0; m < size<0>(tSrS_mn); ++m) {
            tSrS_mn(m, n) = -std::numeric_limits<Element>::infinity();
          }
        }
      }
    }  // IsSeqlenKMask ONLY

    constexpr int mma_thr_per_row = size<0, 0>(typename TiledMmaQK::AtomLayoutC_TV{});

    int pack_m_idx;
    if constexpr (IsPackGQA && (IsCausal || IsLocal)) {
      pack_m_idx = (get<0>(tScS_mn(mma_thread_idx % mma_thr_per_row, _0{})) + TileM * m_blk_idx) / HeadRatio;
    }

    if constexpr (IsCausal) {
      // CausalMask ONLY
      // or
      // CausalMask + SeqlenK

      int const causal_limit = causal_limit_base - n_blk_idx * TileN;

      MUTE_UNROLL
      for (int m = 0; m < size<0>(tSrS_mn); ++m) {
        int row_idx;
        if constexpr (IsPackGQA) {
          row_idx = __shfl_sync(0xffffffff, pack_m_idx, m % mma_thr_per_row, mma_thr_per_row);
        } else {
          row_idx = get<0>(tScS_mn(m, _0{})) + TileM * m_blk_idx;
        }

        int causal_limit_col = causal_limit + row_idx;

        if constexpr (IsSeqlenKMask) {
          causal_limit_col = std::min(causal_limit_col, seqlen_k_limit);
        }

        MUTE_UNROLL
        for (int n = 0; n < size<1>(tSrS_mn); ++n) {
          if (static_cast<int>(get<1>(tS0cS_mn(_0{}, n))) >= causal_limit_col) {
            tSrS_mn(m, n) = -std::numeric_limits<Element>::infinity();
          }
        }
      }
    }  // IsCausal

    if constexpr (IsLocal) {
      // LocalMask ONLY
      // or
      // LocalMask + SeqlenK

      int const local_limit_left  = local_limit_left_base - n_blk_idx * TileN;
      int const local_limit_right = local_limit_right_base - n_blk_idx * TileN;

      int sink_limit;
      sink_limit = sink_limit_base - n_blk_idx * TileN;

      MUTE_UNROLL
      for (int m = 0; m < size<0>(tSrS_mn); ++m) {
        int row_idx;
        if constexpr (IsPackGQA) {
          row_idx = __shfl_sync(0xffffffff, pack_m_idx, m % mma_thr_per_row, mma_thr_per_row);
        } else {
          row_idx = get<0>(tScS_mn(m, _0{})) + TileM * m_blk_idx;
        }

        int local_limit_left_col  = local_limit_left + row_idx;
        int local_limit_right_col = local_limit_right + row_idx;

        if constexpr (IsSeqlenKMask) {
          local_limit_right_col = std::min(local_limit_right_col, seqlen_k_limit);
        }

        MUTE_UNROLL
        for (int n = 0; n < size<1>(tSrS_mn); ++n) {
          int const col_idx = static_cast<int>(get<1>(tS0cS_mn(_0{}, n)));

          // TODO: SINK
          // if (col_idx >= local_limit_right_col || (col_idx < local_limit_left_col && col_idx >= sink_limit)) {
          if (col_idx >= local_limit_right_col || (col_idx < local_limit_left_col)) {
            tSrS_mn(m, n) = -std::numeric_limits<Element>::infinity();
          }
        }
      }

    }  // IsLocal
  }

};  // struct Mask

}  // namespace mate::attention::fmha
