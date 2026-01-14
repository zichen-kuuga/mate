#pragma once

#include <mute/tensor.hpp>

namespace mate::attention::fmha {

using namespace mute;

template <class SeqlenInfo,
          int  TileM,
          int  TileN,
          bool IsCausal,
          bool IsLocal,
          int  HeadRatio,
          bool IsSplitKV = false,
          bool PackGQA   = false>
struct BlockInfo {
  static MUTLASS_DEVICE mute::tuple<int, int> get_n_block_min_max(SeqlenInfo const& seqlen_info,
                                                                  int const         m_block,
                                                                  int const         split_idx,
                                                                  int const         num_splits,
                                                                  int const         window_size_left,
                                                                  int const         window_size_right) {
    int n_block_max = mute::ceil_div(seqlen_info.seqlen_k, TileN);
    if constexpr (IsCausal || IsLocal) {
      uint32_t m_idx_max = (m_block + 1) * TileM;

      // TODO: check here
      if constexpr (PackGQA) {
        m_idx_max = mute::ceil_div(m_idx_max, HeadRatio);
      }
      int32_t const n_idx       = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
      int32_t const n_idx_right = !IsLocal ? n_idx : n_idx + window_size_right;

      n_block_max = std::min(n_block_max, mute::ceil_div(n_idx_right, TileN));
    }

    int n_block_min = 0;
    if constexpr (IsLocal) {
      uint32_t m_idx_min = m_block * TileM;

      if constexpr (PackGQA) {
        m_idx_min = m_idx_min / HeadRatio;
      }

      int32_t const n_idx      = m_idx_min + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
      int32_t const n_idx_left = n_idx - window_size_left;
      n_block_min              = std::max(0, n_idx_left / TileN);
    }
    // TODO: split support
    return {n_block_min, n_block_max};
  }

  static MUTLASS_DEVICE int get_n_block_min_causal_local_mask(SeqlenInfo const& seqlen_info,
                                                              int const         m_block,
                                                              int const         n_block_min,
                                                              int const         window_size_right) {
    uint32_t m_idx_min = m_block * TileM;
    if constexpr (PackGQA) {
      m_idx_min = m_idx_min / HeadRatio;
    }

    int const n_idx       = m_idx_min + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
    int       n_idx_right = !IsLocal ? n_idx : n_idx + window_size_right;

    return std::max(n_block_min, n_idx_right / TileN);
  }

  static MUTLASS_DEVICE int get_n_block_min_before_local_mask(SeqlenInfo const& seqlen_info,
                                                              int const         m_block,
                                                              int const         n_block_min,
                                                              int const         window_size_left) {
    uint32_t m_idx_max = (m_block + 1) * TileM;
    if constexpr (PackGQA) {
      m_idx_max = mute::ceil_div(m_idx_max, HeadRatio);
    }

    int const n_idx      = m_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q;
    int       n_idx_left = !IsLocal ? n_idx : n_idx - window_size_left;

    return !IsLocal ? n_block_min : std::max(n_block_min, mute::ceil_div(n_idx_left, TileN));
  }
};

}  // namespace mate::attention::fmha
