#pragma once

#include <mute/tensor.hpp>


namespace mate::attention::fmha {

using namespace mute;

template <int TileM, int TileN, bool PackGQA, class TiledMma>
struct Mask {

  int const thread_idx;
  int const seqlen_q, seqlen_k;
  int const window_size_left, window_size_right, sink_token_length;

  MUTLASS_DEVICE
  Mask(int const thread_idx, int const seqlen_q, int const seqlen_k,
       int const window_size_left, int const window_size_right, int const sink_token_length)
      : thread_idx(thread_idx)
      , seqlen_q(seqlen_q)
      , seqlen_k(seqlen_k)
      , window_size_left(window_size_left)
      , window_size_right(window_size_right)
      , sink_token_length(sink_token_length)
  {}

  template <bool SeqlenKMask = false, bool CausalMask = false, bool LocalMask = false,
            typename SEngine, typename SLayout>
  MUTLASS_DEVICE
  void apply(Tensor<SEngine, SLayout>& tSrS, int const m_block, int const n_block) const {
    static_assert(!(CausalMask && LocalMask), "Cannot be both causal and loacl");
    static_assert(SLayout::rank == 3, "Only support 3D tensor");
    if (!SeqlenKMask && !CausalMask && !LocalMask) { return; }

  }

};

} // namespace mate::attention::fmha