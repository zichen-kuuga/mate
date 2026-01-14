#pragma once

#include <cstdint>

#include "mutlass/mutlass.h"

namespace mate::attention::fmha {

template <bool HasCuSeqlens, bool HasSeqused>
struct SeqlenInfoAny {
  uint32_t const offset;
  uint32_t const seqlen;

  MUTLASS_DEVICE
  SeqlenInfoAny(uint32_t const        batch_idx,
                uint32_t const        seqlen_static,
                uint32_t const* const cu_seqlens,
                uint32_t const* const seqused)
      : offset(HasCuSeqlens ? cu_seqlens[batch_idx] : 0),
        seqlen(HasSeqused ? seqused[batch_idx]
                          : (HasCuSeqlens ? cu_seqlens[batch_idx + 1] - cu_seqlens[batch_idx] : seqlen_static)) {
  }
};

template <bool HasCuSeqlensQ, bool HasSequsedQ, bool HasCuSeqlensK, bool HasSequsedK>
struct SeqlenInfoQK {
  uint32_t const offset_q;
  uint32_t const offset_k;
  uint32_t const seqlen_q;
  uint32_t const seqlen_k;

  MUTLASS_DEVICE
  SeqlenInfoQK(uint32_t const        batch_idx,
               uint32_t const        seqlen_q_static,
               uint32_t const        seqlen_k_static,
               uint32_t const* const cu_seqlens_q,
               uint32_t const* const cu_seqlens_k,
               uint32_t const* const seqused_q,
               uint32_t const* const seqused_k)
      : offset_q(HasCuSeqlensQ ? cu_seqlens_q[batch_idx] : 0),
        offset_k(HasCuSeqlensK ? cu_seqlens_k[batch_idx] : 0),
        seqlen_q(HasSequsedQ
                     ? seqused_q[batch_idx]
                     : (HasCuSeqlensQ ? cu_seqlens_q[batch_idx + 1] - cu_seqlens_q[batch_idx] : seqlen_q_static)),
        seqlen_k(HasSequsedK
                     ? seqused_k[batch_idx]
                     : (HasCuSeqlensK ? cu_seqlens_k[batch_idx + 1] - cu_seqlens_k[batch_idx] : seqlen_k_static)) {
  }
};

}  // namespace mate::attention::fmha
