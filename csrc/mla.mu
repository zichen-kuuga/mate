#include <torch/all.h>
#include <torch/torch.h>
#include <torch_musa/csrc/core/MUSAGuard.h>

#include <mutlass/fast_math.h>

#include "attention_scheduler.hpp"
#include "mate/attention/flash_mla/mpxx_params.hpp"

#include "mate_utils.muh"
#include "torch_utils.hpp"

namespace {

// DecodingAttnImplMeta - A struct to hold metadata for Decoding Attention Implementation
struct DecodingAttnImplMeta {
  int num_mp_parts;
  int fixed_overhead_num_blocks;
  int k_block_size;
};

DecodingAttnImplMeta get_attn_impl_meta(int                mp_count,
                                        int                num_q_tokens_per_head_k,
                                        int                h_k,
                                        std::optional<int> h_q,
                                        bool               is_fp8_kvcache,
                                        bool               is_sparse_attn,
                                        int                tile_m) {
  if (is_sparse_attn) {
    if (is_fp8_kvcache) {
      // FP8 + Sparse MLA
      TORCH_CHECK(false, "Sparse FP8 MLA is not supported");
    } else {
      // Sparse BF16 MLA
      TORCH_CHECK(false, "Sparse BF16 MLA is not supported on MP31");
    }
  } else {
    if (is_fp8_kvcache) {
      // Dense FP8 MLA
      TORCH_CHECK(false, "Dense FP8 MLA is not supported on MP31");
    } else {
      // Dense BF16 MLA
      return {std::max(mp_count / h_k / mutlass::ceil_div(num_q_tokens_per_head_k, tile_m), 1), 5, 64};
    }
  }
}

}  // namespace

std::vector<at::Tensor> get_mla_decoding_metadata(at::Tensor&                  seqlens_k,
                                                  const int64_t                num_q_tokens_per_head_k,
                                                  const int64_t                h_k,
                                                  const std::optional<int64_t> h_q,
                                                  const bool                   is_fp8_kvcache,
                                                  const std::optional<int64_t> topk) {
  bool is_sparse_attn = topk.has_value();
  CHECK_MUSA(seqlens_k);
  TORCH_CHECK(seqlens_k.is_contiguous());
  TORCH_CHECK(seqlens_k.dtype() == torch::kInt32);
  if (is_sparse_attn) TORCH_CHECK(h_q.has_value(), "num_heads_q must be provided when topk is provided");

  int  batch_size    = seqlens_k.size(0);
  int* seqlens_k_ptr = seqlens_k.data_ptr<int>();
  auto options       = seqlens_k.options();

  auto dprops   = at::musa::getCurrentDeviceProperties();
  int  mp_count = dprops->multiProcessorCount;

  // TODO: heuristic to get the proper tile_m(based on backend and arch?)
  int const tile_m = 128;

  DecodingAttnImplMeta attn_impl_meta =
      get_attn_impl_meta(mp_count, num_q_tokens_per_head_k, h_k, h_q, is_fp8_kvcache, is_sparse_attn, tile_m);

  auto tile_scheduler_metadata =
      torch::empty({attn_impl_meta.num_mp_parts, mate::flash_mla::TileSchedulerMetaDataSize}, options);
  auto num_splits                  = torch::empty({batch_size + 1}, options);
  int* tile_scheduler_metadata_ptr = tile_scheduler_metadata.data_ptr<int>();
  int* num_splits_ptr              = num_splits.data_ptr<int>();

  at::musa::OptionalMUSAGuard device_guard(seqlens_k.device());
  auto                        stream = at::musa::getCurrentMUSAStream().stream();

  mate::flash_mla::GetDecodingMetadataParams params = {};
  params.seqlens_k_ptr                              = seqlens_k_ptr;
  params.tile_scheduler_metadata_ptr                = tile_scheduler_metadata_ptr;
  params.num_splits_ptr                             = num_splits_ptr;
  params.batch_size                                 = batch_size;
  params.block_size_n                               = attn_impl_meta.k_block_size;
  params.fixed_overhead_num_blocks                  = attn_impl_meta.fixed_overhead_num_blocks;
  params.num_mp_parts                               = attn_impl_meta.num_mp_parts;
  params.topk                                       = is_sparse_attn ? topk.value() : -1;

  run_get_mla_metadata_kernel(params, stream);
  return {tile_scheduler_metadata, num_splits};
}

TORCH_LIBRARY_FRAGMENT(mate, m) {
  m.def(
      "get_mla_decoding_metadata("
      "Tensor seqlens_k,"
      "int num_q_tokens_per_head_k,"
      "int h_k,"
      "int? h_q = None,"
      "bool is_fp8_kvcache = False,"
      "int? topk = None) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(mate, PrivateUse1, m) {
  m.impl("get_mla_decoding_metadata", &get_mla_decoding_metadata);
}