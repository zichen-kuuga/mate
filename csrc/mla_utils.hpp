#pragma once

#include <musa_runtime.h>

#include <vector>

static constexpr int TileSchedulerMetaDataSize = 8;
// [begin_idx (inclusive), begin_block_idx (inclusive), end_idx (inclusive), end_block_idx
// (exclusive), begin_n_split_idx, _, _, _]

struct GetDecodingMetadataParams {
  int* __restrict__ seqlens_k_ptr;
  int* __restrict__ tile_scheduler_metadata_ptr;
  int* __restrict__ num_splits_ptr;
  int batch_size;
  int block_size_n;
  int fixed_overhead_num_blocks;
  int num_mp_parts;
  int topk;
};

// DecodingAttnImplMeta - A struct to hold metadata for Decoding Attention Implementation
struct DecodingAttnImplMeta {
  int num_mp_parts;
  int fixed_overhead_num_blocks;
  int k_block_size;
};

void run_get_mla_metadata_kernel(GetDecodingMetadataParams& params, musaStream_t stream);
