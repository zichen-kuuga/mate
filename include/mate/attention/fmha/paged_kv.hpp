#pragma once

#include <mute/tensor.hpp>

namespace mate::attention::fmha {

using namespace mute;

template <bool IsPagedKV, bool IsKVSameIter = false>
struct PagedKVManager {
  using ShapePageTable  = Shape<int32_t, int32_t>;
  using StridePageTable = Stride<int64_t, _1>;

  using TensorPageTable = decltype(make_tensor(
      make_gmem_ptr(static_cast<int32_t const*>(nullptr)), ShapePageTable{}, StridePageTable{})(int32_t(0), _));

  int32_t const* const ptr_page_table;
  TensorPageTable      mPageTable;
  int                  bidb_kv_idx, bidb_kv_idx_prev, n_block_idx, n_block_idx_prev;

  MUTLASS_DEVICE
  PagedKVManager(int const* const       ptr_page_table,
                 ShapePageTable const&  shape_page_table,
                 StridePageTable const& stride_page_table,
                 int const              bidb_kv,
                 int                    bidb_kv_idx)
      : ptr_page_table(ptr_page_table), bidb_kv_idx(bidb_kv_idx), bidb_kv_idx_prev(bidb_kv_idx) {
    mPageTable = make_tensor(make_gmem_ptr(ptr_page_table), shape_page_table, stride_page_table)(bidb_kv, _);
  }

  template <bool FirstIter = false>
  MUTLASS_DEVICE void load_page_table_for_tme(const int n_block) {
    if constexpr (IsPagedKV) {
      bidb_kv_idx = mPageTable(n_block);
    } else {
      n_block_idx = n_block;
    }
    if constexpr (FirstIter && !IsKVSameIter) {
      bidb_kv_idx_prev = bidb_kv_idx;
      n_block_idx_prev = n_block_idx;
    }
  }

  MUTLASS_DEVICE
  mute::tuple<int, int> get_indices_for_tme_k() {
    return {n_block_idx, bidb_kv_idx};
  }

  MUTLASS_DEVICE
  mute::tuple<int, int> get_indices_for_tme_v() {
    if constexpr (IsKVSameIter) {
      return {n_block_idx, bidb_kv_idx};
    } else {
      mute::tuple<int, int> const indices = {n_block_idx_prev, bidb_kv_idx_prev};
      bidb_kv_idx_prev                    = bidb_kv_idx;
      n_block_idx_prev                    = n_block_idx;
      return indices;
    }
  }
};

}  // namespace mate::attention::fmha
