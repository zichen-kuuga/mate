#pragma once

#include <mute/arch/simd_mp31.hpp>

#include "simd_helper.hpp"
#include "utils.hpp"

namespace mate::attention::fmha {

template <int Rows, bool HasLearnableSink>
struct Softmax {
  using Element = float;
  using TensorT = decltype(make_tensor<Element>(Shape<Int<Rows>>{}));

  TensorT row_max, row_sum;

  float const sm_scale;
  float const sm_scale_log2;

  MUTLASS_DEVICE
  Softmax(float const softmax_scale_, float const softmax_scale_log2_)
      : sm_scale(softmax_scale_), sm_scale_log2(softmax_scale_log2_) {};

  // TODO: more simd
  template <bool IsFirst, bool CheckInf, class AccQK, class TiledMmaQK>
  MUTLASS_DEVICE auto online_softmax(AccQK& acc_qk, TiledMmaQK const& tiled_mma_qk) {
    auto          reduction_target_qk = reduction_target_n(tiled_mma_qk);
    constexpr int red_rank            = decltype(rank(reduction_target_qk))::value;

    Tensor acc_qk_mn = make_tensor(acc_qk.data(), layout_acc_mn(tiled_mma_qk, acc_qk.layout()));

    static_assert(size<0>(acc_qk_mn) % 2 == 0, "M must be a multiple of 2");
    static_assert(size<1>(acc_qk_mn) % 4 == 0, "N must be a multiple of 4");

    static constexpr int BurstGranularityM = size<0>(acc_qk_mn) % 4 == 0 ? 4 : 2;
    static constexpr int BurstGranularityN = 4;

    using MVecType = vector_type<Element, BurstGranularityM>;

    TensorT correction_scales;
    Tensor  row_max_prev = make_fragment_like(row_max);

    if constexpr (IsFirst) {
      mute::fill(correction_scales, Element{1.f});
    } else {
      mute::copy(row_max, row_max_prev);
    }

    // MUTLASS_PRAGMA_UNROLL
    // for (int i = 0; i < size<0>(acc_qk_mn); i += BurstGranularityM) {
    //   // RowMax
    //   float32x4_t row_max_cur[BurstGranularityM];

    //   MVecType row_max_prev_burst;
    //   MVecType row_sum_burst;
    //   MUTLASS_PRAGMA_UNROLL
    //   for (int ii = 0; ii < BurstGranularityM; ++ii) {
    //     row_max_prev_burst[ii] = row_max_prev(i + ii);
    //     row_sum_burst[ii] = row_sum(i + ii);
    //     MUTLASS_PRAGMA_UNROLL
    //     for (int j = 0; j < size<1>(acc_qk_mn); j += BurstGranularityN) {
    //       float32x4_t vec_acc {acc_qk_mn(i + ii, j + 0), acc_qk_mn(i + ii, j + 1), acc_qk_mn(i + ii, j + 2),
    //       acc_qk_mn(i + ii, j + 3)}; row_max_cur[ii] = j == 0 ? vec_acc : vmax(vec_acc, row_max_cur[ii]);
    //     }
    //   }

    //   MVecType row_max_burst;
    //   if constexpr (BurstGranularityM == 4) {
    //     // 4x4 -> 4x1
    //     MUTLASS_PRAGMA_UNROLL
    //     for (int jj = 0; jj < BurstGranularityN; ++jj) {
    //       float32x4_t vec_row_max {row_max_cur[0][jj], row_max_cur[1][jj], row_max_cur[2][jj], row_max_cur[3][jj]};
    //       row_max_burst = jj == 0 ? vec_row_max : vmax(vec_row_max, row_max_burst);
    //     }
    //   } else {
    //     // 2x4 -> 2x1
    //     float32x4_t vec_row_max =vmax({row_max_cur[0][0], row_max_cur[1][0], row_max_cur[0][2], row_max_cur[1][2]},
    //                                   {row_max_cur[0][1], row_max_cur[1][1], row_max_cur[0][3], row_max_cur[1][3]});
    //     row_max_burst = vmax(float32x2_t{vec_row_max[0], vec_row_max[1]}, float32x2_t{vec_row_max[2],
    //     vec_row_max[3]});
    //   }

    //   for_each(make_seq<red_rank>{}, [&](auto r) {
    //     MUTLASS_PRAGMA_UNROLL
    //     for (int j = 1; j < shape<r>(reduction_target_qk); j *= 2) {
    //       MUTLASS_PRAGMA_UNROLL
    //       for (int ii = 0; ii < BurstGranularityM; ++ii) {
    //         row_max_burst[ii] = max(row_max_burst[ii], __shfl_xor_sync(uint32_t(-1), row_max_burst[ii],
    //         stride<r>(reduction_target_qk) * j));
    //       }
    //     }
    //   });

    //   if constexpr (!IsFirst) {
    //     row_max_burst = vmax(row_max_burst, row_max_prev_burst);
    //   }

    //   if constexpr (CheckInf) {
    //     MUTLASS_PRAGMA_UNROLL
    //     for (int ii = 0; ii < BurstGranularityM; ++ii) {
    //       row_max_burst[ii] = row_max_burst[ii] == (-std::numeric_limits<Element>::infinity()) ? Element{0} :
    //       row_max_burst[ii];
    //     }
    //   }

    //   // Exp
    //   MUTLASS_PRAGMA_UNROLL
    //   for (int ii = 0; ii < BurstGranularityM; ++ii) {
    //     Element scale_max = row_max_burst[ii] * sm_scale_log2;
    //     MUTLASS_PRAGMA_UNROLL
    //     for (int j = 0; j < size<1>(acc_qk_mn); j += BurstGranularityN) {
    //       float32x4_t vec_acc {acc_qk_mn(i + ii, j + 0), acc_qk_mn(i + ii, j + 1), acc_qk_mn(i + ii, j + 2),
    //       acc_qk_mn(i + ii, j + 3)}; vec_acc = vec_acc * sm_scale_log2 - scale_max;

    //       vec_acc = vexp2(vec_acc);

    //       MUTLASS_PRAGMA_UNROLL
    //       for (int jj = 0; jj < BurstGranularityN; ++jj) {
    //         acc_qk_mn(i + ii, j + jj) = vec_acc[jj];
    //       }
    //     }
    //   }

    //   // RowSum
    //   if constexpr (!IsFirst) {
    //     MVecType correction_scales_vec = vexp2((row_max_prev_burst - row_max_burst) * sm_scale_log2);
    //     MUTLASS_PRAGMA_UNROLL
    //     for (int ii = 0; ii < BurstGranularityM; ++ii) {
    //       correction_scales(i + ii) = correction_scales_vec[ii];
    //     }
    //     row_sum_burst = correction_scales_vec * row_sum_burst;
    //   }

    //   float32x4_t row_sum_cur[BurstGranularityM];
    //   MUTLASS_PRAGMA_UNROLL
    //   for (int ii = 0; ii < BurstGranularityM; ++ii) {
    //     MUTLASS_PRAGMA_UNROLL
    //     for (int j = 0; j < size<1>(acc_qk_mn); j += BurstGranularityN) {
    //       float32x4_t vec_acc {acc_qk_mn(i + ii, j + 0), acc_qk_mn(i + ii, j + 1), acc_qk_mn(i + ii, j + 2),
    //       acc_qk_mn(i + ii, j + 3)}; row_sum_cur[ii] = j == 0 ? vec_acc : vec_acc + row_sum_cur[ii];
    //     }
    //   }

    //   MVecType row_sum_temp;
    //   if constexpr (BurstGranularityM == 4) {
    //     // 4X4 -> 4X1
    //     MUTLASS_PRAGMA_UNROLL
    //     for (int jj = 0; jj < BurstGranularityN; ++jj) {
    //       float32x4_t vec_row_sum {row_sum_cur[0][jj], row_sum_cur[1][jj], row_sum_cur[2][jj], row_sum_cur[3][jj]};
    //       row_sum_temp = jj == 0 ? vec_row_sum : vec_row_sum + row_sum_temp;
    //     }
    //   } else {
    //     // 2x4 -> 2x1
    //     float32x4_t vec_row_sum = float32x4_t{row_sum_cur[0][0], row_sum_cur[1][0], row_sum_cur[0][2],
    //     row_sum_cur[1][2]}
    //                             + float32x4_t{row_sum_cur[0][1], row_sum_cur[1][1], row_sum_cur[0][3],
    //                             row_sum_cur[1][3]};
    //     row_sum_temp = float32x2_t{vec_row_sum[0], vec_row_sum[1]} + float32x2_t{vec_row_sum[2], vec_row_sum[3]};
    //   }

    //   MUTLASS_PRAGMA_UNROLL
    //   for (int ii = 0; ii < BurstGranularityM; ++ii) {
    //     row_sum(i + ii) = IsFirst ? row_sum_temp[ii] : row_sum_burst[ii] + row_sum_temp[ii];
    //   }
    // }
    // return correction_scales;

    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size<0>(acc_qk_mn); ++i) {
      // RowMax
      float4 row_max_cur;

      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < size<1>(acc_qk_mn); j += 4) {
        float4 vec_acc =
            make_float4(acc_qk_mn(i, j + 0), acc_qk_mn(i, j + 1), acc_qk_mn(i, j + 2), acc_qk_mn(i, j + 3));

        if (j == 0) {
          row_max_cur = vec_acc;
        } else {
          mute::max(row_max_cur, vec_acc, row_max_cur);
        }
      }
      float2 v2_row_max_cur;
      mute::max(v2_row_max_cur, make_float2(row_max_cur.x, row_max_cur.y), make_float2(row_max_cur.z, row_max_cur.w));
      row_max(i) = max(v2_row_max_cur.x, v2_row_max_cur.y);

      for_each(make_seq<red_rank>{}, [&](auto r) {
        MUTLASS_PRAGMA_UNROLL
        for (int j = 1; j < shape<r>(reduction_target_qk); j *= 2) {
          row_max(i) = max(row_max(i), __shfl_xor_sync(uint32_t(-1), row_max(i), stride<r>(reduction_target_qk) * j));
        }
      });

      if (!IsFirst) {
        row_max(i) = max(row_max_prev(i), row_max(i));
      }

      if constexpr (CheckInf) {
        row_max(i) = row_max(i) == (-std::numeric_limits<Element>::infinity()) ? Element{0} : row_max(i);
      }

      // if (i == 0 && threadIdx.x == 128) {
      //   printf("first:%d acc:%f %f %f %f\n", IsFirst, acc_qk_mn(i, 0), acc_qk_mn(i, 1), acc_qk_mn(i, 2), acc_qk_mn(i,
      //   3));
      // }

      // Exp
      Element scale_max = row_max(i) * sm_scale_log2;
      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < size<1>(acc_qk_mn); j += 4) {
        acc_qk_mn(i, j + 0) = acc_qk_mn(i, j + 0) * sm_scale_log2 - scale_max;
        acc_qk_mn(i, j + 1) = acc_qk_mn(i, j + 1) * sm_scale_log2 - scale_max;
        acc_qk_mn(i, j + 2) = acc_qk_mn(i, j + 2) * sm_scale_log2 - scale_max;
        acc_qk_mn(i, j + 3) = acc_qk_mn(i, j + 3) * sm_scale_log2 - scale_max;

        float4 v4f32_src =
            make_float4(acc_qk_mn(i, j + 0), acc_qk_mn(i, j + 1), acc_qk_mn(i, j + 2), acc_qk_mn(i, j + 3));

        mute::fast_exp2(v4f32_src, v4f32_src);

        acc_qk_mn(i, j + 0) = v4f32_src.x;
        acc_qk_mn(i, j + 1) = v4f32_src.y;
        acc_qk_mn(i, j + 2) = v4f32_src.z;
        acc_qk_mn(i, j + 3) = v4f32_src.w;
      }

      // RowSum
      if constexpr (!IsFirst) {
        correction_scales(i) = exp2f((row_max_prev(i) - row_max(i)) * sm_scale_log2);
        row_sum(i)           = correction_scales(i) * row_sum(i);
      }

      float4 row_sum_cur;
      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < size<1>(acc_qk_mn); j += 4) {
        float4 vec_acc =
            make_float4(acc_qk_mn(i, j + 0), acc_qk_mn(i, j + 1), acc_qk_mn(i, j + 2), acc_qk_mn(i, j + 3));
        if (j == 0) {
          row_sum_cur = vec_acc;
        } else {
          mute::add(row_sum_cur, vec_acc, row_sum_cur);
        }
      }
      float2 v2_row_sum_cur;
      mute::add(v2_row_sum_cur, make_float2(row_sum_cur.x, row_sum_cur.y), make_float2(row_sum_cur.z, row_sum_cur.w));
      row_sum(i) = IsFirst ? (v2_row_sum_cur.x + v2_row_sum_cur.y) : (row_sum(i) + v2_row_sum_cur.x + v2_row_sum_cur.y);
    }

    return correction_scales;
  }

  template <class AccPV, class TiledMmaPV>
  MUTLASS_DEVICE void rescale_o(AccPV& acc_pv, TiledMmaPV const& tiled_mma_pv, TensorT const& correction_scales) {
    Tensor acc_pv_mn = make_tensor(acc_pv.data(), layout_acc_mn(tiled_mma_pv, acc_pv.layout()));
    static_assert(size<0>(acc_pv_mn) == Rows);
    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size<0>(acc_pv_mn); ++i) {
      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < size<1>(acc_pv_mn); j += 4) {
        acc_pv_mn(i, j + 0) *= correction_scales(i);
        acc_pv_mn(i, j + 1) *= correction_scales(i);
        acc_pv_mn(i, j + 2) *= correction_scales(i);
        acc_pv_mn(i, j + 3) *= correction_scales(i);
      }
    }
  }

  template <class AccPV, class TiledMmaPV, class SinkVal>
  MUTLASS_DEVICE auto tail(AccPV& acc_pv, TiledMmaPV const& tiled_mma_pv, SinkVal const& sink_vals) {
    static_assert(size(SinkVal{}) == Rows);

    Tensor acc_pv_mn = make_tensor(acc_pv.data(), layout_acc_mn(tiled_mma_pv, acc_pv.layout()));

    // update sum across threads
    auto reduction_target  = reduction_target_n(tiled_mma_pv);
    int constexpr red_rank = decltype(rank(reduction_target))::value;

    for_each(make_seq<red_rank>{}, [&](auto r) {
      MUTLASS_PRAGMA_UNROLL
      for (int j = 1; j < shape<r>(reduction_target); j *= 2) {
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size<0>(acc_pv_mn); i++) {
          row_sum(i) = row_sum(i) + __shfl_xor_sync(uint32_t(-1), row_sum(i), stride<r>(reduction_target) * j);
        }
      }
    });

    Tensor lse = make_fragment_like(row_sum);

    // if (threadIdx.x == 128) {
    //   printf("row_sum:%f\n", row_sum(0));
    // }

    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size<0>(acc_pv_mn); ++i) {
      Element sum = row_sum(i);

      if constexpr (HasLearnableSink) {
        sum += exp2f(sink_vals(i) * M_LOG2Ef32 - row_max(i) * sm_scale_log2);
      }

      Element inv_sum = (sum == 0.f || sum != sum) ? 0.f : __frcp_rn(sum);

      lse(i) =
          (sum == 0.f || sum != sum) ? -std::numeric_limits<float>::infinity() : row_max(i) * sm_scale + __logf(sum);

      MUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < size<1>(acc_pv_mn); j += 4) {
        acc_pv_mn(i, j + 0) *= inv_sum;
        acc_pv_mn(i, j + 1) *= inv_sum;
        acc_pv_mn(i, j + 2) *= inv_sum;
        acc_pv_mn(i, j + 3) *= inv_sum;
      }
    }
    return lse;
  }
};

}  // namespace mate::attention::fmha
