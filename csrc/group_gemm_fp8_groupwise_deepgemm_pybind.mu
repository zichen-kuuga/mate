
#include "pytorch_extention_utils.hpp"

at::Tensor mp31_fp8_gemm_nt_m_grouped_contiguous(const at::Tensor&                            a,
                                                 const at::Tensor&                            b,
                                                 const at::Tensor&                            scale_a,
                                                 const at::Tensor&                            scale_b,
                                                 const at::Tensor&                            m_indices,
                                                 const std::tuple<int64_t, int64_t, int64_t>& scale_granularity_mnk,
                                                 at::Tensor&                                  d,
                                                 const int64_t                                select_tile_m);

at::Tensor mp31_fp8_gemm_nt_m_grouped_masked(const at::Tensor&                            a,
                                             const at::Tensor&                            b,
                                             const at::Tensor&                            scale_a,
                                             const at::Tensor&                            scale_b,
                                             const at::Tensor&                            masked_m,
                                             int64_t                                      expected_m,
                                             const std::tuple<int64_t, int64_t, int64_t>& scale_granularity_mnk,
                                             at::Tensor&                                  d,
                                             const int64_t                                select_tile_m);

TORCH_LIBRARY_FRAGMENT(mate, m) {
  m.def(
      "mp31_fp8_gemm_nt_m_grouped_contiguous("
      "Tensor a,"
      "Tensor b,"
      "Tensor scale_a,"
      "Tensor scale_b,"
      "Tensor m_indices,"
      "(int, int, int) scale_granularity_mnk,"
      "Tensor d,"
      "int select_tile_m"
      ")"
      "-> Tensor");

  m.def(
      "mp31_fp8_gemm_nt_m_grouped_masked("
      "Tensor a,"
      "Tensor b,"
      "Tensor scale_a,"
      "Tensor scale_b,"
      "Tensor masked_m,"
      "int expected_m,"
      "(int, int, int) scale_granularity_mnk,"
      "Tensor d,"
      "int select_tile_m"
      ")"
      "-> Tensor");
}

TORCH_LIBRARY_IMPL(mate, PrivateUse1, m) {
  m.impl("mp31_fp8_gemm_nt_m_grouped_contiguous", &mp31_fp8_gemm_nt_m_grouped_contiguous);
  m.impl("mp31_fp8_gemm_nt_m_grouped_masked", &mp31_fp8_gemm_nt_m_grouped_masked);
}
