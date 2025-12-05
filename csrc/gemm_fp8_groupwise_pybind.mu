
#include <string>

#include "pytorch_extention_utils.hpp"

at::Tensor gemm_fp8_nt_groupwise(const at::Tensor&                            a,
                                 const at::Tensor&                            b,
                                 const at::Tensor&                            scale_a,
                                 const at::Tensor&                            scale_b,
                                 const std::string&                           scale_major_mode,
                                 const int64_t                                mma_sm,
                                 const std::tuple<int64_t, int64_t, int64_t>& scale_granularity_mnk,
                                 at::Tensor&                                  d,
                                 const std::string&                           backend);

TORCH_LIBRARY_FRAGMENT(mate, m) {
  m.def(
      "gemm_fp8_nt_groupwise("
      "Tensor a,"
      "Tensor b,"
      "Tensor scale_a,"
      "Tensor scale_b,"
      "str scale_major_mode,"
      "int mma_sm,"
      "(int, int, int) scale_granularity_mnk,"
      "Tensor d,"
      "str backend"
      ")"
      "-> Tensor");
}

TORCH_LIBRARY_IMPL(mate, PrivateUse1, m) {
  m.impl("gemm_fp8_nt_groupwise", &gemm_fp8_nt_groupwise);
}
