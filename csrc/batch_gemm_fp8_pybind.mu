
#include <string>

#include "pytorch_extention_utils.hpp"

at::Tensor bmm_fp8(const at::Tensor& a, const at::Tensor& b, const at::Tensor& scale_a,
                   const at::Tensor& scale_b, at::Tensor& d, const std::string& backend);

TORCH_LIBRARY_FRAGMENT(mate, m) {
  m.def(
      "bmm_fp8("
      "Tensor a,"
      "Tensor b,"
      "Tensor scale_a,"
      "Tensor scale_b,"
      "Tensor d,"
      "str backend"
      ")"
      "-> Tensor");
}

TORCH_LIBRARY_IMPL(mate, PrivateUse1, m) { m.impl("bmm_fp8", &bmm_fp8); }
