
#include "pytorch_extention_utils.hpp"

std::tuple<at::Tensor, at::Tensor> flash_atten_varlen_asm(const at::Tensor&         q,
                                                          const at::Tensor&         k,
                                                          const at::Tensor&         v,
                                                          const double              softmax_scale,
                                                          at::Tensor&               out,
                                                          at::Tensor&               out_lse,
                                                          std::optional<at::Tensor> input_cu_seqlen_q,
                                                          std::optional<at::Tensor> input_cu_seqlen_k,
                                                          std::optional<int64_t>    max_seqlen_q,
                                                          std::optional<int64_t>    max_seqlen_kv);

TORCH_LIBRARY_FRAGMENT(mate, m) {
  m.def(
      "flash_atten_varlen_asm("
      "Tensor q,"
      "Tensor k,"
      "Tensor v,"
      "float softmax_scale,"
      "Tensor out,"
      "Tensor out_lse,"
      "Tensor? input_cu_seqlen_q = None,"
      "Tensor? input_cu_seqlen_k = None,"
      "int? max_seqlen_q = None,"
      "int? max_seqlen_kv = None"
      ")"
      "-> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(mate, PrivateUse1, m) {
  m.impl("flash_atten_varlen_asm", &flash_atten_varlen_asm);
}
