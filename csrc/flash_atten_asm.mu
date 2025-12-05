
#include <musa.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <mutlass/fast_math.h>
#include <torch/torch.h>
#include <torch_musa/csrc/core/MUSAGuard.h>

#include <optional>

#include "flash_atten_asm.muh"
#include "mate_utils.muh"
#include "torch_utils.hpp"

void flash_atten_asm_launch(const FlashAttenASMParam& param, musaStream_t stream, int device_id) {
  static FlashAttenASMDispatcher<FlashAttenASMParam> dispatcher;

  auto blk_param = dispatcher(param);

  musaDeviceProp prop;
  MATE_MUSA_RUNTIME_CHECK(musaGetDeviceProperties(&prop, device_id));
  int nr_persistence = prop.multiProcessorCount;

  // bhsd
  TmeDesc tensor_desc_q(mute::make_tuple(param.headdim_qk, param.seqlen_q, param.nr_heads, param.batch),
                        mute::make_tuple(param.seq_stride_q, param.head_stride_q, param.batch_stride_q),
                        param.p_q,
                        TmeDesc::get_tme_data_type(param.data_type));
  TmeDesc tensor_desc_v(mute::make_tuple(param.headdim_v, param.seqlen_kv, param.nr_heads_kv, param.batch),
                        mute::make_tuple(param.seq_stride_v, param.head_stride_v, param.batch_stride_v),
                        param.p_v,
                        TmeDesc::get_tme_data_type(param.data_type));
  TmeDesc tensor_desc_out(mute::make_tuple(param.headdim_v, param.seqlen_q, param.nr_heads, param.batch),
                          mute::make_tuple(param.seq_stride_out, param.head_stride_out, param.batch_stride_out),
                          param.p_output,
                          TmeDesc::get_tme_data_type(param.data_type));

  FlashAttenASMArgs args;
  args.output_ptr  = param.p_output;
  args.out_lse_ptr = param.p_lse_output;

  args.q_desc   = tensor_desc_q.desc;
  args.v_desc   = tensor_desc_v.desc;
  args.out_desc = tensor_desc_out.desc;

  if (param.data_type == DataType::FP16) {
    args.robust_key = mute::make_robust_desc(static_cast<mutlass::half_t*>(param.p_k), param.nr_k).reg;
  } else {
    args.robust_key = mute::make_robust_desc(static_cast<mutlass::bfloat16_t*>(param.p_k), param.nr_k).reg;
  }
  args.robust_mask = mute::make_robust_desc(static_cast<int32_t*>(param.p_input_mask), param.nr_mask).reg;

  const double log2e = std::log2(std::exp(1.0));
  args.scale         = param.softmax_scale;
  args.rln2_scale    = param.softmax_scale * log2e;
  args.nr_ln2        = 1.0 / log2e;

  args.batch     = param.batch;
  args.nheads    = param.nr_heads;
  args.kv_heads  = param.nr_heads_kv;
  args.seqlen_q  = param.seqlen_q;
  args.seqlen_kv = param.seqlen_kv;
  args.headdim_v = param.headdim_v;

  int  head_group      = param.nr_heads / param.nr_heads_kv;
  auto fast_head_group = mutlass::FastDivmod(head_group);
  args.head_group_ori  = fast_head_group.divisor;
  args.head_group_mul  = fast_head_group.multiplier;
  args.head_group_sft  = fast_head_group.shift_right;

  // sizeof(half) == sizeof(bfloat16)
  args.ldg_key_stride = param.seq_stride_k * blk_param.tile_n * sizeof(mutlass::half_t);

  args.batch_stride_k = param.batch_stride_k;
  args.head_stride_k  = param.head_stride_k;
  args.seq_stride_k   = param.seq_stride_k;

  args.batch_stride_mask = param.batch_stride_mask;
  args.head_stride_mask  = param.head_stride_mask;
  args.seq_stride_mask   = param.seq_stride_mask;

  args.batch_stride_out = param.batch_stride_out;
  args.head_stride_out  = param.head_stride_out;
  args.seq_stride_out   = param.seq_stride_out;

  // sizeof(half) == sizeof(bfloat16)
  args.tile_size_q = blk_param.tile_m * blk_param.tile_k * sizeof(mutlass::half_t);
  args.tile_size_k = blk_param.tile_n * blk_param.tile_k * sizeof(mutlass::half_t);
  args.tile_size_v = blk_param.tile_hdim * blk_param.tile_k * sizeof(mutlass::half_t);

  int seq_q_tile_num = mutlass::ceil_div(param.seqlen_q, blk_param.tile_m);
  args.tile_num      = seq_q_tile_num * param.batch * param.nr_heads;

  nr_persistence             = std::min(nr_persistence, args.tile_num);
  args.double_block_num_sub1 = 2 * nr_persistence - 1;
  args.double_block_num      = 2 * nr_persistence;

  auto fast_seqq_mul_heads = mutlass::FastDivmod(param.nr_heads * seq_q_tile_num);
  args.seqq_mul_heads_div  = fast_seqq_mul_heads.divisor;
  args.seqq_mul_heads_mul  = fast_seqq_mul_heads.multiplier;
  args.seqq_mul_heads_sft  = fast_seqq_mul_heads.shift_right;

  auto fast_seqq = mutlass::FastDivmod(seq_q_tile_num);
  args.seqq_div  = fast_seqq.divisor;
  args.seqq_mul  = fast_seqq.multiplier;
  args.seqq_sft  = fast_seqq.shift_right;

  args.tile_q_dim0 = blk_param.tile_k;
  args.tile_q_dim1 = blk_param.tile_m;
  args.tile_q_dim2 = 1;
  args.tile_q_dim3 = 1;

  args.tile_k_dim0 = blk_param.tile_k;
  args.tile_k_dim1 = blk_param.tile_n;
  args.tile_k_dim2 = 1;
  args.tile_k_dim3 = 1;

  args.tile_v_dim0 = blk_param.tile_hdim;
  args.tile_v_dim1 = blk_param.tile_k;
  args.tile_v_dim2 = 1;
  args.tile_v_dim3 = 1;

  args.tile_out_dim0 = param.headdim_v;
  args.tile_out_dim1 = 4;
  args.tile_out_dim2 = 1;
  args.tile_out_dim3 = 1;

  // this is varlen == this is NOT persistence
  MUlaunchConfig config;
  config.blockDimX      = blk_param.nr_thr;
  config.blockDimY      = 1;
  config.blockDimZ      = 1;
  config.gridDimX       = nr_persistence;
  config.gridDimY       = 1;
  config.gridDimZ       = 1;
  config.hStream        = reinterpret_cast<MUstream>(stream);
  config.sharedMemBytes = 0;
  config.attrs          = NULL;
  config.numAttrs       = 0;

  launch_asm(*blk_param.asm_func, config, args);
}

void flash_atten_varlen_asm_launch(const FlashAttenVarlenASMParam& param, musaStream_t stream, int device_id) {
  static FlashAttenASMDispatcher<FlashAttenVarlenASMParam> dispatcher;

  auto blk_param = dispatcher(param);

  // musaDeviceProp prop;
  // MATE_MUSA_RUNTIME_CHECK(musaGetDeviceProperties(&prop, device_id));
  // int nr_persistence = prop.multiProcessorCount;

  TmeDesc tensor_desc_q(mute::make_tuple(param.headdim_qk, param.nr_heads, param.total_seqlen_q),
                        mute::make_tuple(param.head_stride_q, param.total_seqlen_stride_q),
                        param.p_q,
                        TmeDesc::get_tme_data_type(param.data_type));
  TmeDesc tensor_desc_v(mute::make_tuple(param.headdim_v, param.nr_heads_kv, param.total_seqlen_kv),
                        mute::make_tuple(param.head_stride_v, param.total_seqlen_stride_v),
                        param.p_v,
                        TmeDesc::get_tme_data_type(param.data_type));

  FlashAttenVarlenASMArgs args;
  args.output_ptr  = param.p_output;
  args.out_lse_ptr = param.p_lse_output;

  args.q_desc = tensor_desc_q.desc;
  args.v_desc = tensor_desc_v.desc;
  if (param.data_type == DataType::FP16) {
    args.robust_key = mute::make_robust_desc(static_cast<mutlass::half_t*>(param.p_k), param.nr_k).reg;
  } else {
    args.robust_key = mute::make_robust_desc(static_cast<mutlass::bfloat16_t*>(param.p_k), param.nr_k).reg;
  }

  args.input_cu_seqlen_q_ptr = static_cast<int*>(param.p_input_cu_seqlen_q);
  args.input_cu_seqlen_k_ptr = static_cast<int*>(param.p_input_cu_seqlen_k);

  const double log2e = std::log2(std::exp(1.0));
  args.scale         = param.softmax_scale;
  args.rln2_scale    = param.softmax_scale * log2e;
  args.nr_ln2        = 1.0 / log2e;

  args.batch         = param.batch;
  args.nheads        = param.nr_heads;
  args.kv_heads      = param.nr_heads_kv;
  args.max_seqlen_q  = param.max_seqlen_q;
  args.max_seqlen_kv = param.max_seqlen_kv;
  args.headdim_v     = param.headdim_v;

  int  head_group      = param.nr_heads / param.nr_heads_kv;
  auto fast_head_group = mutlass::FastDivmod(head_group);
  args.head_group_ori  = fast_head_group.divisor;
  args.head_group_mul  = fast_head_group.multiplier;
  args.head_group_sft  = fast_head_group.shift_right;

  // sizeof(half) == sizeof(bfloat16)
  args.ldg_key_stride = param.total_seqlen_stride_k * blk_param.tile_n * sizeof(mutlass::half_t);
  args.total_seqlen_q = param.total_seqlen_q;

  args.total_seqlen_stride_k = param.total_seqlen_stride_k;
  args.head_stride_k         = param.head_stride_k;

  args.total_seqlen_stride_out = param.total_seqlen_stride_out;
  args.head_stride_out         = param.head_stride_out;

  // sizeof(half) == sizeof(bfloat16)
  args.tile_size_q = blk_param.tile_m * blk_param.tile_k * sizeof(mutlass::half_t);
  args.tile_size_k = blk_param.tile_n * blk_param.tile_k * sizeof(mutlass::half_t);
  args.tile_size_v = blk_param.tile_hdim * blk_param.tile_k * sizeof(mutlass::half_t);

  args.tile_q_dim0 = blk_param.tile_k;
  args.tile_q_dim1 = 1;
  args.tile_q_dim2 = blk_param.tile_m;

  args.tile_k_dim0 = blk_param.tile_k;
  args.tile_k_dim1 = 1;
  args.tile_k_dim2 = blk_param.tile_n;

  args.tile_v_dim0 = blk_param.tile_hdim;
  args.tile_v_dim1 = 1;
  args.tile_v_dim2 = blk_param.tile_k;

  // this is varlen == this is NOT persistence
  MUlaunchConfig config;
  config.blockDimX      = blk_param.nr_thr;
  config.blockDimY      = 1;
  config.blockDimZ      = 1;
  config.gridDimX       = args.nheads;
  config.gridDimY       = args.batch;
  config.gridDimZ       = mutlass::ceil_div(args.max_seqlen_q, blk_param.tile_m);
  config.hStream        = reinterpret_cast<MUstream>(stream);
  config.sharedMemBytes = 0;
  config.attrs          = NULL;
  config.numAttrs       = 0;

  launch_asm(*blk_param.asm_func, config, args);
}

std::tuple<at::Tensor, at::Tensor> dispatch_flash_atten_asm(const at::Tensor& q,
                                                            const at::Tensor& k,
                                                            const at::Tensor& v,
                                                            const double      softmax_scale,
                                                            at::Tensor&       out,
                                                            at::Tensor&       out_lse) {
  CHECK_MP31("dispatch_flash_atten_asm");
  at::TensorArg targs[]{{q, "q", 0}, {k, "k", 1}, {v, "v", 2}, {out, "out", 3}, {out_lse, "out_lse", 4}};
  at::checkAllSameGPU(__func__, targs);

  CHECK_TENSOR_AND_LAST_DIM_CONTIGUOUS(q, 4);
  CHECK_TENSOR_AND_LAST_DIM_CONTIGUOUS(k, 4);
  CHECK_TENSOR_AND_LAST_DIM_CONTIGUOUS(v, 4);
  CHECK_TENSOR_AND_CONTIGUOUS(out, 4);
  CHECK_TENSOR_AND_CONTIGUOUS(out_lse, 3);

  TORCH_CHECK(
      q.scalar_type() == k.scalar_type() && k.scalar_type() == v.scalar_type() && out.scalar_type() == q.scalar_type(),
      "dispatch_flash_atten_asm() qkv and out must have same data type!")

  c10::musa::OptionalMUSAGuard guard(q.device());
  FlashAttenASMParam           param;

  param.data_type = tensor_to_data_type(q);
  TORCH_CHECK(is_half_or_bf16(param.data_type), "dispatch_flash_atten_asm() qkv must be half or bf16!");

  // shape
  // bshd
  param.batch      = q.size(0);
  param.seqlen_q   = q.size(1);
  param.nr_heads   = q.size(2);
  param.headdim_qk = q.size(3);

  param.seqlen_kv   = k.size(1);
  param.nr_heads_kv = k.size(2);

  param.headdim_v = v.size(3);

  TORCH_CHECK(param.headdim_qk == 128 || param.headdim_qk == 192,
              "dispatch_flash_atten_asm() headdim_qk must be 128 or 192!");
  TORCH_CHECK(param.headdim_v == 128, "dispatch_flash_atten_asm() headdim_v must be 128!");

  CHECK_SHAPE(q, param.batch, param.seqlen_q, param.nr_heads, param.headdim_qk);
  CHECK_SHAPE(k, param.batch, param.seqlen_kv, param.nr_heads_kv, param.headdim_qk);
  CHECK_SHAPE(v, param.batch, param.seqlen_kv, param.nr_heads_kv, param.headdim_v);
  CHECK_SHAPE(out, param.batch, param.seqlen_q, param.nr_heads, param.headdim_v);
  CHECK_SHAPE(out_lse, param.batch, param.nr_heads, param.seqlen_q);

  // stride
  // bshd
  param.batch_stride_q = q.stride(0);
  param.head_stride_q  = q.stride(2);
  param.seq_stride_q   = q.stride(1);

  param.batch_stride_k = k.stride(0);
  param.head_stride_k  = k.stride(2);
  param.seq_stride_k   = k.stride(1);

  param.batch_stride_v = v.stride(0);
  param.head_stride_v  = v.stride(2);
  param.seq_stride_v   = v.stride(1);

  param.batch_stride_out = out.stride(0);
  param.head_stride_out  = out.stride(2);
  param.seq_stride_out   = out.stride(1);

  param.nr_k          = k.numel();
  param.softmax_scale = softmax_scale;

  param.p_q = q.data_ptr();
  param.p_k = k.data_ptr();
  param.p_v = v.data_ptr();

  param.p_output     = out.data_ptr();
  param.p_lse_output = out_lse.data_ptr();

  musaStream_t stream         = at::musa::getCurrentMUSAStream().stream();
  int          current_device = at::musa::current_device();

  flash_atten_asm_launch(param, stream, current_device);

  return std::make_tuple(out, out_lse);
}

std::tuple<at::Tensor, at::Tensor> dispatch_flash_atten_varlen_asm(const at::Tensor& q,
                                                                   const at::Tensor& k,
                                                                   const at::Tensor& v,
                                                                   const at::Tensor& input_cu_seqlen_q,
                                                                   const at::Tensor& input_cu_seqlen_k,
                                                                   const int64_t     max_seqlen_q,
                                                                   const int64_t     max_seqlen_kv,
                                                                   const double      softmax_scale,
                                                                   at::Tensor&       out,
                                                                   at::Tensor&       out_lse) {
  at::TensorArg targs[]{{q, "q", 0},
                        {k, "k", 1},
                        {v, "v", 2},
                        {input_cu_seqlen_q, "input_cu_seqlen_q", 3},
                        {input_cu_seqlen_k, "input_cu_seqlen_k", 4},
                        {out, "out", 5},
                        {out_lse, "out_lse", 6}};
  at::checkAllSameGPU(__func__, targs);

  CHECK_TENSOR_AND_LAST_DIM_CONTIGUOUS(q, 3);
  CHECK_TENSOR_AND_LAST_DIM_CONTIGUOUS(k, 3);
  CHECK_TENSOR_AND_LAST_DIM_CONTIGUOUS(v, 3);
  CHECK_TENSOR_AND_CONTIGUOUS(out, 3);
  CHECK_TENSOR_AND_CONTIGUOUS(out_lse, 2);
  CHECK_TENSOR_AND_CONTIGUOUS(input_cu_seqlen_q, 1);
  CHECK_TENSOR_AND_CONTIGUOUS(input_cu_seqlen_k, 1);
  TORCH_CHECK(input_cu_seqlen_q.scalar_type() == at::kInt,
              "dispatch_flash_atten_varlen_asm() input_cu_seqlen_q must be int!");
  TORCH_CHECK(input_cu_seqlen_k.scalar_type() == at::kInt,
              "dispatch_flash_atten_varlen_asm() input_cu_seqlen_k must be int!");
  TORCH_CHECK(input_cu_seqlen_k.size(0) == input_cu_seqlen_q.size(0),
              "dispatch_flash_atten_varlen_asm() input_cu_seqlen_k and input_cu_seqlen_q must have "
              "same size!");
  TORCH_CHECK(input_cu_seqlen_k.size(0) > 0,
              "dispatch_flash_atten_varlen_asm() input_cu_seqlen_k len must be greater than 0!");

  FlashAttenVarlenASMParam param;

  param.data_type = tensor_to_data_type(q);
  TORCH_CHECK(is_half_or_bf16(param.data_type), "dispatch_flash_atten_varlen_asm() qkv must be half or bf16!");

  param.batch = input_cu_seqlen_q.size(0) - 1;

  // shape
  param.total_seqlen_q = q.size(0);
  param.nr_heads       = q.size(1);
  param.headdim_qk     = q.size(2);

  param.total_seqlen_kv = k.size(0);
  param.nr_heads_kv     = k.size(1);

  param.headdim_v = v.size(2);

  TORCH_CHECK(param.headdim_qk == 128 || param.headdim_qk == 192,
              "dispatch_flash_atten_varlen_asm() headdim_qk must be 128 or 192!");
  TORCH_CHECK(param.nr_heads >= param.nr_heads_kv,
              "dispatch_flash_atten_varlen_asm() nr_heads must be greater than nr_heads_kv!")
  TORCH_CHECK(param.nr_heads % param.nr_heads_kv == 0,
              "dispatch_flash_atten_varlen_asm() nr_heads must be divisible by nr_heads_kv!")

  CHECK_SHAPE(q, param.total_seqlen_q, param.nr_heads, param.headdim_qk);
  CHECK_SHAPE(k, param.total_seqlen_kv, param.nr_heads_kv, param.headdim_qk);
  CHECK_SHAPE(v, param.total_seqlen_kv, param.nr_heads_kv, param.headdim_v);
  CHECK_SHAPE(out, param.total_seqlen_q, param.nr_heads, param.headdim_v);
  CHECK_SHAPE(out_lse, param.nr_heads, param.total_seqlen_q);

  // stride
  param.total_seqlen_stride_q = q.stride(0);
  param.head_stride_q         = q.stride(1);

  param.total_seqlen_stride_k = k.stride(0);
  param.head_stride_k         = k.stride(1);

  param.total_seqlen_stride_v = v.stride(0);
  param.head_stride_v         = v.stride(1);

  param.total_seqlen_stride_out = out.stride(0);
  param.head_stride_out         = out.stride(1);

  param.nr_k          = k.numel();
  param.max_seqlen_q  = max_seqlen_q;
  param.max_seqlen_kv = max_seqlen_kv;

  param.p_q = q.data_ptr();
  param.p_k = k.data_ptr();
  param.p_v = v.data_ptr();

  param.softmax_scale = softmax_scale;

  param.p_input_cu_seqlen_q = input_cu_seqlen_q.data_ptr();
  param.p_input_cu_seqlen_k = input_cu_seqlen_k.data_ptr();

  param.p_output     = out.data_ptr();
  param.p_lse_output = out_lse.data_ptr();

  musaStream_t stream         = at::musa::getCurrentMUSAStream().stream();
  int          current_device = at::musa::current_device();

  flash_atten_varlen_asm_launch(param, stream, current_device);

  return std::make_tuple(out, out_lse);
}

std::tuple<at::Tensor, at::Tensor> flash_atten_varlen_asm(const at::Tensor&         q,
                                                          const at::Tensor&         k,
                                                          const at::Tensor&         v,
                                                          const double              softmax_scale,
                                                          at::Tensor&               out,
                                                          at::Tensor&               out_lse,
                                                          std::optional<at::Tensor> input_cu_seqlen_q,
                                                          std::optional<at::Tensor> input_cu_seqlen_k,
                                                          std::optional<int64_t>    max_seqlen_q,
                                                          std::optional<int64_t>    max_seqlen_kv) {
  CHECK_MP31("flash_atten_varlen_asm");

  TORCH_CHECK(
      q.scalar_type() == k.scalar_type() && k.scalar_type() == v.scalar_type() && out.scalar_type() == q.scalar_type(),
      "flash_atten_varlen_asm() qkv & out must have same data type!")

  c10::musa::OptionalMUSAGuard guard(q.device());

  bool is_varlen = input_cu_seqlen_q.has_value() || input_cu_seqlen_k.has_value() || max_seqlen_q.has_value() ||
                   max_seqlen_kv.has_value();

  if (is_varlen) {
    TORCH_CHECK(input_cu_seqlen_q.has_value(),
                "flash_atten_varlen_asm() is_varlen is true! input_cu_seqlen_q must be provided!");
    TORCH_CHECK(input_cu_seqlen_k.has_value(),
                "flash_atten_varlen_asm() is_varlen is true! input_cu_seqlen_k must be provided!");
    TORCH_CHECK(max_seqlen_q.has_value(), "flash_atten_varlen_asm() is_varlen is true! max_seqlen_q must be provided!");
    TORCH_CHECK(max_seqlen_kv.has_value(),
                "flash_atten_varlen_asm() is_varlen is true! max_seqlen_kv must be provided!");
    return dispatch_flash_atten_varlen_asm(q,
                                           k,
                                           v,
                                           input_cu_seqlen_q.value(),
                                           input_cu_seqlen_k.value(),
                                           max_seqlen_q.value(),
                                           max_seqlen_kv.value(),
                                           softmax_scale,
                                           out,
                                           out_lse);
  } else {
    // is NOT varlen
    return dispatch_flash_atten_asm(q, k, v, softmax_scale, out, out_lse);
  }
}
