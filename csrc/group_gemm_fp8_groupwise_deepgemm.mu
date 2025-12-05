
#include <musa.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <mutlass/fast_math.h>
#include <torch/torch.h>
#include <torch_musa/csrc/core/MUSAGuard.h>

#include <iostream>
#include <mute/algorithm/tuple_algorithms.hpp>
#include <mute/arch/copy_mp31_desc.hpp>
#include <vector>

#include "asm_common.hpp"
#include "group_gemm_fp8_groupwise_deepgemm_asm.muh"
#include "mate_utils.muh"
#include "mubin/mp31/mp31_gemm_mubin.hpp"
#include "torch_utils.hpp"

void mp31_fp8_gemm_nt_m_grouped_contiguous_asm_launch(const GroupScalingGEMMParam& param,
                                                      musaStream_t                 stream,
                                                      int                          device_id) {
  static GroupGEMMDeepGEMMASMDispatcher dispatcher;

  auto blk_param = dispatcher(param, 3);

  musaDeviceProp prop;
  MATE_MUSA_RUNTIME_CHECK(musaGetDeviceProperties(&prop, device_id));
  int nr_mp = prop.multiProcessorCount;

  constexpr int batch = 1;

  TmeDesc tensor_desc_a(mute::make_tuple(param.k, param.m, batch),
                        mute::make_tuple(param.stride0_a, param.stride1_a),
                        param.p_a,
                        MU_TENSOR_DESCRIPTOR_DATA_TYPE_INT8);
  TmeDesc tensor_desc_b_0(mute::make_tuple(param.k, param.n, param.nr_group),
                          mute::make_tuple(param.stride0_b, param.stride1_b),
                          param.p_b,
                          MU_TENSOR_DESCRIPTOR_DATA_TYPE_INT8);

  int grid_y         = mutlass::ceil_div(param.m, blk_param.tile_m);
  int grid_x         = mutlass::ceil_div(param.n, blk_param.tile_n);
  int grid_z         = 1;
  int gridy_in_group = grid_y;

  int swizzle_dim0 = 0;
  int swizzle_dim1 = 0;
  if (blk_param.switch_swizzle == 0) {
    swizzle_dim0 = grid_x;
    swizzle_dim1 = grid_y;
  } else {
    swizzle_dim0 = grid_y;
    swizzle_dim1 = grid_x;
  }
  int macro_tile_size = blk_param.macro_tile_x * swizzle_dim1;
  int res_tile_x      = swizzle_dim0 % blk_param.macro_tile_x;

  auto fast_macro_tile_x    = mutlass::FastDivmod(blk_param.macro_tile_x);
  auto fast_res_tile_x      = get_fast_div_mod(res_tile_x);
  auto fast_macro_tile_size = mutlass::FastDivmod(macro_tile_size);
  auto fast_batch           = mutlass::FastDivmod(batch);
  auto fast_xytile          = mutlass::FastDivmod(grid_y * grid_x);
  auto fast_gridx           = mutlass::FastDivmod(grid_x);
  auto fast_nr_block_group  = mutlass::FastDivmod(gridy_in_group * grid_x);

  ASMGroupGEMMArgs args;
  args.output_ptr = param.p_d;

  args.a_desc = tensor_desc_a.desc;
  args.b_desc = tensor_desc_b_0.desc;

  args.robust_input_a_scale = mute::make_robust_desc(static_cast<float*>(param.p_scale_a), param.scale_a_nr_elem).reg;
  args.robust_input_b_scale = mute::make_robust_desc(static_cast<float*>(param.p_scale_b), param.scale_b_nr_elem).reg;

  args.group_idx_ptr = static_cast<int*>(param.p_m_indices);

  args.scale_a_mode = blk_param.scale_a_mode;
  args.scale_b_mode = blk_param.scale_b_mode;
  args.scale_d_mode = blk_param.scale_d_mode;

  args.scale_a_m            = param.scale_a_m;
  args.scale_a_k            = param.scale_a_k;
  args.scale_b_k            = param.scale_b_k;
  args.scale_b_n            = param.scale_b_n;
  args.batch_stride_scale_a = args.scale_a_m * args.scale_a_k;
  args.batch_stride_scale_b = args.scale_b_k * args.scale_b_n;

  args.m        = param.m;
  args.n        = param.n;
  args.k        = param.k;
  args.nr_group = param.nr_group;

  args.ldd = param.n;
  args.ldc = param.n;

  args.total_tile     = grid_x * grid_y * grid_z;
  args.mask_m_max     = param.m / param.nr_group;
  args.macro_bidx_max = swizzle_dim0 / blk_param.macro_tile_x * blk_param.macro_tile_x;
  args.macro_bid_max  = swizzle_dim0 / blk_param.macro_tile_x * blk_param.macro_tile_x * swizzle_dim1;

  args.batch_stride_d = param.stride1_d;
  args.batch_stride_c = args.batch_stride_d;

  args.k_part       = 0;
  args.k_part_block = param.k;
  args.ldkpart      = mutlass::ceil_div(param.n, blk_param.tile_n) * blk_param.tile_n;
  args.kpart_batch_stride_c =
      static_cast<size_t>(mutlass::ceil_div(param.m, blk_param.tile_m)) * blk_param.tile_m * args.ldkpart;

  args.fast_xytile_ori = fast_xytile.divisor;
  args.fast_xytile_mul = fast_xytile.multiplier;
  args.fast_xytile_sft = fast_xytile.shift_right;

  args.fast_batch_ori = fast_batch.divisor;
  args.fast_batch_mul = fast_batch.multiplier;
  args.fast_batch_sft = fast_batch.shift_right;

  args.fast_nr_block_group_ori = fast_nr_block_group.divisor;
  args.fast_nr_block_group_mul = fast_nr_block_group.multiplier;
  args.fast_nr_block_group_sft = fast_nr_block_group.shift_right;

  args.fast_gridx_ori = fast_gridx.divisor;
  args.fast_gridx_mul = fast_gridx.multiplier;
  args.fast_gridx_sft = fast_gridx.shift_right;

  args.max_tile_y = swizzle_dim1 - 1;
  args.quant_tile = param.quant_tile;

  args.fast_macro_tile_x_ori = fast_macro_tile_x.divisor;
  args.fast_macro_tile_x_mul = fast_macro_tile_x.multiplier;
  args.fast_macro_tile_x_sft = fast_macro_tile_x.shift_right;

  args.fast_res_tile_x_ori = fast_res_tile_x.divisor;
  args.fast_res_tile_x_mul = fast_res_tile_x.multiplier;
  args.fast_res_tile_x_sft = fast_res_tile_x.shift_right;

  args.fast_macro_tile_size_ori = fast_macro_tile_size.divisor;
  args.fast_macro_tile_size_mul = fast_macro_tile_size.multiplier;
  args.fast_macro_tile_size_sft = fast_macro_tile_size.shift_right;

  args.tile_a_dim0 = blk_param.tile_a_dim0;
  args.tile_a_dim1 = blk_param.tile_a_dim1;
  args.tile_a_dim2 = blk_param.tile_a_dim2;
  args.tile_b_dim0 = blk_param.tile_b_dim0;
  args.tile_b_dim1 = blk_param.tile_b_dim1;
  args.tile_b_dim2 = blk_param.tile_b_dim2;
  args.tile_c_dim0 = blk_param.tile_c_dim0;
  args.tile_c_dim1 = blk_param.tile_c_dim1;
  args.tile_c_dim2 = blk_param.tile_c_dim2;

  MUlaunchConfig config;
  config.blockDimX      = blk_param.nr_thr;
  config.blockDimY      = 1;
  config.blockDimZ      = 1;
  config.gridDimX       = std::min(nr_mp, args.total_tile);
  config.gridDimY       = 1;
  config.gridDimZ       = 1;
  config.hStream        = reinterpret_cast<MUstream>(stream);
  config.sharedMemBytes = 0;
  config.attrs          = NULL;
  config.numAttrs       = 0;

  launch_asm(*blk_param.asm_func, config, args);
}

at::Tensor mp31_fp8_gemm_nt_m_grouped_contiguous(const at::Tensor&                            a,
                                                 const at::Tensor&                            b,
                                                 const at::Tensor&                            scale_a,
                                                 const at::Tensor&                            scale_b,
                                                 const at::Tensor&                            m_indices,
                                                 const std::tuple<int64_t, int64_t, int64_t>& scale_granularity_mnk,
                                                 at::Tensor&                                  d,
                                                 const int64_t                                select_tile_m) {
  // Input Shape
  // shape a: (m, k)
  // shape b: (nr_group, n, k)
  // shape d: (m, n)
  // shape scale_a: (m, k / quant_tile)
  // shape scale_b: (nr_group, n / quant_tile, k / quant_tile)
  // shape m_indices: (m, )

  CHECK_MP31("mp31_fp8_gemm_nt_m_grouped_contiguous");
  at::TensorArg targs[]{{a, "a", 0},
                        {b, "b", 1},
                        {scale_a, "scale_a", 2},
                        {scale_b, "scale_b", 3},
                        {m_indices, "m_indices", 4},
                        {d, "d", 5}};
  at::checkAllSameGPU(__func__, targs);

  CHECK_TENSOR_AND_LAST_DIM_CONTIGUOUS(a, 2);
  CHECK_TENSOR_AND_LAST_DIM_CONTIGUOUS(b, 3);
  CHECK_TENSOR_AND_CONTIGUOUS(d, 2);
  CHECK_TENSOR_AND_CONTIGUOUS(scale_a, 2);
  CHECK_TENSOR_AND_CONTIGUOUS(scale_b, 3);
  CHECK_TENSOR_AND_CONTIGUOUS(m_indices, 1);
  TORCH_CHECK(scale_a.scalar_type() == at::kFloat, "mp31_fp8_gemm_nt_m_grouped_contiguous: scale_a must be float type");
  TORCH_CHECK(scale_a.scalar_type() == at::kFloat, "mp31_fp8_gemm_nt_m_grouped_contiguous: scale_b must be float type");
  TORCH_CHECK(m_indices.scalar_type() == at::kInt,
              "mp31_fp8_gemm_nt_m_grouped_contiguous: m_indices must be int32 type");

  at::musa::OptionalMUSAGuard guard(a.device());
  GroupScalingGEMMParam       param;

  param.type_a = tensor_to_data_type(a);
  param.type_b = tensor_to_data_type(b);
  param.type_d = tensor_to_data_type(d);

  TORCH_CHECK(is_fp8_type(param.type_a), "mp31_fp8_gemm_nt_m_grouped_contiguous: a must be fp8 type");
  TORCH_CHECK(is_fp8_type(param.type_b), "mp31_fp8_gemm_nt_m_grouped_contiguous: b must be fp8 type");
  TORCH_CHECK(param.type_d == DataType::BF16 || param.type_d == DataType::FP16,
              "mp31_fp8_gemm_nt_m_grouped_contiguous: d must be bf16 or fp16 type");

  param.m        = a.size(0);
  param.n        = b.size(1);
  param.k        = a.size(1);
  param.nr_group = b.size(0);

  param.quant_tile = std::get<2>(scale_granularity_mnk);
  if (param.quant_tile != 128) {
    throw std::runtime_error("mp31_fp8_gemm_nt_m_grouped_contiguous: quant_tile (scale_granularity_k) must be 128!");
  }
  param.select_tile_m = select_tile_m;
  if (param.select_tile_m != 128 && param.select_tile_m != 256) {
    throw std::runtime_error("mp31_fp8_gemm_nt_m_grouped_contiguous: select_tile_m must be 128 or 256!");
  }

  auto batch_a    = a.unsqueeze(0);
  auto batch_d    = b.unsqueeze(0);
  param.stride0_a = batch_a.stride(1);
  param.stride1_a = batch_a.stride(0);
  param.stride0_b = b.stride(1);
  param.stride1_b = b.stride(0);
  param.stride0_d = batch_d.stride(1);
  param.stride1_d = batch_d.stride(0);

  CHECK_SHAPE(scale_a, param.m, mutlass::ceil_div(param.k, param.quant_tile));
  CHECK_SHAPE(scale_b,
              param.nr_group,
              mutlass::ceil_div(param.n, param.quant_tile),
              mutlass::ceil_div(param.k, param.quant_tile));
  CHECK_SHAPE(d, param.m, param.n);
  CHECK_SHAPE(m_indices, param.m);

  param.scale_a_m       = scale_a.size(0);
  param.scale_a_k       = scale_a.size(1);
  param.scale_a_nr_elem = scale_a.numel();
  param.scale_b_n       = scale_b.size(1);
  param.scale_b_k       = scale_b.size(2);
  param.scale_b_nr_elem = scale_b.numel();

  param.p_a         = a.data_ptr();
  param.p_b         = b.data_ptr();
  param.p_d         = d.data_ptr();
  param.p_scale_a   = scale_a.data_ptr();
  param.p_scale_b   = scale_b.data_ptr();
  param.p_m_indices = m_indices.data_ptr();

  musaStream_t stream         = at::musa::getCurrentMUSAStream().stream();
  int          current_device = at::musa::current_device();

  mp31_fp8_gemm_nt_m_grouped_contiguous_asm_launch(param, stream, current_device);

  return d;
}

void mp31_fp8_gemm_nt_m_grouped_masked_asm_launch(const GroupScalingGEMMParam& param,
                                                  musaStream_t                 stream,
                                                  int                          device_id) {
  static GroupGEMMDeepGEMMASMDispatcher dispatcher;
  auto                                  blk_param = dispatcher(param, 4);

  musaDeviceProp prop;
  MATE_MUSA_RUNTIME_CHECK(musaGetDeviceProperties(&prop, device_id));
  int nr_mp = prop.multiProcessorCount;

  constexpr int batch = 1;

  int max_m = param.m / param.nr_group;

  TmeDesc tensor_desc_a(mute::make_tuple(param.k, param.m, batch),
                        mute::make_tuple(param.stride0_a, param.stride1_a),
                        param.p_a,
                        MU_TENSOR_DESCRIPTOR_DATA_TYPE_INT8);
  TmeDesc tensor_desc_b_0(mute::make_tuple(param.k, param.n, param.nr_group),
                          mute::make_tuple(param.stride0_b, param.stride1_b),
                          param.p_b,
                          MU_TENSOR_DESCRIPTOR_DATA_TYPE_INT8);

  int gridy_in_group = mutlass::ceil_div(max_m, blk_param.tile_m);
  int grid_y         = gridy_in_group * param.nr_group;
  int grid_x         = mutlass::ceil_div(param.n, blk_param.tile_n);
  int grid_z         = 1;

  int swizzle_dim0 = 0;
  int swizzle_dim1 = 0;
  if (blk_param.switch_swizzle == 0) {
    swizzle_dim0 = grid_x;
    swizzle_dim1 = grid_y;
  } else {
    swizzle_dim0 = grid_y;
    swizzle_dim1 = grid_x;
  }
  int macro_tile_size = blk_param.macro_tile_x * swizzle_dim1;
  int res_tile_x      = swizzle_dim0 % blk_param.macro_tile_x;

  auto fast_macro_tile_x    = mutlass::FastDivmod(blk_param.macro_tile_x);
  auto fast_res_tile_x      = get_fast_div_mod(res_tile_x);
  auto fast_macro_tile_size = mutlass::FastDivmod(macro_tile_size);
  auto fast_batch           = mutlass::FastDivmod(batch);
  auto fast_xytile          = mutlass::FastDivmod(grid_y * grid_x);
  auto fast_gridx           = mutlass::FastDivmod(grid_x);
  auto fast_nr_block_group  = mutlass::FastDivmod(gridy_in_group * grid_x);

  ASMGroupGEMMArgs args;
  args.output_ptr = param.p_d;

  args.a_desc = tensor_desc_a.desc;
  args.b_desc = tensor_desc_b_0.desc;

  args.robust_input_a_scale = mute::make_robust_desc((float*)param.p_scale_a, param.scale_a_nr_elem).reg;
  args.robust_input_b_scale = mute::make_robust_desc((float*)param.p_scale_b, param.scale_b_nr_elem).reg;

  args.group_idx_ptr = static_cast<int*>(param.p_m_indices);

  args.scale_a_mode = blk_param.scale_a_mode;
  args.scale_b_mode = blk_param.scale_b_mode;
  args.scale_d_mode = blk_param.scale_d_mode;

  args.scale_a_m            = param.scale_a_m;
  args.scale_a_k            = param.scale_a_k;
  args.scale_b_k            = param.scale_b_k;
  args.scale_b_n            = param.scale_b_n;
  args.batch_stride_scale_a = args.scale_a_m * args.scale_a_k;
  args.batch_stride_scale_b = args.scale_b_k * args.scale_b_n;

  args.m        = param.m;
  args.n        = param.n;
  args.k        = param.k;
  args.nr_group = param.nr_group;

  args.ldd = param.n;
  args.ldc = param.n;

  args.total_tile     = grid_x * grid_y * grid_z;
  args.mask_m_max     = param.m / param.nr_group;
  args.macro_bidx_max = swizzle_dim0 / blk_param.macro_tile_x * blk_param.macro_tile_x;
  args.macro_bid_max  = swizzle_dim0 / blk_param.macro_tile_x * blk_param.macro_tile_x * swizzle_dim1;

  args.batch_stride_d = param.stride1_d;
  args.batch_stride_c = args.batch_stride_d;

  args.k_part       = 0;
  args.k_part_block = param.k;
  args.ldkpart      = mutlass::ceil_div(param.n, blk_param.tile_n) * blk_param.tile_n;
  args.kpart_batch_stride_c =
      static_cast<size_t>(mutlass::ceil_div(param.m, blk_param.tile_m)) * blk_param.tile_m * args.ldkpart;

  args.fast_xytile_ori = fast_xytile.divisor;
  args.fast_xytile_mul = fast_xytile.multiplier;
  args.fast_xytile_sft = fast_xytile.shift_right;

  args.fast_batch_ori = fast_batch.divisor;
  args.fast_batch_mul = fast_batch.multiplier;
  args.fast_batch_sft = fast_batch.shift_right;

  args.fast_nr_block_group_ori = fast_nr_block_group.divisor;
  args.fast_nr_block_group_mul = fast_nr_block_group.multiplier;
  args.fast_nr_block_group_sft = fast_nr_block_group.shift_right;

  args.fast_gridx_ori = fast_gridx.divisor;
  args.fast_gridx_mul = fast_gridx.multiplier;
  args.fast_gridx_sft = fast_gridx.shift_right;

  args.max_tile_y = swizzle_dim1 - 1;
  args.quant_tile = param.quant_tile;

  args.fast_macro_tile_x_ori = fast_macro_tile_x.divisor;
  args.fast_macro_tile_x_mul = fast_macro_tile_x.multiplier;
  args.fast_macro_tile_x_sft = fast_macro_tile_x.shift_right;

  args.fast_res_tile_x_ori = fast_res_tile_x.divisor;
  args.fast_res_tile_x_mul = fast_res_tile_x.multiplier;
  args.fast_res_tile_x_sft = fast_res_tile_x.shift_right;

  args.fast_macro_tile_size_ori = fast_macro_tile_size.divisor;
  args.fast_macro_tile_size_mul = fast_macro_tile_size.multiplier;
  args.fast_macro_tile_size_sft = fast_macro_tile_size.shift_right;

  args.tile_a_dim0 = blk_param.tile_a_dim0;
  args.tile_a_dim1 = blk_param.tile_a_dim1;
  args.tile_a_dim2 = blk_param.tile_a_dim2;
  args.tile_b_dim0 = blk_param.tile_b_dim0;
  args.tile_b_dim1 = blk_param.tile_b_dim1;
  args.tile_b_dim2 = blk_param.tile_b_dim2;
  args.tile_c_dim0 = blk_param.tile_c_dim0;
  args.tile_c_dim1 = blk_param.tile_c_dim1;
  args.tile_c_dim2 = blk_param.tile_c_dim2;

  MUlaunchConfig config;
  config.blockDimX      = blk_param.nr_thr;
  config.blockDimY      = 1;
  config.blockDimZ      = 1;
  config.gridDimX       = std::min(nr_mp, args.total_tile);
  config.gridDimY       = 1;
  config.gridDimZ       = 1;
  config.hStream        = reinterpret_cast<MUstream>(stream);
  config.sharedMemBytes = 0;
  config.attrs          = NULL;
  config.numAttrs       = 0;

  launch_asm(*blk_param.asm_func, config, args);
}

at::Tensor mp31_fp8_gemm_nt_m_grouped_masked(const at::Tensor&                            a,
                                             const at::Tensor&                            b,
                                             const at::Tensor&                            scale_a,
                                             const at::Tensor&                            scale_b,
                                             const at::Tensor&                            masked_m,
                                             int64_t                                      expected_m,
                                             const std::tuple<int64_t, int64_t, int64_t>& scale_granularity_mnk,
                                             at::Tensor&                                  d,
                                             const int64_t                                select_tile_m) {
  // Input Shape
  // shape a: (nr_group, max_m, k)
  // shape b: (nr_group, n, k)
  // shape d: (nr_group, max_m, n)
  // shape scale_a: (nr_group, max_m, k / quant_tile)
  // shape scale_b: (nr_group, n / quant_tile, k / quant_tile)
  // shape masked_m: (nr_group, )

  CHECK_MP31("mp31_fp8_gemm_nt_m_grouped_masked");
  at::TensorArg targs[]{{a, "a", 0},
                        {b, "b", 1},
                        {scale_a, "scale_a", 2},
                        {scale_b, "scale_b", 3},
                        {masked_m, "masked_m", 4},
                        {d, "d", 5}};
  at::checkAllSameGPU(__func__, targs);

  CHECK_TENSOR_AND_LAST_DIM_CONTIGUOUS(a, 3);
  CHECK_TENSOR_AND_LAST_DIM_CONTIGUOUS(b, 3);

  CHECK_TENSOR_AND_CONTIGUOUS(d, 3);
  CHECK_TENSOR_AND_CONTIGUOUS(scale_a, 3);
  CHECK_TENSOR_AND_CONTIGUOUS(scale_b, 3);
  CHECK_TENSOR_AND_CONTIGUOUS(masked_m, 1);
  TORCH_CHECK(scale_a.scalar_type() == at::kFloat, "mp31_fp8_gemm_nt_m_grouped_masked: scale_a must be float type");
  TORCH_CHECK(scale_b.scalar_type() == at::kFloat, "mp31_fp8_gemm_nt_m_grouped_masked: scale_b must be float type");
  TORCH_CHECK(masked_m.scalar_type() == at::kInt, "mp31_fp8_gemm_nt_m_grouped_masked: masked_m must be int32 type");

  at::musa::OptionalMUSAGuard guard(a.device());

  GroupScalingGEMMParam param;
  param.type_a = tensor_to_data_type(a);
  param.type_b = tensor_to_data_type(b);
  param.type_d = tensor_to_data_type(d);

  TORCH_CHECK(is_fp8_type(param.type_a), "mp31_fp8_gemm_nt_m_grouped_masked: a must be fp8 type");
  TORCH_CHECK(is_fp8_type(param.type_b), "mp31_fp8_gemm_nt_m_grouped_masked: b must be fp8 type");
  TORCH_CHECK(param.type_d == DataType::BF16 || param.type_d == DataType::FP16,
              "mp31_fp8_gemm_nt_m_grouped_masked: d must be bf16 or fp16 type");

  int max_m      = a.size(1);
  param.nr_group = a.size(0);
  param.m        = max_m * param.nr_group;
  param.n        = b.size(1);
  param.k        = b.size(2);

  param.quant_tile = std::get<2>(scale_granularity_mnk);
  if (param.quant_tile != 128) {
    throw std::runtime_error("mp31_fp8_gemm_nt_m_grouped_masked quant_tile (scale_granularity_k) must 128!");
  }
  param.select_tile_m = select_tile_m;
  if (param.select_tile_m != 0 && param.select_tile_m != 128 && param.select_tile_m != 256) {
    throw std::runtime_error("mp31_fp8_gemm_nt_m_grouped_masked select_tile_m must 0, 128 or 256!");
  }
  param.expected_m = expected_m;

  auto batch_a    = a.unsqueeze(0);
  auto batch_d    = b.unsqueeze(0);
  param.stride0_a = batch_a.stride(2);
  param.stride1_a = batch_a.stride(0);
  param.stride0_b = b.stride(1);
  param.stride1_b = b.stride(0);
  param.stride0_d = batch_d.stride(2);
  param.stride1_d = batch_d.stride(0);

  CHECK_SHAPE(scale_a, param.nr_group, max_m, mutlass::ceil_div(param.k, param.quant_tile));
  CHECK_SHAPE(scale_b,
              param.nr_group,
              mutlass::ceil_div(param.n, param.quant_tile),
              mutlass::ceil_div(param.k, param.quant_tile));
  CHECK_SHAPE(d, param.nr_group, max_m, param.n);
  CHECK_SHAPE(masked_m, param.nr_group);

  param.scale_a_m       = scale_a.size(0) * scale_a.size(1);
  param.scale_a_k       = scale_a.size(2);
  param.scale_a_nr_elem = scale_a.numel();
  param.scale_b_n       = scale_b.size(1);
  param.scale_b_k       = scale_b.size(2);
  param.scale_b_nr_elem = scale_b.numel();

  param.p_a         = a.data_ptr();
  param.p_b         = b.data_ptr();
  param.p_d         = d.data_ptr();
  param.p_scale_a   = scale_a.data_ptr();
  param.p_scale_b   = scale_b.data_ptr();
  param.p_m_indices = masked_m.data_ptr();

  musaStream_t stream         = at::musa::getCurrentMUSAStream().stream();
  int          current_device = at::musa::current_device();

  mp31_fp8_gemm_nt_m_grouped_masked_asm_launch(param, stream, current_device);

  return d;
}
