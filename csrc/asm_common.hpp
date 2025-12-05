
#pragma once

#include <mute/arch/copy_mp31_desc.hpp>

#include "mate_utils.muh"
#include "musa.h"

#define GEMM_ASM_KERNEL(A_TYPE,       \
                        B_TYPE,       \
                        D_TYPE,       \
                        GROUP_MODE,   \
                        TRANS_A,      \
                        TRANS_B,      \
                        NR_THREAD,    \
                        TILE_M,       \
                        TILE_N,       \
                        TILE_K_BYTE,  \
                        QUANT_MODE_A, \
                        QUANT_MODE_B, \
                        QUANT_SZ)     \
  A_TYPE##B_TYPE##D_TYPE##D_TYPE##ssgemm_gm##GROUP_MODE##_##TRANS_A##TRANS_B##_tce_##NR_THREAD##_##TILE_M##x##TILE_N##B##TILE_K_BYTE##_epilogue_##QUANT_MODE_A##_##QUANT_MODE_B##_##QUANT_SZ

#define GEMM_ASM_KERNEL_STRING(A_TYPE,                                                                         \
                               B_TYPE,                                                                         \
                               D_TYPE,                                                                         \
                               GROUP_MODE,                                                                     \
                               TRANS_A,                                                                        \
                               TRANS_B,                                                                        \
                               NR_THREAD,                                                                      \
                               TILE_M,                                                                         \
                               TILE_N,                                                                         \
                               TILE_K_BYTE,                                                                    \
                               QUANT_MODE_A,                                                                   \
                               QUANT_MODE_B,                                                                   \
                               QUANT_SZ)                                                                       \
  #A_TYPE #B_TYPE #D_TYPE #D_TYPE "ssgemm_gm" #GROUP_MODE "_" #TRANS_A #TRANS_B "_tce_" #NR_THREAD "_" #TILE_M \
                                  "x" #TILE_N "B" #TILE_K_BYTE "_epilogue_" #QUANT_MODE_A "_" #QUANT_MODE_B    \
                                  "_" #QUANT_SZ

#define FA_ASM_KERNEL_BASE(DTYPE, SHAPE, SUFFIX) DTYPE##tce_flash_atten_##SHAPE##SUFFIX

#define FA_ASM_KERNEL_VARLEN(DTYPE, SHAPE) FA_ASM_KERNEL_BASE(DTYPE, SHAPE, _varlen_causal)

#define FA_ASM_KERNEL_PERSISTENCE(DTYPE, SHAPE) FA_ASM_KERNEL_BASE(DTYPE, SHAPE, _causal_persistence)

#define FA_ASM_KERNEL_BASE_STRING(DTYPE, SHAPE, SUFFIX) #DTYPE "tce_flash_atten_" #SHAPE #SUFFIX

#define FA_ASM_KERNEL_VARLEN_STRING(DTYPE, SHAPE) FA_ASM_KERNEL_BASE_STRING(DTYPE, SHAPE, _varlen_causal)

#define FA_ASM_KERNEL_PERSISTENCE_STRING(DTYPE, SHAPE) FA_ASM_KERNEL_BASE_STRING(DTYPE, SHAPE, _causal_persistence)

struct MateAsmKernel {
 public:
  MUmodule   asm_module;
  MUfunction asm_func;

 public:
  MateAsmKernel() = default;
  // TODO: optimize this to load
  MateAsmKernel(const unsigned char* path, const std::string& func_name) {
    MATE_MUSA_DRIVER_CHECK(muModuleLoadData(&asm_module, path));
    MATE_MUSA_DRIVER_CHECK(muModuleGetFunction(&asm_func, asm_module, func_name.c_str()));
  }

  void load(const std::string& path, const std::string& func_name) {
    MATE_MUSA_DRIVER_CHECK(muModuleLoad(&asm_module, path.c_str()));
    MATE_MUSA_DRIVER_CHECK(muModuleGetFunction(&asm_func, asm_module, func_name.c_str()));
  }

  void loadData(const void* path, const std::string& func_name) {
    MATE_MUSA_DRIVER_CHECK(muModuleLoadData(&asm_module, path));
    MATE_MUSA_DRIVER_CHECK(muModuleGetFunction(&asm_func, asm_module, func_name.c_str()));
  }

  ~MateAsmKernel() {
    MATE_MUSA_DRIVER_CHECK(muModuleUnload(asm_module));
  }

};  // struct MateAsmKernel

template <class Args>
static void launch_asm(const MUfunction& kernel, const MUlaunchConfig& config, Args& args) {
  size_t kernel_param_size = sizeof(Args);
  void*  kernel_args[]     = {
      MU_LAUNCH_PARAM_BUFFER_POINTER, &args, MU_LAUNCH_PARAM_BUFFER_SIZE, &kernel_param_size, MU_LAUNCH_PARAM_END};

  MATE_MUSA_DRIVER_CHECK(muLaunchKernelEx(&config, kernel, nullptr, kernel_args));
}
