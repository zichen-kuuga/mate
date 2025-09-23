#include <iostream>
#include <cstdint>
#include <cstdio>

int main() {
    int64_t num_splits = (1LL << 32) + 1; // 实际是 4294967297
    printf("as int64_t: %lld\n", num_splits);
    printf("printf %%ld: %ld\n", num_splits); // 打印可能出错
    printf("printf %%d: %d\n", (int)num_splits); // 打印 1
    printf("compare == 1: %d\n", (num_splits == 1));
}


/usr/local/musa/bin/mcc -MD -MF /workspace/mate/build/temp.linux-x86_64-cpython-310/csrc/fmha_pybind.o.d -I/workspace/mate/3rdparty/mutlass/include -I/workspace/mate/3rdparty/mutlass/experimental/fmha -I/usr/local/musa/include -I/usr/local/lib/python3.10/dist-packages/torch_musa/share/generated_cuda_compatible/aten/src -I/usr/local/lib/python3.10/dist-packages/torch_musa/share/generated_cuda_compatible/include -I/usr/local/lib/python3.10/dist-packages/torch_musa/share/generated_cuda_compatible/include/torch/csrc/api/include -I/usr/local/lib/python3.10/dist-packages/torch_musa/share/torch_musa_codegen -I/usr/local/lib/python3.10/dist-packages -I/usr/local/musa/include -I/usr/include/python3.10 -c -c /workspace/mate/csrc/fmha_pybind.mu -S --cuda-device-only -o temp.s -fPIC -Od3 -O2 -DNDEBUG -ffast-math -std=c++17 -fno-strict-aliasing --offload-arch=mp_31 -fmusa-flush-denormals-to-zero -mllvm -mtgpu-combine-instr-with-burst=0 -mllvm -mtgpu-enchanced-minreg-schedule=1 -mllvm -mtgpu-enable-preisel-sinking=0 -mllvm -mtgpu-attr-alloc-first=1 --offload-arch=mp_31 -march=native -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1016"' -DTORCH_EXTENSION_NAME=_C -D_GLIBCXX_USE_CXX11_ABI=1


/usr/local/musa/bin/mcc -MD -MF /home/dist/liang.li/mate/build/temp.linux-x86_64-cpython-310/csrc/mla_pybind.o.d -I/home/dist/liang.li/mate/3rdparty/mutlass/include -I/home/dist/liang.li/mate/3rdparty/mutlass/experimental/fmha -I/usr/local/musa/include -I/usr/local/lib/python3.10/dist-packages/torch_musa/share/generated_cuda_compatible/aten/src -I/usr/local/lib/python3.10/dist-packages/torch_musa/share/generated_cuda_compatible/include -I/usr/local/lib/python3.10/dist-packages/torch_musa/share/generated_cuda_compatible/include/torch/csrc/api/include -I/usr/local/lib/python3.10/dist-packages/torch_musa/share/torch_musa_codegen -I/usr/local/lib/python3.10/dist-packages -I/usr/local/musa/include -I/usr/include/python3.10 -c -c /home/dist/liang.li/mate/csrc/mla_pybind.mu -S --cuda-device-only -o temp.s -fPIC -Od3 -O2 -DNDEBUG -std=c++17 -fno-strict-aliasing --offload-arch=mp_31 -fmusa-flush-denormals-to-zero -mllvm -mtgpu-combine-instr-with-burst=0 -mllvm -mtgpu-enchanced-minreg-schedule=1 -mllvm -mtgpu-enable-preisel-sinking=0 -mllvm -mtgpu-attr-alloc-first=1 --offload-arch=mp_31 -march=native -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1016"' -DTORCH_EXTENSION_NAME=_C -D_GLIBCXX_USE_CXX11_ABI=1