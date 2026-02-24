set -xe
rm -rf aot-lib mate/data/aot
TVM_FFI_MUSA_ARCH_LIST=3.1 python mate/aot.py --out-dir aot-lib --build-dir ./build/aot
TVM_FFI_MUSA_ARCH_LIST=3.1 python -m build --wheel --no-isolation
