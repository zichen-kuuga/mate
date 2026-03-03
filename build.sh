
CONFIG_NAME=Basis # Basis, Advance, Full

set -xe
rm -rf aot-lib mate/data/aot
TVM_FFI_MUSA_ARCH_LIST=3.1 MATE_AOT_BUILD=1 MATE_AOT_CONFIG=${CONFIG_NAME} python mate/aot.py --out-dir aot-lib --build-dir ./build/aot
TVM_FFI_MUSA_ARCH_LIST=3.1 MATE_AOT_BUILD=1 MATE_AOT_CONFIG=${CONFIG_NAME} python -m build --wheel --no-isolation
