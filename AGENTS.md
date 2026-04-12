# Agent Instructions for MATE

This file provides guidance to AI-assisted contributions to MATE.


## Quick Reference

| Task | Command |
|------|---------|
| Install for development | `pip install --no-build-isolation -e . -v` |
| Initialize submodules | `git submodule update --init --recursive` |
| Run all tests | `pytest tests/` |
| Run specific test | `pytest tests/path/test_file.py::test_function` |
| Run multi-GPU test | `mpirun -np 4 pytest tests/comm/test_allreduce_unified_api.py` |
| Run linting | `pre-commit run -a` |
| Install pre-commit hooks | `pre-commit install` |
| Clear JIT cache | `rm -rf ~/.cache/mate/` |
| Enable API logging (basic) | `export MATE_LOGLEVEL=1` |
| Enable API logging (detailed) | `export MATE_LOGLEVEL=3` |
| Enable API logging (with stats) | `export MATE_LOGLEVEL=5` |
| Set API log destination | `export MATE_LOGDEST=mylog.txt` |
| Enable verbose JIT logging | `export MATE_JIT_VERBOSE=1` |
| Set target architectures | `export TVM_FFI_MUSA_ARCH_LIST="3.1"` |


## Quick Start for Development

### Installation

```bash
git clone https://github.com/MooreThreads/mate.git --recursive
cd mate
pip install --no-build-isolation -e . -v
```

**Important**: The `--recursive` flag is required to initialize submodules in `3rdparty/` (mutlass...).

If you forgot `--recursive` when cloning:
```bash
git submodule update --init --recursive
```

The `--no-build-isolation` flag prevents pip from pulling incompatible PyTorch versions from PyPI.


## External Integrations

### TVM-FFI: Cross-Language Unified ABI

MATE uses **TVM-FFI** (Apache TVM's Foreign Function Interface) for bindings, which provides a **cross-language unified ABI**. This means:

- **Not limited to PyTorch**: The same compiled kernels can be used from multiple frameworks
- **Language agnostic**: Bindings can be created for Python, C++, Rust, etc.
- **Type-safe marshaling**: Automatic tensor/array conversion between languages
- **Export syntax**: Use `TVM_FFI_DLL_EXPORT_TYPED_FUNC(name, func)` to expose C++ functions


## External Documentation Resources

When working with MATE's dependencies and tools, refer to these official documentation sources:

### Core Dependencies

- **TVM-FFI**: Apache TVM's Foreign Function Interface
  - Documentation: <https://tvm.apache.org/ffi/>
  - Package: `apache-tvm-ffi` (<https://pypi.org/project/apache-tvm-ffi/>)
  - Use for: Understanding FFI export syntax, cross-language bindings
  - MUSA Fork: https://github.com/MooreThreads/tvm-ffi/
    - When working on MUSA-related features, always refer to the musa-specific fork and its tags (e.g., v0.1.9.post2+musa.1) instead of upstream TVM-FFI.


### When to Consult These Docs

- **Working on FFI bindings** → Check TVM-FFI docs for export patterns and type marshaling


## Behavior Rules

- Always read relevant files before modifying code
- For non-trivial tasks, create a plan first
- Validate changes by running tests
- Prefer minimal, localized changes
