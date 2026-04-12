# tvm-ffi Migration Rule

MATE now treats `tvm-ffi` as the only public runtime boundary for JIT-loaded operators.
The reference implementation style is [moe_fused_gate](/home/devuser/workspace/mate/csrc/moe_fused_gate.mu): Python passes `torch.Tensor`, tvm-ffi converts it at the boundary, and the C++/MUSA implementation only uses `ffi::TensorView` / `ffi::Tensor`.

## What This Means

- Public Python APIs under `mate/` only call functions exported through `tvm-ffi`.
- Compatibility wrappers under `wrappers/` only route into `mate.*` Python APIs.
- New operator implementations should follow the `moe_fused_gate` pattern directly in `.mu/.cpp`: accept `ffi::TensorView`, validate shape/dtype/device with tvm-ffi utilities, allocate outputs with `ffi::Tensor::FromEnvAlloc(...)`, and launch kernels from raw pointers and strides.
- Existing `csrc/*_tvm_ffi.cpp` files that still adapt to legacy `at::Tensor` implementations are temporary debt, not the target architecture.
- JIT backend defaults stay in `mate/jit/cpp_ext.py`; per-operator compiler flags, include paths, and backend-specific compatibility logic stay next to each JIT spec or under `csrc/`.

## Migration Requirements For New Operators

- Add one `tvm-ffi` entry per operator family instead of exposing `torch.ops.*`, `mate._C`, or pybind entry points to upper layers.
- Do not introduce new Torch C++ bridge layers. Once tensors cross the tvm-ffi boundary, the implementation should stay on `ffi::TensorView` / `ffi::Tensor`.
- Keep `backend="auto"` as a strategy selector. Do not treat it as an alias of any concrete backend.
- Do not reintroduce `setup.py`. Packaging and build entry points must stay on the current `pyproject` and JIT/AOT flow.
- Keep cache ownership lightweight and local to the existing JIT core. Do not add a second shared module/function cache unless there is a demonstrated miss that the current cache cannot cover.
- If a legacy kernel still expects mutable `at::Tensor&` or version-specific TorchMUSA APIs, treat it as migration debt to be removed, not as the steady-state boundary.

## Review Checklist

- No public import path depends on `mate._C` or `torch.ops.mate`.
- No wrapper bypasses `mate.*` to call legacy bindings directly.
- New operator C++ paths do not depend on Torch C++ types after the tvm-ffi boundary.
- ABI-sensitive runtime concerns stay behind tvm-ffi; JIT backend defaults live in `mate/jit/`, while operator-specific compile options stay with each JIT spec.
- The migrated operator can be built and loaded through the JIT spec, and its exported `tvm-ffi` functions resolve successfully at runtime.
