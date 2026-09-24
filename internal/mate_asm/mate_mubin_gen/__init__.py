from importlib import import_module


_EXPORT_MODULES = {
    "gen_asm": "gen_asm",
    "get_gemm_8bit_asm_specs": "gemm",
    "get_gemm_16bit_asm_specs": "gemm",
    "get_gemm_asm_kernel_config": "gemm",
    "get_gemm_asm_specs": "gemm",
    "get_sage_attention_asm_specs": "sage_attention",
    "get_sage_attention_asm_kernel_config": "sage_attention",
    "get_mubin_sage_attention_kernel_map": "sage_attention",
    "init_directory": "utils",
    "get_base_dir": "utils",
}


def __getattr__(name):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f"{__name__}.{module_name}")
    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = sorted(_EXPORT_MODULES)
