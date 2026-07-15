from __future__ import annotations

import functools
import hashlib
import inspect
import importlib.util
import sys
import types
from pathlib import Path

from mate.artifacts import (
    ensure_mubin_kernel_artifact,
    resolve_mubin_artifact_root_from_module_dir,
    resolve_mubin_module_runtime_package_dir,
    resolve_mubin_runtime_package_dir,
)


def _ensure_namespace_package(name: str) -> types.ModuleType:
    module = sys.modules.get(name)
    if module is not None:
        return module

    module = types.ModuleType(name)
    module.__package__ = name
    module.__path__ = []
    sys.modules[name] = module
    return module


def _load_module(
    name: str, path: Path, *, is_package: bool = False
) -> types.ModuleType:
    module = sys.modules.get(name)
    if module is not None:
        return module
    if not path.is_file():
        raise FileNotFoundError(f"Missing MATE MUBIN runtime source: {path}")

    spec = importlib.util.spec_from_file_location(
        name,
        path,
        submodule_search_locations=[str(path.parent)] if is_package else None,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load MATE MUBIN runtime source: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _patch_dispatchers_for_lazy_kernel_download(
    module: str,
    module_dir: Path,
    dispatch_module: types.ModuleType,
) -> None:
    for value in dispatch_module.__dict__.values():
        if not isinstance(value, type):
            continue
        if getattr(value, "_mate_lazy_kernel_download_patched", False):
            continue
        if not hasattr(value, "resolve_kernel_name") or not hasattr(
            value, "resolve_kernel_path"
        ):
            continue

        original_resolve_kernel_path = getattr(value, "resolve_kernel_path")
        signature = inspect.signature(original_resolve_kernel_path)
        kernel_name_parameters = [
            parameter.name
            for parameter in signature.parameters.values()
            if parameter.name not in ("self", "mubin_dir")
        ]

        def resolve_kernel_path(
            self,
            *args,
            _original_resolve_kernel_path=original_resolve_kernel_path,
            _signature=signature,
            _kernel_name_parameters=tuple(kernel_name_parameters),
            **kwargs,
        ):
            bound = _signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            kernel_name_args = [
                bound.arguments[name] for name in _kernel_name_parameters
            ]
            kernel_name = self.resolve_kernel_name(*kernel_name_args)
            ensure_mubin_kernel_artifact(module, module_dir, f"{kernel_name}.mu")
            return _original_resolve_kernel_path(self, *args, **kwargs)

        setattr(value, "resolve_kernel_path", resolve_kernel_path)
        setattr(value, "_mate_lazy_kernel_download_patched", True)


@functools.cache
def _load_mubin_runtime_api(module: str, api_module: str, module_dir_text: str):
    module_dir = Path(module_dir_text)
    mubin_root = resolve_mubin_artifact_root_from_module_dir(module, module_dir)
    common_dir = resolve_mubin_runtime_package_dir(mubin_root)
    module_runtime_dir = resolve_mubin_module_runtime_package_dir(mubin_root, module)

    digest = hashlib.sha256(
        f"{module}:{common_dir}:{module_runtime_dir}".encode("utf-8")
    ).hexdigest()[:16]
    package_name = f"_mate_mubin_runtime_{module}_{digest}"
    module_package_name = f"{package_name}.{module}"

    _ensure_namespace_package(package_name)
    _load_module(f"{package_name}.common", common_dir / "common.py")
    _load_module(
        module_package_name,
        module_runtime_dir / "__init__.py",
        is_package=True,
    )
    dispatch_module = _load_module(
        f"{module_package_name}.dispatch",
        module_runtime_dir / "dispatch.py",
    )
    _patch_dispatchers_for_lazy_kernel_download(module, module_dir, dispatch_module)
    return _load_module(
        f"{module_package_name}.{api_module}",
        module_runtime_dir / f"{api_module}.py",
    )


def load_mubin_runtime_api(module: str, api_module: str, module_dir: Path | str):
    return _load_mubin_runtime_api(module, api_module, str(Path(module_dir)))


__all__ = ["load_mubin_runtime_api"]
