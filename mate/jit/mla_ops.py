from __future__ import annotations

import functools
from collections.abc import Mapping

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from . import env as jit_env
from .core import JitSpec, gen_jit_spec


CXX_FLAGS = [
    "-O3",
    "-Wno-switch-bool",
]

CUDA_FLAGS = [
    "-Od3",
    "-O2",
    "-DNDEBUG",
    "-fno-strict-aliasing",
    "-fno-signed-zeros",
    "-mllvm",
    "-mtgpu-load-cluster-mutation=1",
    "-mllvm",
    "--num-dwords-of-load-in-mutation=64",
]

INCLUDE_PATHS = [
    jit_env.MATE_INCLUDE_DIR,
    jit_env.MATE_CSRC_DIR,
    jit_env.MUTLASS_INCLUDE_DIR,
    jit_env.MUTLASS_INCLUDE_DIR.parent / "tools" / "util" / "include",
    jit_env.MUTLASS_INCLUDE_DIR.parent / "experimental" / "fmha",
]


@functools.cache
def _get_mla_template_env(template_dir: str) -> Environment:
    return Environment(
        loader=FileSystemLoader(template_dir),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def _render_mla_ops_source(config: Mapping[str, object]) -> str:
    template_dir = (jit_env.MATE_TEMPLATE_DIR / "attention" / "flash_mla").as_posix()
    template = _get_mla_template_env(template_dir).get_template("mla_ops.j2")
    return template.render(dict(config))


def gen_mla_ops_spec(config: Mapping[str, object]) -> JitSpec:
    head_ratio = config["head_ratio"]
    sources = [
        jit_env.MATE_CSRC_DIR / "attention_combine.mu",
    ]
    dispatch_name = f"mla_ops_hr{head_ratio}"
    source_file = jit_env.MATE_GEN_SRC_DIR / f"{dispatch_name}.mu"
    return gen_jit_spec(
        dispatch_name,
        sources,
        extra_cflags=list(CXX_FLAGS),
        extra_cuda_cflags=list(CUDA_FLAGS),
        extra_include_paths=list(INCLUDE_PATHS),
        generated_sources={source_file: _render_mla_ops_source(config)},
    )


def gen_mla_metadata_spec() -> JitSpec:
    return gen_jit_spec(
        "mla_metadata",
        [
            jit_env.MATE_CSRC_DIR / "attention_scheduler.mu",
            jit_env.MATE_CSRC_DIR / "mla_metadata_pybind.mu",
        ],
        extra_cflags=list(CXX_FLAGS),
        extra_cuda_cflags=list(CUDA_FLAGS),
        extra_include_paths=list(INCLUDE_PATHS),
    )


def gen_mla_ops_aot() -> list[JitSpec]:
    return [gen_mla_metadata_spec(), gen_mla_ops_spec({"head_ratio": 1})]


@functools.cache
def _load_mla_ops_module(frozen_config: tuple[tuple[str, object], ...]):
    return gen_mla_ops_spec(dict(frozen_config)).build_and_load()


def _mla_ops_module(config: Mapping[str, object]):
    return _load_mla_ops_module(tuple(sorted(config.items())))


def get_mla_ops_module(num_heads_q: int, num_heads_k: int):
    constexpr_dict = {"head_ratio": num_heads_q // num_heads_k}
    return _mla_ops_module(constexpr_dict)


@functools.cache
def get_mla_metadata_module():
    return gen_mla_metadata_spec().build_and_load()
