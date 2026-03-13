import pathlib
import torch
from typing import Optional, Dict, Any
import math

try:
    import tvm_ffi.cpp
    from tvm_ffi.module import Module
except ImportError:
    pass

import hashlib
import json

from ... import env as jit_env
from .fmha_utils import fmha_template_env, _get_fwd_kernel_config, ceil_div
from .fmha_combine import _fmha_fwd_combine
from ...utils import (
    dtype_torch2mutlass_map,
    maybe_contiguous,
    TVM_HEADER,
    EXPORT_FUNC,
)
from ...configs import KernelConfigGraph, ParamSpec, domain_by_case


kern_fwd = fmha_template_env.get_template("fwd_kern.j2")


def config_selector(cfg):
    return cfg["config_level"]


CONFIG_TABLE: Dict[int, Dict[str, Any]] = {
    1: {
        "element": [dtype_torch2mutlass_map[dtype] for dtype in [torch.bfloat16]],
        "headdim": [(128, 128), (256, 256)],
        "head_ratio": [1, 4, 5, 8, 12, 16],
        "mode_q": ["ragged"],
        "mode_k": ["ragged", "padded"],
        "mode_mask": ["none", "causal"],
        "is_packgqa": [False, True],
        "has_metadata": [False, True],
        "has_cu_seqlens_k_new": [False],
        "has_leftpad_k": [False],
        "has_softcap": [False],
    },
    2: {
        "element": [dtype_torch2mutlass_map[dtype] for dtype in [torch.bfloat16]],
        "headdim": [(128, 128), (192, 128), (256, 256)],
        "head_ratio": [1, 4, 5, 8, 12, 16],
        "mode_q": ["ragged"],
        "mode_k": ["ragged", "padded"],
        "mode_mask": ["none", "causal", "local"],
        "is_packgqa": [False, True],
        "has_metadata": [False, True],
        "has_cu_seqlens_k_new": [False],
        "has_leftpad_k": [False],
        "has_softcap": [False],
    },
}

# AOT configs
FMHA_FWD_AOT_SET = set()

base_specs = []
mode_q = [
    ParamSpec(
        name="mode_q",
        domain=domain_by_case(config_selector, CONFIG_TABLE, "mode_q"),
        default="normal",
        depends_on=("config_level",),
        export=False,
    ),
    ParamSpec(
        name="has_cu_seqlens_q",
        default=False,
        compute=lambda cfg: cfg["mode_q"] == "ragged",
        depends_on=("mode_q",),
        sweep=False,
    ),
    ParamSpec(
        name="has_seqused_q",
        default=False,
        compute=lambda cfg: cfg["mode_q"] == "padded",
        depends_on=("mode_q",),
        sweep=False,
    ),
]
mode_k = [
    ParamSpec(
        name="mode_k",
        domain=domain_by_case(config_selector, CONFIG_TABLE, "mode_k"),
        default="normal",
        depends_on=("config_level",),
        export=False,
    ),
    ParamSpec(
        name="has_cu_seqlens_k",
        default=False,
        compute=lambda cfg: cfg["mode_k"] == "ragged",
        depends_on=("mode_k",),
        sweep=False,
    ),
    ParamSpec(
        name="has_seqused_k",
        default=False,
        compute=lambda cfg: cfg["mode_k"] == "padded",
        depends_on=("mode_k",),
        sweep=False,
    ),
    ParamSpec(
        name="paged_kv",
        domain=[True, False],
        default=False,
        meaningful_if=lambda cfg: bool(cfg["has_seqused_k"]),
        depends_on=("has_seqused_k",),
    ),
    ParamSpec(
        name="force_lsu_kv",
        domain=[False, True],
        default=False,
        meaningful_if=lambda cfg: bool(cfg["paged_kv"]),
        depends_on=("paged_kv",),
    ),
    ParamSpec(  # NOTE:  Change me when supported.
        name="has_cu_seqlens_k_new",
        domain=[False],
        default=False,
    ),
    ParamSpec(  # NOTE:  Change me when supported.
        name="has_leftpad_k",
        domain=[False],
        default=False,
    ),
]
mode_mask = [
    ParamSpec(
        name="mode_mask",
        domain=domain_by_case(config_selector, CONFIG_TABLE, "mode_mask"),
        default="none",
        depends_on=("config_level",),
        export=False,
    ),
    ParamSpec(
        name="is_causal",
        default=False,
        compute=lambda cfg: cfg["mode_mask"] == "causal",
        depends_on=("mode_mask",),
        sweep=False,
    ),
    ParamSpec(
        name="is_local",
        default=False,
        compute=lambda cfg: cfg["mode_mask"] == "local",
        depends_on=("mode_mask",),
        sweep=False,
    ),
    ParamSpec(
        name="has_learnable_sink",
        domain=[False, True],
        default=False,
        meaningful_if=lambda cfg: bool(cfg["is_local"]),
        depends_on=("is_local",),
    ),
]
score_mode = [
    ParamSpec(  # NOTE:  Change me when supported.
        name="has_softcap",
        domain=domain_by_case(config_selector, CONFIG_TABLE, "has_softcap"),
        depends_on=("config_level",),
    ),
]
specs_attn = [
    ParamSpec(
        name="is_packgqa",
        domain=domain_by_case(config_selector, CONFIG_TABLE, "is_packgqa"),
        depends_on=("config_level",),
    ),
    ParamSpec(
        name="element",
        domain=domain_by_case(config_selector, CONFIG_TABLE, "element"),
        depends_on=("config_level",),
    ),
    ParamSpec(
        name="head_ratio",
        domain=domain_by_case(config_selector, CONFIG_TABLE, "head_ratio"),
        depends_on=("config_level",),
    ),
    ParamSpec(
        name="has_metadata",
        domain=domain_by_case(config_selector, CONFIG_TABLE, "has_metadata"),
        depends_on=("config_level",),
    ),
]


def headdim_selector(cfg):
    hd = cfg["headdim"]
    if hd == (128, 128):
        return "128_128"
    elif hd == (192, 128):
        return "192_128"
    elif hd == (256, 256):
        return "256_256"
    # elif hd == (384, 384):
    #     return "384_384"
    else:
        raise ValueError(f"Unsupported headdim {hd}")


HEADDIM_TABLE: Dict[str, Dict[str, Any]] = {
    "128_128": {
        "tile_mn": [(32, 64), (64, 64), (128, 64), (192, 64), (256, 64)],
        "stages_kv": [(2, 2)],
    },
    "192_128": {
        "tile_mn": [(32, 64), (64, 64), (128, 64), (192, 64), (256, 64)],
        "stages_kv": [(1, 1)],
    },
    "256_256": {
        "tile_mn": [(32, 64), (192, 64)],
        "stages_kv": [(1, 1), (2, 2)],
    },
    "384_384": {
        "tile_mn": [(64, 64)],
        "stages_kv": [(1, 1)],
    },
}
specs_sel = [
    ParamSpec(
        name="headdim",
        domain=domain_by_case(config_selector, CONFIG_TABLE, "headdim"),
        default=(128, 128),
        depends_on=("config_level",),
        export=False,
    ),
    ParamSpec(
        name="head_dim_qk",
        compute=lambda cfg: cfg["headdim"][0],
        depends_on=("headdim",),
        sweep=False,
    ),
    ParamSpec(
        name="head_dim_vo",
        compute=lambda cfg: cfg["headdim"][1],
        depends_on=("headdim",),
        sweep=False,
    ),
    ParamSpec(
        name="is_even_headdim",
        compute=lambda cfg: cfg["headdim"][0] == cfg["headdim"][1],
        depends_on=("headdim",),
        sweep=False,
    ),
    ParamSpec(
        name="tile_mn",
        domain=domain_by_case(headdim_selector, HEADDIM_TABLE, "tile_mn"),
        default=(0, 0),
        depends_on=("headdim",),
        export=False,
    ),
    ParamSpec(
        name="tile_m",
        compute=lambda cfg: cfg["tile_mn"][0],
        depends_on=("tile_mn",),
        sweep=False,
    ),
    ParamSpec(
        name="tile_n",
        compute=lambda cfg: cfg["tile_mn"][1],
        depends_on=("tile_mn",),
        sweep=False,
    ),
    ParamSpec(
        name="stages_kv",
        domain=domain_by_case(headdim_selector, HEADDIM_TABLE, "stages_kv"),
        default=(0, 0),
        depends_on=("headdim",),
        export=False,
    ),
    ParamSpec(
        name="stages_k",
        compute=lambda cfg: cfg["stages_kv"][0],
        depends_on=("stages_kv",),
        sweep=False,
    ),
    ParamSpec(
        name="stages_v",
        compute=lambda cfg: cfg["stages_kv"][1],
        depends_on=("stages_kv",),
        sweep=False,
    ),
    ParamSpec(
        name="consumers_qk",
        compute=lambda cfg: ceil_div(cfg["tile_m"], 64),
        depends_on=("tile_m",),
        sweep=False,
    ),
    ParamSpec(
        name="consumers_pv",
        compute=lambda cfg: cfg["consumers_qk"],
        depends_on=("consumers_qk",),
        sweep=False,
    ),
]


base_specs.extend(mode_q)
base_specs.extend(mode_k)
base_specs.extend(mode_mask)
base_specs.extend(score_mode)
base_specs.extend(specs_attn)
base_specs.extend(specs_sel)


def _gen_specs_from_config(cfg_level: int):
    config = [
        ParamSpec(
            name="config_level",
            domain=[cfg_level],
            default=1,
            export=False,
        ),
    ]

    specs = []
    specs.extend(base_specs)
    specs.extend(config)

    config_graph = KernelConfigGraph(specs)
    aot_fwd_configs = config_graph.resolve_and_expand()

    return aot_fwd_configs


def _get_aot_configs():
    cfg_level_key = "attention.fmha.fwd".split(".")
    try:
        aot_level_file = pathlib.Path(__file__).parents[2] / "aot-levels.json"
        with open(aot_level_file.resolve(), "r") as f:
            config_level = json.load(f)
        for key in cfg_level_key:
            config_level = config_level[key]
    except FileNotFoundError:
        # Default to 0 if file doesn't exist
        config_level = 0

    if config_level == 0:
        return []

    configs = _gen_specs_from_config(config_level)

    return configs


@jit_env.check_force_jit()
def _create_aot_fwd_set():
    configs = _get_aot_configs()

    for config in configs:
        uri = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

        dispatch_name = f"fmha_fwd_{uri}"

        FMHA_FWD_AOT_SET.add(dispatch_name)


_create_aot_fwd_set()


def _fmha_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_kv: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    softcap: Optional[float] = None,
    window_size_left: Optional[int] = None,
    window_size_right: Optional[int] = None,
    learnable_sink: Optional[torch.Tensor] = None,
    packgqa: Optional[bool] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    mp_margin: int = 0,
    num_split: int = 0,
    metadata: Optional[torch.Tensor] = None,
):
    q, k, v = [maybe_contiguous(t) for t in (q, k, v)]
    num_head, head_dim = q.shape[-2:]

    if cu_seqlens_q is None:
        batch_size, seqlen_q = q.shape[:2]
        total_q = batch_size * seqlen_q
        max_seqlen_q = q.shape[1]
    else:
        assert max_seqlen_q is not None
        batch_size = cu_seqlens_q.shape[0] - 1
        seqlen_q = max_seqlen_q
        total_q = q.shape[0]

    if page_table is not None:
        assert cu_seqlens_k is None, "page_table is not supported with cu_seqlens_k"
        assert page_table.dtype == torch.int32, "page_table must be int32"
        assert page_table.stride(-1) == 1, "page_table must be contiguous"
        max_num_pages_per_seq = page_table.shape[1]
        assert page_table.shape == (batch_size, max_num_pages_per_seq)
        num_pages, page_size = k.shape[:2]
        assert page_size <= 64, "page size must be <= 64 now"
        seqlen_k = num_pages * page_size
    else:
        seqlen_k = k.shape[-3]
        num_pages, page_size = 0, 1

    num_head_kv = k.shape[-2]
    head_dim_v = v.shape[-1]

    if cu_seqlens_k is None:
        if page_table is None:
            assert k.shape == (batch_size, seqlen_k, num_head_kv, head_dim)
            assert v.shape == (batch_size, seqlen_k, num_head_kv, head_dim_v)
        else:
            assert k.shape == (num_pages, page_size, num_head_kv, head_dim)
            assert v.shape == (num_pages, page_size, num_head_kv, head_dim_v)
    else:
        assert k.shape == (seqlen_k, num_head_kv, head_dim)
        assert v.shape == (seqlen_k, num_head_kv, head_dim_v)
        assert cu_seqlens_k.shape == (batch_size + 1,), (
            "cu_seqlens_k must have shape (batch_size + 1,)"
        )

    if cu_seqlens_q is not None:
        assert cu_seqlens_q.shape == (batch_size + 1,), (
            "cu_seqlens_q must have shape (batch_size + 1,)"
        )

    assert seqused_q is None or seqused_q.shape == (batch_size,), (
        "seqused_q must have shape (batch_size,)"
    )
    assert seqused_k is None or seqused_k.shape == (batch_size,), (
        "seqused_k must have shape (batch_size,)"
    )

    assert q.dtype in [torch.float16, torch.bfloat16], (
        "inputs must be float16 or bfloat16"
    )
    assert q.dtype == k.dtype == v.dtype, "inputs must have the same dtype"
    for t in [cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k]:
        if t is not None:
            assert t.dtype == torch.int32, (
                "cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k must be int32"
            )
            assert t.stride(0) == 1, (
                "cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k must be contiguous"
            )

    if learnable_sink is not None:
        assert learnable_sink.shape == (num_head,)
        assert learnable_sink.dtype == torch.bfloat16, "learnable_sink must be bfloat16"

        # FIXME: bug learnable_sink + split
        num_split = -1
        metadata = None

    assert all(
        t is None or t.is_musa
        for t in (
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            page_table,
            learnable_sink,
        )
    ), "inputs must be on MUSA device"

    assert num_head % num_head_kv == 0, "num_head must be divisible by num_head_kv"

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)

    if softcap == 0.0:
        softcap = None

    qhead_per_kvhead = num_head // num_head_kv

    local = False
    if window_size_left is not None and window_size_right is not None:
        if window_size_left >= 0 and window_size_right >= 0:
            local = True
    if causal:
        local = False
    if not local:
        window_size_left, window_size_right = -1, -1

    out_torch_dtype = q.dtype
    q_batch_seqlen_shape = (
        (batch_size, seqlen_q) if cu_seqlens_q is None else (total_q,)
    )
    lse_shape = (
        (batch_size, num_head, seqlen_q)
        if cu_seqlens_q is None
        else (num_head, total_q)
    )

    if out is None:
        out = torch.empty(
            *q_batch_seqlen_shape,
            num_head,
            head_dim_v,
            dtype=out_torch_dtype,
            device=q.device,
        )
    else:
        assert out.shape == (*q_batch_seqlen_shape, num_head, head_dim_v)
        assert out.dtype == out_torch_dtype
        assert out.device == q.device

    if lse is None:
        lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
    else:
        assert lse.shape == lse_shape
        assert lse.dtype == torch.float32
        assert lse.device == q.device

    # Metadata
    # If not provided, fallback to SingleTileScheduler.
    if metadata is not None:
        assert metadata.shape[0] >= batch_size * 4, "metadata buffer is too small"
        (
            num_splits_dynamic,
            batch_table,
            num_m_blocks,
            num_nheads_in_l2,
        ) = (metadata[batch_size * i : batch_size * (i + 1)] for i in range(4))
    else:
        num_splits_dynamic, batch_table, num_m_blocks, num_nheads_in_l2 = (
            None for _ in range(4)
        )

    (
        tile_m,
        tile_n,
        stages_k,
        stages_v,
        headdim_rounded,
        headdim_v_rounded,
        consumers_qk,
        consumers_pv,
        enable_packgqa,
    ) = _get_fwd_kernel_config(
        max_seqlen_q,
        qhead_per_kvhead,
        head_dim,
        head_dim_v,
        packgqa,
    )

    constexpr_dict = {
        "has_cu_seqlens_q": cu_seqlens_q is not None,
        "has_cu_seqlens_k": cu_seqlens_k is not None,
        "has_seqused_q": seqused_q is not None,
        "has_seqused_k": seqused_k is not None,
        "has_cu_seqlens_k_new": False,
        "has_leftpad_k": False,
        "paged_kv": page_table is not None,
        "has_softcap": softcap is not None,
        "has_learnable_sink": learnable_sink is not None,
        "is_local": local,
        "is_causal": causal,
        "is_packgqa": enable_packgqa,
        "head_ratio": qhead_per_kvhead,
        "element": dtype_torch2mutlass_map[q.dtype],
        "force_lsu_kv": page_table is not None and page_size < 64,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "stages_k": stages_k,
        "stages_v": stages_v,
        "head_dim_qk": headdim_rounded,
        "head_dim_vo": headdim_v_rounded,
        "consumers_qk": consumers_qk,
        "consumers_pv": consumers_pv,
        "is_even_headdim": headdim_v_rounded == head_dim_v,
        "has_metadata": metadata is not None,
    }
    # print(f"tile_m: {tile_m}, tile_n: {tile_n}")

    uri = hashlib.sha256(
        json.dumps(constexpr_dict, sort_keys=True).encode()
    ).hexdigest()

    dispatch_name = f"fmha_fwd_{uri}"

    if dispatch_name in FMHA_FWD_AOT_SET:
        mod: Module = tvm_ffi.load_module(jit_env.MATE_AOT_DIR / "fmha_fwd_aot.so")  # type: ignore[no-redef]
        # print("Got forward kernel in AOT set.")
    else:
        constexpr_dict["func_name"] = dispatch_name
        # print("Compiling forward kernel JIT...", end="", flush=True)
        mod = tvm_ffi.cpp.load_inline(
            name="fmha_fwd",
            cuda_sources=kern_fwd.render(constexpr_dict),
            functions=[dispatch_name],
            extra_include_paths=[
                jit_env.MATE_INCLUDE_DIR.as_posix(),
                jit_env.MATE_CSRC_DIR.as_posix(),
                jit_env.MUTLASS_INCLUDE_DIR.as_posix(),
            ],
            extra_ldflags=["-lmusa"],
            extra_cuda_cflags=[
                "-Od3",
                "-DNDEBUG",
                "-fno-strict-aliasing",
                "-fno-signed-zeros",
                "-mllvm",
                "-mtgpu-load-cluster-mutation=1",
                "-mllvm",
                "--num-dwords-of-load-in-mutation=64",
                # "-mllvm",
                # "--mtgpu-enable-extend-live-range=1",
                # "-mllvm",
                # "--mtgpu-extend-liverange-sl=1",
            ],
        )
        # print("Done.")

    fmha_fwd_impl = mod.get_function(dispatch_name)

    # print(f"{tile_m=}, {tile_n=}, {consumers_qk=}, {consumers_pv=}, {enable_packgqa=}, HeadRatio={qhead_per_kvhead}")
    accums, num_splits = fmha_fwd_impl(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        page_table,
        max_seqlen_q,
        max_seqlen_kv,
        softmax_scale,
        window_size_left,
        window_size_right,
        learnable_sink,
        out,
        lse,
        mp_margin,
        num_splits_dynamic,
        batch_table,
        num_m_blocks,
        num_split,
    )
    o_accum, lse_accum = accums

    _fmha_fwd_combine(
        out,
        lse,
        o_accum,
        lse_accum,
        tile_n,
        cu_seqlens_q,
        seqused_q,
        max_seqlen_q,
        num_split=num_splits,
        metadata=metadata,
    )

    return (out, lse, o_accum, lse_accum) if return_lse else (out, o_accum)


def gen_fmha_fwd_aot():
    configs = _get_aot_configs()

    musa_instances = []

    for config in configs:
        uri = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

        dispatch_name = f"fmha_fwd_{uri}"
        config["func_name"] = dispatch_name

        with open(jit_env.MATE_GEN_SRC_DIR / f"{dispatch_name}.mu", "w") as f:
            f.write(TVM_HEADER + kern_fwd.render(config) + EXPORT_FUNC.render(config))

        musa_instances.append(jit_env.MATE_GEN_SRC_DIR / f"{dispatch_name}.mu")

    print(f"MATE AOT Building {len(musa_instances)} fmha_fwd...", end="", flush=True)
    tvm_ffi.cpp.build(
        name="fmha_fwd_aot",
        cuda_files=musa_instances,
        extra_include_paths=[
            jit_env.MATE_INCLUDE_DIR.as_posix(),
            jit_env.MATE_CSRC_DIR.as_posix(),
            jit_env.MUTLASS_INCLUDE_DIR.as_posix(),
        ],
        extra_ldflags=["-lmusa"],
        extra_cuda_cflags=[
            "-Od3",
            "-DNDEBUG",
            "-fno-strict-aliasing",
            "-fno-signed-zeros",
            "-mllvm",
            "-mtgpu-load-cluster-mutation=1",
            "-mllvm",
            "--num-dwords-of-load-in-mutation=64",
            # "-mllvm",
            # "--mtgpu-enable-extend-live-range=1",
            # "-mllvm",
            # "--mtgpu-extend-liverange-sl=1",
        ],
        build_directory=jit_env.MATE_AOT_DIR.as_posix(),
    )
    print("Done.")
