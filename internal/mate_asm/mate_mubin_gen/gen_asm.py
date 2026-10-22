import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
from pathlib import Path

from .gemm import (
    get_gemm_asm_kernel_config,
    get_gemm_asm_specs,
    get_mubin_gemm_kernel_map,
)
from .flash_attention import (
    get_flash_attention_asm_specs,
    get_flash_attention_asm_kernel_config,
    get_mubin_flash_attention_kernel_map,
)
from .flash_mla import (
    get_flash_mla_asm_specs,
    get_flash_mla_asm_kernel_config,
    get_mubin_flash_mla_kernel_map,
)
from .flash_attention_bwd import (
    get_flash_attention_bwd_asm_specs,
    get_flash_attention_bwd_asm_kernel_config,
    get_mubin_flash_attention_bwd_kernel_map,
)
from .sage_attention import (
    get_sage_attention_asm_specs,
    get_sage_attention_asm_kernel_config,
    get_mubin_sage_attention_kernel_map,
)
from .utils import (
    MP31_ARCH,
    get_asm_render_dir,
    get_base_dir,
    get_artifact_root,
    init_family_dirs,
    parse_actual_kernel_symbol,
    stable_provisional_name,
    validate_unique_actual_names,
)

MODULE_BUILDERS = {
    "flash_attention_bwd": (
        get_flash_attention_bwd_asm_specs,
        get_flash_attention_bwd_asm_kernel_config,
    ),
    "gemm": (
        get_gemm_asm_specs,
        get_gemm_asm_kernel_config,
    ),
    "flash_attention": (
        get_flash_attention_asm_specs,
        get_flash_attention_asm_kernel_config,
    ),
    "flash_mla": (
        get_flash_mla_asm_specs,
        get_flash_mla_asm_kernel_config,
    ),
    "sage_attention": (
        get_sage_attention_asm_specs,
        get_sage_attention_asm_kernel_config,
    ),
}

ARCH_CONFIGS = {
    "mp31": (MP31_ARCH, "PH1", "mp_31"),
}


def resolve_arch_config(arch_name):
    arch_key = "mp31" if arch_name is None else arch_name
    try:
        return ARCH_CONFIGS[arch_key]
    except KeyError as exc:
        supported = ", ".join(sorted(ARCH_CONFIGS))
        raise ValueError(
            f"Unsupported arch '{arch_key}'. Supported values: {supported}"
        ) from exc


def _print_progress(done, total, width=40):
    if total <= 0:
        return
    filled = int(width * done / total)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r[{bar}] {done}/{total}", end="", flush=True)
    if done >= total:
        print()


def run_cmd(cmds):
    results = []
    for cmd in cmds:
        ret = subprocess.run(cmd, capture_output=True, text=True)
        if ret.returncode != 0:
            print()
            print("run cmd", cmds)
            if ret.stdout:
                print(ret.stdout, end="" if ret.stdout.endswith("\n") else "\n")
            if ret.stderr:
                print(ret.stderr, end="" if ret.stderr.endswith("\n") else "\n")
            raise subprocess.CalledProcessError(
                ret.returncode, cmd, output=ret.stdout, stderr=ret.stderr
            )
        results.append(ret.returncode)
    return results


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gen_extra(module_name, specs=None, mubin_dir=None):
    if module_name not in MODULE_BUILDERS:
        raise ValueError(f"Unknown module '{module_name}'")
    spec_fn, _ = MODULE_BUILDERS[module_name]
    module_specs = spec_fn() if specs is None else specs
    module_artifact_dir = os.path.join(get_artifact_root(get_base_dir()), module_name)
    os.makedirs(module_artifact_dir, exist_ok=True)
    if module_name == "gemm":
        kernel_map = get_mubin_gemm_kernel_map(module_specs)
    elif module_name == "flash_attention":
        kernel_map = get_mubin_flash_attention_kernel_map(module_specs)
    elif module_name == "flash_attention_bwd":
        kernel_map = get_mubin_flash_attention_bwd_kernel_map(module_specs)
    elif module_name == "flash_mla":
        kernel_map = get_mubin_flash_mla_kernel_map(module_specs)
    else:
        kernel_map = get_mubin_sage_attention_kernel_map(module_specs)

    if mubin_dir is None:
        mubin_dir = os.path.join(module_artifact_dir, "mubin")
    object_by_name = {
        path.stem: path
        for path in sorted(Path(mubin_dir).glob("*.o"))
        if path.is_file()
    }
    mapped_names = {row["kernel_name"] for row in kernel_map}
    object_names = set(object_by_name)
    if object_names != mapped_names:
        missing = sorted(mapped_names - object_names)
        unexpected = sorted(object_names - mapped_names)
        details = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if unexpected:
            details.append("unexpected: " + ", ".join(unexpected))
        raise RuntimeError(
            f"Generated MUBIN object set mismatch for {module_name}: "
            + "; ".join(details)
        )
    if not object_by_name:
        raise FileNotFoundError(f"No generated .o files found in {mubin_dir}")

    dispatch_hashes = [row["dispatch_hash"] for row in kernel_map]
    if len(dispatch_hashes) != len(set(dispatch_hashes)):
        raise ValueError(f"Duplicate dispatch hashes for {module_name}")
    kernel_map = [
        {
            "kernel_name": row["kernel_name"],
            "dispatch_hash": row["dispatch_hash"],
            "file_hash": sha256_file(object_by_name[row["kernel_name"]]),
        }
        for row in kernel_map
    ]
    kernel_map_output = os.path.join(module_artifact_dir, "kernel_map.json")
    with open(kernel_map_output, "w", encoding="utf-8") as f:
        json.dump(kernel_map, f, indent=2)
        f.write("\n")
    return Path(kernel_map_output), len(kernel_map)


def gen_asm(module_name, arch_name=None, verbose=False):
    target_arch, render_arch, compile_arch = resolve_arch_config(arch_name)

    base_dir = get_base_dir()

    render_dir = get_asm_render_dir()
    renderer = os.path.join(render_dir, "asm_render.py")
    if not os.path.isfile(renderer):
        raise FileNotFoundError(
            "asm_render is not initialized; run "
            "'git submodule update --init 3rdparty/asm_render' from the MATE root"
        )

    asm_kernel_dir = os.path.join(base_dir, "asm_kernel")
    if module_name not in MODULE_BUILDERS:
        raise ValueError(f"Unknown module '{module_name}'")

    spec_fn, config_fn = MODULE_BUILDERS[module_name]
    family_dirs = init_family_dirs(base_dir, module_name, remove_exist=True)
    asm_dir = family_dirs["asm"]
    mubin_dir = family_dirs["mubin"]

    specs = spec_fn()
    original_configs = config_fn(specs)
    render_specs = []
    spec_iter = iter([spec for spec in specs if getattr(spec, "valid", True)])
    used_provisional = set()
    for index, conf in enumerate(original_configs):
        assert len(conf) == 5
        spec = next(spec_iter)
        provisional = stable_provisional_name(module_name, index, conf)
        if provisional in used_provisional:
            raise ValueError(f"Duplicate provisional kernel name '{provisional}'")
        used_provisional.add(provisional)
        spec.kernel_name = provisional
        render_specs.append(spec)
    render_configs = config_fn(specs)

    cmd_list = []
    for conf in render_configs:
        assert len(conf) == 5

        asm_src, render_config, accept_arch_list, asm_mode_str, kernel_name = conf
        if target_arch not in accept_arch_list:
            raise ValueError(
                f"Kernel {kernel_name} does not support arch {target_arch}; "
                f"accepted arches: {accept_arch_list}"
            )

        src_file = os.path.join(asm_kernel_dir, asm_src)
        if not os.path.exists(src_file):
            raise Exception(f"ASM kernel file '{src_file}' not found!!!!!")

        asm_ret = os.path.join(asm_dir, f"{kernel_name}.asm")

        asm_obj = os.path.join(mubin_dir, f"{kernel_name}.o")
        if os.path.exists(asm_obj):
            os.remove(asm_obj)

            if verbose:
                print(f"remove exist file {asm_obj} !!!")

        # collect all cmd
        kern_name_prefix = ""
        def_str = json.dumps(render_config)
        render_cmd = (
            f"python3 {renderer} {src_file} {asm_ret} "
            f"--arch {render_arch} "
            f"--asm_mode {asm_mode_str}"
        ).split()
        render_cmd += ["--no_warn_reg_overflow"]
        render_cmd += ["--kern_name_prefix", f"{kern_name_prefix}"]
        render_cmd += ["-d", f"{def_str}"]

        mcc_path = shutil.which("mcc")
        if mcc_path is None:
            raise FileNotFoundError("mcc not found on PATH")
        mcc_dir = os.path.dirname(mcc_path)
        # Backward's final dV store is inlined, so all families can publish
        # assembler objects directly without a device-link step.
        cmd = (
            f"{mcc_dir}/musaasm --mcpu={compile_arch} {asm_ret} "
            f"-binShrink=1 --filetype=obj -o {asm_obj}"
        ).split()
        commands = [render_cmd, cmd]
        cmd_list.append(commands)

        if verbose:
            print(f"Generated commands for {kernel_name}")

    jobs = max(1, multiprocessing.cpu_count() // 2)
    total = len(cmd_list)
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as executor:
        future_to_idx = {
            executor.submit(run_cmd, cmds): idx for idx, cmds in enumerate(cmd_list)
        }
        result_list = [None] * total
        done = 0
        _print_progress(done, total)
        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            result_list[idx] = future.result()
            done += 1
            _print_progress(done, total)

        # check exec result
        all_kern = 0
        render_kern = 0
        compile_kern = 0
        for r in result_list:
            if r[0] == 0:
                render_kern += 1
            if all(result == 0 for result in r[1:]):
                compile_kern += 1
            all_kern += 1

        if render_kern != all_kern or compile_kern != all_kern:
            raise Exception(
                f"Abort!!! {render_kern}/{all_kern} kernels rendered, {compile_kern}/{all_kern} kernels compiled!"
            )

        if verbose:
            print(f"\nSuccessfully built {all_kern} asm kernels!\n")

    actual_by_provisional = []
    for spec in render_specs:
        provisional = spec.kernel_name
        provisional_asm = os.path.join(asm_dir, f"{provisional}.asm")
        actual = parse_actual_kernel_symbol(provisional_asm)
        actual_by_provisional.append((spec, provisional, actual))
    validate_unique_actual_names([actual for _, _, actual in actual_by_provisional])

    for spec, provisional, actual in actual_by_provisional:
        for suffix in (".asm",):
            src = os.path.join(asm_dir, f"{provisional}{suffix}")
            dst = os.path.join(asm_dir, f"{actual}{suffix}")
            if src != dst:
                if os.path.exists(dst):
                    raise FileExistsError(
                        f"Refusing to overwrite existing artifact {dst}"
                    )
                os.rename(src, dst)
        provisional_obj = os.path.join(mubin_dir, f"{provisional}.o")
        actual_obj = os.path.join(mubin_dir, f"{actual}.o")
        if provisional_obj != actual_obj:
            if os.path.exists(actual_obj):
                raise FileExistsError(
                    f"Refusing to overwrite existing artifact {actual_obj}"
                )
            os.rename(provisional_obj, actual_obj)
        spec.kernel_name = actual
    kernel_map_path, kernel_count = gen_extra(module_name, specs, mubin_dir)

    if verbose:
        print(f"Published {kernel_count} MUBIN objects and wrote {kernel_map_path}")
        print(f"\nCompleted building module '{module_name}' !!\n")

    return specs
