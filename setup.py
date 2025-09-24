from setuptools import setup, find_packages, Extension
import os
import glob
import sys
from typing import List

from torch_musa.utils.musa_extension import MUSAExtension, BuildExtension

ext_modules: List[Extension] = []

mcc_flags = [
    "-Od3",
    "-O2",
    "-DNDEBUG",
    "-std=c++17",
    "-fno-strict-aliasing",
    "-ffast-math",
    "-fmusa-flush-denormals-to-zero",
    "-mllvm",
    "-mtgpu-combine-instr-with-burst=0",
    "-mllvm",
    "-mtgpu-enchanced-minreg-schedule=1",
    "-mllvm",
    "-mtgpu-enable-preisel-sinking=0",
    "-mllvm",
    "-mtgpu-attr-alloc-first=1",
    "-mllvm",
    "-misched-recompute-slotindex",
]

cxx_flags = [
    "-O3",
    "-Wno-switch-bool",
    "-DPy_LIMITED_API=0x03090000",
]

# mla
kernel_sources = [
    "csrc/mla_pybind.mu",
    "csrc/fmha_pybind.mu",
]

include_path = [
    os.path.abspath("3rdparty/mutlass/include"),
    os.path.abspath("3rdparty/mutlass/experimental/fmha"),
]

# fmha
current_dir = os.getcwd()
try:
    os.chdir(os.path.join(current_dir, "csrc"))
    os.system(f"{sys.executable} -m generate_kernels")
finally:
    os.chdir(current_dir)

# instantiations_dir = os.path.abspath("csrc/instantiations")
# instantiation_files = glob.glob(os.path.join(instantiations_dir, "*.mu"))

instantiations_dir = os.path.join("csrc", "instantiations")
instantiation_files = glob.glob(os.path.join(instantiations_dir, "*.mu"))
instantiation_files = [f.replace(os.sep, "/") for f in instantiation_files]

kernel_sources.extend(instantiation_files)
# include_path.extend(["csrc/instantiations", "csrc"])
include_path.append(os.path.abspath("csrc"))

ext_modules.append(
    MUSAExtension(
        name="mate._C",
        sources=kernel_sources,
        include_dirs=include_path,
        extra_compile_args={
            "cxx": cxx_flags,
            "mcc": mcc_flags,
        },
    )
)


class NinjaBuildExtension(BuildExtension):
    def __init__(self, *args, **kwargs) -> None:
        # do not override env MAX_JOBS if already exists
        if not os.environ.get("MAX_JOBS"):
            max_num_jobs_cores = max(1, os.cpu_count() or 1)
            os.environ["MAX_JOBS"] = str(max_num_jobs_cores)
        super().__init__(*args, **kwargs)


cmdclass = {}

cmdclass["build_ext"] = NinjaBuildExtension

setup(
    name="mate",
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    packages=find_packages(include=["mate", "mate.*"]),
)
