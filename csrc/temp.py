from setuptools import setup, find_packages, Extension
import os
import glob
from typing import List

# import torch
from torch_musa.utils.musa_extension import MUSAExtension, BuildExtension

ext_modules: List[Extension] = []
archs = os.getenv("GPU_ARCHS", "mp_31")
print(archs)
