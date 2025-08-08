#!/bin/bash

pip3 install ninja pytest einops pre-commit numpy==1.24.0 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install /install/torch-2.5.0-cp310-cp310-linux_x86_64.whl -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install /install/torch_musa-2.1.0-cp310-cp310-linux_x86_64.whl -i https://pypi.tuna.tsinghua.edu.cn/simple
