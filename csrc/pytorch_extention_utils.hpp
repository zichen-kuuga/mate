#pragma once
#include <Python.h>
#include <torch/library.h>
#include <torch_musa/csrc/aten/utils/Utils.h>

#define CHECK_DEVICE(x) TORCH_CHECK(at::musa::is_musa(x), #x " must be on MUSA");
#define CHECK_SHAPE(x, ...)                                   \
  TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), \
              #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
