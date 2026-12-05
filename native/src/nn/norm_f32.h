#pragma once

#include "kernels/norm/f32.h"
#include "nn/ctx.h"

namespace h3::nn {

struct NormF32 {
  const __nv_bfloat16* weight = nullptr;
  float eps = 1e-6f;
  const float* shift = nullptr;
  const float* scale = nullptr;
  const norm::Range* ranges = nullptr;
  int count = 0, stride = 0, mods = 0, row_begin = 0;
  bool center_mean = false;

  Tensor<float> operator()(Ctx& c,Tensor<const float> x) const;
  void forward(Ctx& c,Tensor<const float> x,Tensor<float> y) const;
};

}
