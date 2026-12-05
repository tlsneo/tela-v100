#pragma once

#include "kernels/norm/norm.h"

namespace h3::norm {

struct F32Args {
  const float* x = nullptr;
  float* out = nullptr;
  int rows = 0, cols = 0;
  const __nv_bfloat16* weight = nullptr;
  float eps = 1e-6f;
  const float* shift = nullptr;
  const float* scale = nullptr;
  const Range* ranges = nullptr;
  int count = 0, stride = 0, mods = 0, row_begin = 0;
  bool center_mean = false;
};

void validate(const F32Args& a, bool execute);
void normalize(const F32Args& a, cudaStream_t stream);

}
