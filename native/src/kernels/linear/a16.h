#pragma once

#include "core/bump.h"
#include "kernels/linear/linear.h"

namespace h3::linear::a16 {

struct Args {
  const void* x = nullptr;
  float* y = nullptr;
  int rows = 0;
  Weight w{};
  cudaDataType x_type = CUDA_R_32F;
  cudaDataType w_type = CUDA_R_16BF;
};

void multiply(Bump& scratch, const Args& a, cudaStream_t stream);

struct Accum {
  float* dst = nullptr;
  const float* src = nullptr;
  int rows = 0, cols = 0;
  float factor = 1.f;
  const float* table = nullptr;
  int stride = 0;
  const norm::Range* ranges = nullptr;
  int count = 0, begin = 0;
};

void add(const Accum& a, cudaStream_t stream);
void swiglu(const float* x, float* y, int rows, int cols, cudaStream_t stream);

}
