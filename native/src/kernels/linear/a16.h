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

}
