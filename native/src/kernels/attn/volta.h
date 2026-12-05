#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::attn::volta {

template<class T>
struct View {
  T* data = nullptr;
  std::int64_t row_stride = 0, head_stride = 0;
};

struct Args {
  View<const __half> q, k, v;
  View<float> out;
  int queries = 0, keys = 0, heads = 0, kv_heads = 0, dim = 128;
  float scale = 0.f;
};

void validate(const Args& a, bool execute);
void attend(const Args& a, cudaStream_t stream);

}
