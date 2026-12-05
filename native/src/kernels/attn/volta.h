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

// Global key coordinates, half-open interval; reversed/empty ranges allow no keys.
struct KeyRange { int begin=0,end=0; };

struct Mask {
  int valid_queries=-1, valid_keys=-1; // -1 means the physical length
  int query_offset=0, key_offset=0;
  bool causal=false; // absolute key position <= absolute query position
  const KeyRange* ranges=nullptr; // device array [queries], shared across heads
  int prefix_end=0; // union of [0,prefix_end) and each range, before causal
};

struct Args {
  View<const __half> q, k, v;
  View<float> out;
  int queries = 0, keys = 0, heads = 0, kv_heads = 0, dim = 128;
  float scale = 0.f;
  Mask mask;
  float* lse=nullptr; // optional contiguous [heads,queries], natural log; empty = -inf
};

void validate(const Args& a, bool execute);
void attend(const Args& a, cudaStream_t stream);

}
