#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace h3::attn::volta {

// Row-major [Q heads | K heads | V heads]. RoPE matrices [rows,pairs,4]
// act on (i,i+pairs); remaining dimensions are unchanged.
struct Prepare {
  const float* qkv = nullptr;
  __half *q = nullptr, *k = nullptr, *v = nullptr;
  float* v_peak = nullptr;
  const __nv_bfloat16 *q_norm = nullptr, *k_norm = nullptr, *rope = nullptr;
  int rows = 0, heads = 0, kv_heads = 0, dim = 128, rope_pairs = 0;
  float eps = 1e-6f;
  int valid_queries = -1, valid_keys = -1;
};

void validate(const Prepare& a,bool execute);
void prepare(const Prepare& a,cudaStream_t stream);
void restore_values(float* out,const float* v_peak,int rows,int heads,int kv_heads,int dim,cudaStream_t stream);

}
