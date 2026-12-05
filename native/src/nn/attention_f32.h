#pragma once

#include "kernels/attn/attn.h"
#include "kernels/attn/volta.h"
#include "nn/linear.h"

namespace h3::nn {

struct AttentionF32 {
  Linear qkv, out;
  int heads = 0, kv_heads = 0, dim = 128, rope_pairs = 48;
  const __nv_bfloat16 *q_norm = nullptr, *k_norm = nullptr;
  float eps = 1e-6f;

  struct Options {
    const __nv_bfloat16* rope = nullptr;
    attn::volta::Mask mask{};
    attn::Plan plan{};
    float* lse = nullptr;
  };

  void forward(Ctx& c,Tensor<const float> x,Tensor<float> y,const Options& opts) const;
  void add_to(Ctx& c,Tensor<const float> x,const GateF32& gate,const Options& opts) const;
};

}
