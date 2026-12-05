#include "nn/linear.h"
#include "kernels/linear/a16.h"

#include <cmath>
#include <stdexcept>

namespace h3::nn {
namespace {

void validate_branches(const Linear& lin, const Ctx& c) {
  for (const auto& f : lin.branch) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    if (f.out_rows != lin.out_features() || !std::isfinite(f.scale) ||
        (!c.is_measuring() && (!f.a || !f.b)))
      throw std::invalid_argument("Linear FP32 forward: invalid LoRA factors");
  }
}

void add_branches(const Linear& lin, Ctx& c, Tensor<const float> x, Tensor<float> y) {
  for (const auto& f : lin.branch) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    auto branch_scope = c.scope();
    auto mid = c.alloc<float>(x.rows, f.rank);
    auto delta = c.alloc<float>(x.rows, y.cols);
    {
      auto tmp = c.scope();
      linear::a16::multiply(c.scratch, {.x=x.data,.y=mid.data,.rows=x.rows,
          .w={.codes=const_cast<__nv_bfloat16*>(f.a),.rows=f.rank,.cols=x.cols}}, c.stream);
    }
    {
      auto tmp = c.scope();
      linear::a16::multiply(c.scratch, {.x=mid.data,.y=delta.data,.rows=x.rows,
          .w={.codes=const_cast<__nv_bfloat16*>(f.b),.rows=y.cols,.cols=f.rank}}, c.stream);
    }
    if (!c.is_measuring())
      linear::a16::add({.dst=y.data,.src=delta.data,.rows=y.rows,.cols=y.cols,.factor=f.scale},c.stream);
  }
}

}

void Linear::forward(Ctx& c, Tensor<const float> x, Tensor<float> y) const {
  if (x.rows < 0 || x.rows != y.rows || x.cols != in_features() || y.cols != out_features())
    throw std::invalid_argument("Linear FP32 forward: shape mismatch");
  if ((format != linear::Format::bf16 && format != linear::Format::int8) ||
      path != linear::Path::base || c.tap.active())
    throw std::invalid_argument("Linear FP32 forward: unsupported format, path or tap");
  if (x.rows == 0) return;
  if (!c.is_measuring() && overlaps(x.data,x.bytes(),y.data,y.bytes()))
    throw std::invalid_argument("Linear FP32 forward: overlapping input and output");
  validate_branches(*this,c);
  linear::Weight weight = w;
  if (format == linear::Format::int8) {
    if (weight.hadamard != 0 && weight.hadamard != 256)
      throw std::invalid_argument("Linear FP32 forward: invalid INT8 ConvRot");
    weight.hadamard = 256;
  }
  {
    auto scope = c.scope();
    linear::a16::multiply(c.scratch, {.x=x.data,.y=y.data,.rows=x.rows,.w=weight,
        .w_type=format == linear::Format::int8 ? CUDA_R_8I : CUDA_R_16BF},c.stream);
  }
  add_branches(*this,c,x,y);
}

void add_gated(Ctx& c, const GateF32& gate, Tensor<const float> delta) {
  if (gate.h.cols != delta.cols || gate.begin < 0 || gate.begin > gate.h.rows ||
      delta.rows < 0 || delta.rows > gate.h.rows - gate.begin ||
      gate.count < 0 || (gate.count > 0 && (!gate.ranges || !gate.scale || gate.stride < delta.cols)) ||
      (gate.count == 0 && gate.ranges))
    throw std::invalid_argument("add_gated FP32: shape or gate mismatch");
  if (delta.empty() || c.is_measuring()) return;
  if (!gate.h.data || !delta.data) throw std::invalid_argument("add_gated FP32: null operand");
  linear::a16::add({.dst=gate.h.row(gate.begin),.src=delta.data,.rows=delta.rows,.cols=delta.cols,
      .table=gate.scale,.stride=gate.stride,.ranges=gate.ranges,.count=gate.count,.begin=gate.begin},c.stream);
}

void Linear::add_to(Ctx& c, Tensor<const float> x, const GateF32& gate) const {
  auto scope = c.scope();
  auto delta = c.alloc<float>(x.rows,out_features());
  forward(c,x,delta);
  add_gated(c,gate,delta);
}

}
