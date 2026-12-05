#include "nn/linear.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace h3::nn {
namespace {

void validate_io(const Ctx& c, Tensor<const float> x, int in, Tensor<float> y, int out) {
  if (x.rows < 0 || x.rows != y.rows || x.cols != in || y.cols != out || in <= 0 || out <= 0)
    throw std::invalid_argument("Linear FP32 forward: shape mismatch");
  if (x.rows > 0 && !c.is_measuring() && (!x.data || !y.data || overlaps(x.data,x.bytes(),y.data,y.bytes())))
    throw std::invalid_argument("Linear FP32 forward: null or overlapping input and output");
}

void validate_gate(const Ctx& c, const GateF32& gate, int rows, int cols) {
  if (gate.h.cols != cols || gate.begin < 0 || gate.begin > gate.h.rows ||
      rows < 0 || rows > gate.h.rows - gate.begin ||
      gate.count < 0 || (gate.count > 0 && (!gate.ranges || !gate.scale || gate.stride < cols)) ||
      (gate.count == 0 && gate.ranges))
    throw std::invalid_argument("add_gated FP32: shape or gate mismatch");
  if (rows > 0 && !c.is_measuring() && !gate.h.data)
    throw std::invalid_argument("add_gated FP32: null residual");
}

}

PreparedLinearF32 Linear::prepare_f32(Ctx& c) const {
  if ((format != linear::Format::bf16 && format != linear::Format::int8 && format != linear::Format::int4 && format != linear::Format::nvfp4) ||
      path != linear::Path::base || c.tap.active() || chunk_rows <= 0)
    throw std::invalid_argument("Linear FP32: unsupported format, path, tap or chunk size");
  for (const auto& f : branch) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    if (f.out_rows != out_features() || !std::isfinite(f.scale) ||
        (!c.is_measuring() && (!f.a || !f.b)))
      throw std::invalid_argument("Linear FP32: invalid LoRA factors");
  }
  linear::Weight weight = w;
  if (format == linear::Format::int8) {
    if (weight.hadamard != 0 && weight.hadamard != 256)
      throw std::invalid_argument("Linear FP32: invalid INT8 ConvRot");
    weight.hadamard = 256;
  }
  PreparedLinearF32 out;
  out.chunk_rows = chunk_rows;
  out.branches.reserve(branch.size() + (weight.rank > 0 ? 1 : 0));
  using linear::a16::Encoding;
  Encoding encoding = Encoding::bf16;
  if (format == linear::Format::int8) encoding = Encoding::i8;
  if (format == linear::Format::nvfp4) encoding = Encoding::nvfp4;
  if (format == linear::Format::int4)
    encoding = weight.hadamard == 256 && weight.group_size == 0 ? Encoding::convrot_i4 : Encoding::group_i4;
  const bool native = encoding == Encoding::group_i4 || encoding == Encoding::nvfp4;
  if (weight.rank < 0 || weight.rank > linear::int4::max_rank ||
      (!native && (weight.rank || weight.lora_down || weight.lora_up)) ||
      (weight.rank > 0 && !c.is_measuring() && (!weight.lora_down || !weight.lora_up)) ||
      (weight.rank == 0 && bool(weight.lora_down) != bool(weight.lora_up)))
    throw std::invalid_argument("Linear FP32: invalid native SVD factors");
  // Only the packed residual sees x / smooth and rotation. The loader has
  // already folded smooth into the internal down factor; both down projections
  // therefore consume the original FP32 input.
  const int rank = weight.rank;
  const auto* down_eff = weight.lora_down;
  const auto* up_raw = weight.lora_up;
  weight.rank = 0; weight.lora_down = nullptr; weight.lora_up = nullptr;
  out.main = linear::a16::prepare_weight(c.scratch,weight,encoding,c.stream);
  auto append = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, int r, float scale) {
    const auto down = linear::a16::prepare_weight(c.scratch,
        {.codes=const_cast<__nv_bfloat16*>(a),.rows=r,.cols=in_features()},CUDA_R_16BF,c.stream);
    const auto up = linear::a16::prepare_weight(c.scratch,
        {.codes=const_cast<__nv_bfloat16*>(b),.rows=out_features(),.cols=r},CUDA_R_16BF,c.stream);
    out.branches.push_back({down,up,scale});
  };
  if (rank > 0) append(down_eff,up_raw,rank,1.f);
  for (const auto& f : branch) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    append(f.a,f.b,f.rank,f.scale);
  }
  return out;
}

void PreparedLinearF32::forward(Ctx& c, Tensor<const float> x, Tensor<float> y) const {
  validate_io(c,x,main.cols,y,main.rows);
  if (chunk_rows <= 0 || c.tap.active()) throw std::invalid_argument("prepared Linear FP32: invalid chunk/tap");
  for (int row = 0; row < x.rows;) {
    const int m = std::min(chunk_rows,x.rows-row);
    const auto src = x.slice(row,m);
    const auto dst = y.slice(row,m);
    {
      auto scope = c.scope();
      linear::a16::multiply(c.scratch,main,{.x=src.data,.y=dst.data,.rows=m,.chunk_rows=chunk_rows},c.stream);
    }
    for (const auto& f : branches) {
      auto branch_scope = c.scope();
      auto mid = c.alloc<float>(m,f.down.rows);
      auto delta = c.alloc<float>(m,main.rows);
      {
        auto scope = c.scope();
        linear::a16::multiply(c.scratch,f.down,{.x=src.data,.y=mid.data,.rows=m,.chunk_rows=chunk_rows},c.stream);
      }
      {
        auto scope = c.scope();
        linear::a16::multiply(c.scratch,f.up,{.x=mid.data,.y=delta.data,.rows=m,.chunk_rows=chunk_rows},c.stream);
      }
      if (!c.is_measuring())
        linear::a16::add({.dst=dst.data,.src=delta.data,.rows=m,.cols=main.rows,.factor=f.scale},c.stream);
    }
    row += m;
  }
}

void Linear::forward(Ctx& c, Tensor<const float> x, Tensor<float> y) const {
  validate_io(c,x,in_features(),y,out_features());
  if (x.rows == 0) return;
  auto scope = c.scope();
  prepare_f32(c).forward(c,x,y);
}

void add_gated(Ctx& c, const GateF32& gate, Tensor<const float> delta) {
  validate_gate(c,gate,delta.rows,delta.cols);
  if (delta.empty() || c.is_measuring()) return;
  if (!delta.data) throw std::invalid_argument("add_gated FP32: null delta");
  linear::a16::add({.dst=gate.h.row(gate.begin),.src=delta.data,.rows=delta.rows,.cols=delta.cols,
      .table=gate.scale,.stride=gate.stride,.ranges=gate.ranges,.count=gate.count,.begin=gate.begin},c.stream);
}

void Linear::add_to(Ctx& c, Tensor<const float> x, const GateF32& gate) const {
  if (x.cols != in_features() || x.rows < 0) throw std::invalid_argument("Linear FP32 add_to: shape mismatch");
  validate_gate(c,gate,x.rows,out_features());
  if (x.rows == 0) return;
  if (!c.is_measuring() && (!x.data || overlaps(x.data,x.bytes(),gate.h.row(gate.begin),std::size_t(x.rows)*out_features()*sizeof(float))))
    throw std::invalid_argument("Linear FP32 add_to: null or overlapping residual input");
  auto scope = c.scope();
  const auto prepared = prepare_f32(c);
  for (int row = 0; row < x.rows;) {
    const int m = std::min(chunk_rows,x.rows-row);
    auto chunk = c.scope();
    auto delta = c.alloc<float>(m,out_features());
    prepared.forward(c,x.slice(row,m),delta);
    auto g = gate;
    g.begin += row;
    add_gated(c,g,delta);
    row += m;
  }
}

}
