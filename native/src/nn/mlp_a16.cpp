#include "nn/mlp.h"

#include <algorithm>
#include <stdexcept>

namespace h3::nn {
namespace {

void run_mlp(const Mlp& mlp, Ctx& c, Tensor<const float> x, Tensor<float> y, const GateF32* gate) {
  if (mlp.act != Activation::swiglu || mlp.fc1.out_features() <= 0 ||
      mlp.fc1.out_features() % 2 != 0 || mlp.fc1.out_features() / 2 != mlp.fc2.in_features() ||
      x.rows < 0 || x.cols != mlp.fc1.in_features() || mlp.chunk_rows <= 0 ||
      (!gate && (x.rows != y.rows || y.cols != mlp.fc2.out_features())) ||
      (gate && (gate->h.cols != mlp.fc2.out_features() || gate->begin < 0 ||
                gate->begin > gate->h.rows || x.rows > gate->h.rows-gate->begin)))
    throw std::invalid_argument("Mlp FP32: unsupported activation or shape");
  if (x.empty()) return;
  if (!c.is_measuring()) {
    auto* dst = gate ? gate->h.data : y.data;
    if (!x.data || !dst || overlaps(x.data,x.bytes(),dst,gate ? gate->h.bytes() : y.bytes()))
      throw std::invalid_argument("Mlp FP32: null or overlapping input and output");
  }
  auto scope = c.scope();
  const auto fc1 = mlp.fc1.prepare_f32(c);
  const auto fc2 = mlp.fc2.prepare_f32(c);
  for (int row = 0; row < x.rows;) {
    const int m = std::min(mlp.chunk_rows,x.rows-row);
    auto chunk = c.scope();
    auto pre = c.alloc<float>(m,mlp.fc1.out_features());
    auto hidden = c.alloc<float>(m,mlp.fc2.in_features());
    fc1.forward(c,x.slice(row,m),pre);
    if (!c.is_measuring()) linear::a16::swiglu(pre.data,hidden.data,m,hidden.cols,c.stream);
    if (gate) {
      auto delta = c.alloc<float>(m,mlp.fc2.out_features());
      fc2.forward(c,hidden,delta);
      auto g = *gate;
      g.begin += row;
      add_gated(c,g,delta);
    } else {
      fc2.forward(c,hidden,y.slice(row,m));
    }
    row += m;
  }
}

}

void Mlp::forward(Ctx& c, Tensor<const float> x, Tensor<float> y) const {
  run_mlp(*this,c,x,y,nullptr);
}

void Mlp::add_to(Ctx& c, Tensor<const float> x, const GateF32& gate) const {
  run_mlp(*this,c,x,{},&gate);
}

}
