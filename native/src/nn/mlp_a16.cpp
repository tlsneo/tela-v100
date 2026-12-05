#include "nn/mlp.h"
#include "kernels/linear/a16.h"

#include <stdexcept>

namespace h3::nn {

void Mlp::forward(Ctx& c, Tensor<const float> x, Tensor<float> y) const {
  if (act != Activation::swiglu || fc1.out_features() <= 0 ||
      fc1.out_features() % 2 != 0 || fc1.out_features() / 2 != fc2.in_features() ||
      x.rows < 0 || x.rows != y.rows || x.cols != fc1.in_features() || y.cols != fc2.out_features())
    throw std::invalid_argument("Mlp FP32 forward: unsupported activation or shape");
  if (x.empty()) return;
  auto scope = c.scope();
  auto pre = c.alloc<float>(x.rows,fc1.out_features());
  auto hidden = c.alloc<float>(x.rows,fc2.in_features());
  fc1.forward(c,x,pre);
  if (!c.is_measuring()) linear::a16::swiglu(pre.data,hidden.data,hidden.rows,hidden.cols,c.stream);
  fc2.forward(c,hidden,y);
}

void Mlp::add_to(Ctx& c, Tensor<const float> x, const GateF32& gate) const {
  auto scope = c.scope();
  auto delta = c.alloc<float>(x.rows,fc2.out_features());
  forward(c,x,delta);
  add_gated(c,gate,delta);
}

}
