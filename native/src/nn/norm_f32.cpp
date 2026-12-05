#include "nn/norm_f32.h"

#include <stdexcept>

namespace h3::nn {

void NormF32::forward(Ctx& c,Tensor<const float> x,Tensor<float> y) const {
  if(x.rows<0||x.cols<=0||x.rows!=y.rows||x.cols!=y.cols||c.tap.active())
    throw std::invalid_argument("FP32 norm: shape or tap");
  const norm::F32Args a{.x=x.data,.out=y.data,.rows=x.rows,.cols=x.cols,.weight=weight,.eps=eps,
      .shift=shift,.scale=scale,.ranges=ranges,.count=count,.stride=stride,.mods=mods,.row_begin=row_begin,.center_mean=center_mean};
  if(c.is_measuring())norm::validate(a,false);
  else norm::normalize(a,c.stream);
}

Tensor<float> NormF32::operator()(Ctx& c,Tensor<const float> x) const {
  auto y=x.rows==0?Tensor<float>{nullptr,0,x.cols}:c.alloc<float>(x.rows,x.cols);
  forward(c,x,y);
  return y;
}

}
