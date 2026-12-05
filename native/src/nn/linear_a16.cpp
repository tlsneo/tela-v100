#include "nn/linear.h"
#include "kernels/linear/a16.h"

#include <stdexcept>

namespace h3::nn {

void Linear::forward(Ctx& c, Tensor<const float> x, Tensor<float> y) const {
  if (x.rows != y.rows || x.cols != in_features() || y.cols != out_features())
    throw std::invalid_argument("Linear FP32 forward: shape mismatch");
  if ((format != linear::Format::bf16 && format != linear::Format::int8) ||
      path != linear::Path::base || has_branch() || c.tap.active())
    throw std::invalid_argument("Linear FP32 forward: unsupported format, path, branch or tap");
  auto scope = c.scope();
  linear::Weight weight = w;
  if (format == linear::Format::int8) {
    if (weight.hadamard != 0 && weight.hadamard != 256)
      throw std::invalid_argument("Linear FP32 forward: invalid INT8 ConvRot");
    weight.hadamard = 256;
  }
  linear::a16::multiply(c.scratch, {.x = x.data, .y = y.data, .rows = x.rows, .w = weight,
                         .w_type = format == linear::Format::int8 ? CUDA_R_8I : CUDA_R_16BF}, c.stream);
}

}
