#pragma once

#include "core/bump.h"
#include "kernels/linear/linear.h"

namespace h3::linear::a16 {

enum class Encoding : std::uint8_t { f16, bf16, i8, convrot_i4, group_i4, nvfp4, fp8_e4m3, fp8_e5m2 };
enum class Rotation : int { none = 0, convrot256 = -256, walsh16 = 16, walsh64 = 64, walsh128 = 128, walsh256 = 256 };

struct Args {
  const void* x = nullptr;
  float* y = nullptr;
  int rows = 0;
  Weight w{};
  cudaDataType x_type = CUDA_R_32F;
  cudaDataType w_type = CUDA_R_16BF;
  int chunk_rows = 4096;
};

// Immutable snapshot in caller-owned arena storage. Keep storage alive until all
// uses finish; prepare again after changing weights. Use on the preparing stream/device.
struct PreparedWeight {
  const __half* codes = nullptr;
  const int* exponents = nullptr;
  const float* scale = nullptr;
  const __nv_bfloat16* bias = nullptr;
  const __nv_bfloat16* smooth = nullptr;
  int rows = 0, cols = 0;
  Rotation rotation = Rotation::none;
  Encoding encoding = Encoding::bf16;
  int device = -1;
  cudaStream_t stream = nullptr;
};

struct Run {
  const void* x = nullptr;
  float* y = nullptr;
  int rows = 0;
  cudaDataType x_type = CUDA_R_32F;
  int chunk_rows = 4096;
  std::uint64_t* numerical_impl_flags = nullptr; // Optional host intersection across all chunks.
};

// Cold loader step: disk row-major group/block scales -> native runtime layout;
// raw SVD down -> BF16 down_eff = down_raw / smooth. out codes, up, smooth and
// global scale (NVFP4) are already loaded; all buffers are device resident.
// A prepared runtime Weight must not be folded again.
void prepare_native_layout(const Weight& out, Encoding encoding, const void* scales_nk,
                           const __nv_bfloat16* down_raw, cudaStream_t stream);
PreparedWeight prepare_weight(Bump& storage, const Weight& w, Encoding encoding, cudaStream_t stream);
PreparedWeight prepare_weight(Bump& storage, const Weight& w, cudaDataType type, cudaStream_t stream);
void multiply(Bump& scratch, const PreparedWeight& w, const Run& a, cudaStream_t stream);
void multiply(Bump& scratch, const Args& a, cudaStream_t stream);

struct Accum {
  float* dst = nullptr;
  const float* src = nullptr;
  int rows = 0, cols = 0;
  float factor = 1.f;
  const float* table = nullptr;
  int stride = 0;
  const norm::Range* ranges = nullptr;
  int count = 0, begin = 0;
};

void add(const Accum& a, cudaStream_t stream);
void swiglu(const float* x, float* y, int rows, int cols, cudaStream_t stream);

}
