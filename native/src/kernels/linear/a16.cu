#include "kernels/linear/a16.h"

#include "core/check.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/convrot.cuh"
#include "kernels/linear/input.cuh"

#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace h3::linear::a16 {
namespace {

constexpr int k_threads = 256;
constexpr std::size_t k_workspace_bytes = std::size_t(32) << 20;

template<class T> __device__ float widen(T x) { return float(x); }
template<> __device__ float widen(__half x) { return __half2float(x); }
template<> __device__ float widen(__nv_bfloat16 x) { return __bfloat162float(x); }

template<class T, bool Rotate>
__global__ void prepare_rows(const T* src, __half* dst, int* exponents, int rows, int cols) {
  __shared__ float maxima[k_threads];
  __shared__ float rotation[Rotate ? (k_threads / 16) * k_convrot_group16_smem_stride : 1];
  for (int row = int(blockIdx.x); row < rows; row += int(gridDim.x)) {
    const std::size_t at = std::size_t(row) * cols;
    float maximum = 0.f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
      const float v = widen(src[at + col]);
      maximum = fmaxf(maximum, isfinite(v) ? fabsf(v) : CUDART_INF_F);
    }
    maxima[threadIdx.x] = maximum;
    __syncthreads();
    for (int step = k_threads / 2; step > 0; step /= 2) {
      if (threadIdx.x < step) maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + step]);
      __syncthreads();
    }
    const bool finite = isfinite(maxima[0]);
    int exp = 0;
    if (finite) (void)frexpf(maxima[0], &exp);
    exp = max(exp - 11, 0);
    if (threadIdx.x == 0) exponents[row] = exp;
    const float scale = finite ? ldexpf(1.f, -exp) : CUDART_NAN_F;
    if constexpr (Rotate) {
      const int lane = int(threadIdx.x) % 16, group = int(threadIdx.x) / 16;
      const unsigned mask = (group % 2) == 0 ? 0x0000ffffu : 0xffff0000u;
      float* sm = rotation + group * k_convrot_group16_smem_stride;
      for (int g = group; g < cols / 256; g += k_threads / 16) {
        const auto off = at + g * 256 + lane * 16;
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = widen(src[off + j]) * scale;
        rotate_group16(v, sm, lane, mask);
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[off + j] = __float2half_rn(v[j]);
      }
    } else {
      for (int col = threadIdx.x; col < cols; col += blockDim.x)
        dst[at + col] = __float2half_rn(widen(src[at + col]) * scale);
    }
    __syncthreads();
  }
}

template<bool Rotate>
void prepare(const void* src, cudaDataType type, __half* dst, int* exponents, int rows, int cols,
             cudaStream_t stream) {
  const int blocks = std::min(rows, 65535);
  switch (type) {
    case CUDA_R_32F: prepare_rows<float, Rotate><<<blocks, k_threads, 0, stream>>>(static_cast<const float*>(src), dst, exponents, rows, cols); break;
    case CUDA_R_16F: prepare_rows<__half, Rotate><<<blocks, k_threads, 0, stream>>>(static_cast<const __half*>(src), dst, exponents, rows, cols); break;
    case CUDA_R_16BF: prepare_rows<__nv_bfloat16, Rotate><<<blocks, k_threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(src), dst, exponents, rows, cols); break;
    default: throw std::invalid_argument("a16: unsupported floating input type");
  }
  CUDA_CHECK(cudaGetLastError());
}

__global__ void decode_i8(const std::int8_t* codes, __half* out, std::size_t count) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x)
    out[i] = __int2half_rn(int(codes[i]));
}

__global__ void restore(float* y, const int* x_exp, const int* w_exp, const float* scale, const __nv_bfloat16* bias,
                        int rows, int cols) {
  const std::size_t count = std::size_t(rows) * cols;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    const int row = int(i / cols), col = int(i % cols);
    float v;
    if (scale) {
      int exp = 0;
      const float s = scale[col];
      const float mantissa = frexpf(s, &exp);
      v = isfinite(s) && s > 0.f ? ldexpf(y[i] * mantissa, x_exp[row] + exp) : CUDART_NAN_F;
    } else {
      v = ldexpf(y[i], x_exp[row] + w_exp[col]);
    }
    if (bias) v += __bfloat162float(bias[col]);
    y[i] = v;
  }
}

__global__ void add_kernel(Accum a) {
  const std::size_t size = std::size_t(a.rows) * a.cols;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < size; i += std::size_t(gridDim.x) * blockDim.x) {
    float factor = a.factor;
    if (a.table) {
      int mod = 0;
      const int row = a.begin + int(i / a.cols);
      for (int r = 0; r < a.count; ++r)
        if (row >= a.ranges[r].begin && row < a.ranges[r].end) { mod = a.ranges[r].mod; break; }
      factor *= a.table[std::size_t(mod) * a.stride + i % a.cols];
    }
    a.dst[i] = fmaf(a.src[i], factor, a.dst[i]);
  }
}

__global__ void swiglu_kernel(const float* x, float* y, int rows, int cols) {
  const std::size_t size = std::size_t(rows) * cols;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < size; i += std::size_t(gridDim.x) * blockDim.x) {
    const auto at = 2 * (i / cols) * cols + i % cols;
    y[i] = linear::swiglu(x[at], x[at + cols]);
  }
}

unsigned grid_for(std::size_t count) {
  return unsigned(std::min((count + k_threads - 1) / k_threads, std::size_t(65535)));
}

bool float_type(cudaDataType type) { return type == CUDA_R_16F || type == CUDA_R_16BF || type == CUDA_R_32F; }

void validate_weight(const Weight& w, cudaDataType type, bool execute) {
  if (w.rows <= 0 || w.cols <= 0 ||
      (type != CUDA_R_16F && type != CUDA_R_16BF && type != CUDA_R_8I))
    throw std::invalid_argument("a16: invalid weight shape or type");
  if ((execute && type == CUDA_R_8I && !w.scale) || (type != CUDA_R_8I && w.scale))
    throw std::invalid_argument("a16: INT8 requires per-output float scale");
  if (w.w_scale || w.block_scale || w.rank || w.lora_up || w.lora_down || w.smooth_scale || w.group_size)
    throw std::invalid_argument("a16: unsupported weight encoding");
  if (w.hadamard != 0 && (type != CUDA_R_8I || w.hadamard != 256 || w.cols % 256 != 0))
    throw std::invalid_argument("a16: H256 requires INT8 and K divisible by 256");
  if (std::size_t(w.rows) * w.cols > std::numeric_limits<std::size_t>::max() / 16)
    throw std::invalid_argument("a16: weight exceeds addressable size");
}

void validate_run(const PreparedWeight& w, const Run& a) {
  if (a.rows < 0 || a.chunk_rows <= 0 || w.rows <= 0 || w.cols <= 0 || !float_type(a.x_type))
    throw std::invalid_argument("a16: invalid run shape, type or chunk size");
  constexpr auto limit = std::numeric_limits<std::size_t>::max() / 16;
  if (std::size_t(a.rows) * w.cols > limit || std::size_t(a.rows) * w.rows > limit)
    throw std::invalid_argument("a16: input or output exceeds addressable size");
}

}

PreparedWeight prepare_weight(Bump& storage, const Weight& w, cudaDataType type, cudaStream_t stream) {
  validate_weight(w, type, storage.base != nullptr);
  const bool i8 = type == CUDA_R_8I;
  const auto count = std::size_t(w.rows) * w.cols;
  auto* codes = storage.alloc<__half>(count);
  auto* exponents = i8 ? nullptr : storage.alloc<int>(w.rows);
  auto* scale = i8 ? storage.alloc<float>(w.rows) : nullptr;
  auto* bias = storage.alloc<__nv_bfloat16>(w.rows);
  PreparedWeight out{.codes=codes,.exponents=exponents,.scale=scale,.bias=w.bias ? bias : nullptr,
                     .rows=w.rows,.cols=w.cols,.hadamard=w.hadamard,.source_type=type,.stream=stream};
  if (!storage.base) return out;
  if (!w.codes) throw std::invalid_argument("a16: null weight");
  CUDA_CHECK(cudaGetDevice(&out.device));
  if (i8) {
    decode_i8<<<grid_for(count), k_threads, 0, stream>>>(static_cast<const std::int8_t*>(w.codes), codes, count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(scale, w.scale, std::size_t(w.rows)*sizeof(float), cudaMemcpyDeviceToDevice, stream));
  } else {
    prepare<false>(w.codes, type, codes, exponents, w.rows, w.cols, stream);
  }
  if (w.bias)
    CUDA_CHECK(cudaMemcpyAsync(bias, w.bias, std::size_t(w.rows)*sizeof(*bias), cudaMemcpyDeviceToDevice, stream));
  return out;
}

void multiply(Bump& scratch, const PreparedWeight& w, const Run& a, cudaStream_t stream) {
  validate_run(w,a);
  if (a.rows == 0) return;
  const int n = w.rows, k = w.cols;
  const int chunk = std::min(a.rows, a.chunk_rows);
  auto* x = scratch.alloc<__half>(std::size_t(chunk) * k);
  auto* x_exp = scratch.alloc<int>(chunk);
  auto* workspace = scratch.alloc(k_workspace_bytes);
  if (!scratch.base) return;
  if (!a.x || !a.y || !w.codes || (w.source_type == CUDA_R_8I ? !w.scale : !w.exponents))
    throw std::invalid_argument("a16: null operand or unprepared weight");
  int device = -1;
  CUDA_CHECK(cudaGetDevice(&device));
  if (device != w.device || stream != w.stream)
    throw std::invalid_argument("a16: prepared weight belongs to another device or stream");
  const std::size_t elem = a.x_type == CUDA_R_32F ? 4 : 2;
  if (overlaps(a.x,std::size_t(a.rows)*k*elem,a.y,std::size_t(a.rows)*n*sizeof(float)))
    throw std::invalid_argument("a16: overlapping input and output");
  std::uint64_t all_flags = ~std::uint64_t(0);
  for (int row = 0; row < a.rows;) {
    const int m = std::min(chunk, a.rows - row);
    const auto* src = static_cast<const std::byte*>(a.x) + std::size_t(row)*k*elem;
    auto* y = a.y + std::size_t(row)*n;
    if (w.hadamard == 256) prepare<true>(src, a.x_type, x, x_exp, m, k, stream);
    else prepare<false>(src, a.x_type, x, x_exp, m, k, stream);
    const auto bits = reinterpret_cast<std::uintptr_t>(w.codes) | reinterpret_cast<std::uintptr_t>(x) |
                      reinterpret_cast<std::uintptr_t>(y);
    const auto alignment = std::uint32_t(std::min<std::uintptr_t>(16, bits & (0 - bits)));
    std::uint64_t flags = 0;
    dense_gemm({.w=w.codes,.x=x,.y=y,.m=m,.n=n,.k=k,
                .ab_type=CUDA_R_16F,.cd_type=CUDA_R_32F,.compute=CUBLAS_COMPUTE_32F,
                .min_align=alignment,.workspace=workspace,.workspace_bytes=k_workspace_bytes,
                .numerical_impl_flags=a.numerical_impl_flags ? &flags : nullptr},stream);
    if (a.numerical_impl_flags) all_flags &= flags;
    restore<<<grid_for(std::size_t(m)*n), k_threads, 0, stream>>>(y,x_exp,w.exponents,w.scale,w.bias,m,n);
    CUDA_CHECK(cudaGetLastError());
    row += m;
  }
  if (a.numerical_impl_flags) *a.numerical_impl_flags = all_flags;
}

void multiply(Bump& scratch, const Args& a, cudaStream_t stream) {
  validate_weight(a.w,a.w_type,scratch.base != nullptr);
  const Run run{.x=a.x,.y=a.y,.rows=a.rows,.x_type=a.x_type,.chunk_rows=a.chunk_rows};
  validate_run({.rows=a.w.rows,.cols=a.w.cols},run);
  if (a.rows == 0) return;
  const auto w = prepare_weight(scratch,a.w,a.w_type,stream);
  multiply(scratch,w,run,stream);
}

void add(const Accum& a, cudaStream_t stream) {
  if (a.rows < 0 || a.cols <= 0 || a.begin < 0 || a.count < 0 ||
      (a.count > 0 && (!a.ranges || !a.table || a.stride < a.cols)) ||
      (a.count == 0 && a.ranges) || a.begin > std::numeric_limits<int>::max() - a.rows)
    throw std::invalid_argument("a16 add: invalid shape or gate");
  if (a.rows == 0) return;
  if (!a.dst || !a.src) throw std::invalid_argument("a16 add: null operand");
  add_kernel<<<grid_for(std::size_t(a.rows) * a.cols), k_threads, 0, stream>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu(const float* x, float* y, int rows, int cols, cudaStream_t stream) {
  if (rows < 0 || cols <= 0 || cols > std::numeric_limits<int>::max() / 2)
    throw std::invalid_argument("a16 swiglu: invalid shape");
  if (rows == 0) return;
  if (!x || !y || overlaps(x, std::size_t(rows) * cols * 2 * sizeof(float),
                           y, std::size_t(rows) * cols * sizeof(float)))
    throw std::invalid_argument("a16 swiglu: null or overlapping operands");
  swiglu_kernel<<<grid_for(std::size_t(rows) * cols), k_threads, 0, stream>>>(x, y, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

}
