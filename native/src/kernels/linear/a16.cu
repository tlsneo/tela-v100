#include "kernels/linear/a16.h"

#include "core/check.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/convrot.cuh"
#include "kernels/linear/hadamard.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/nvfp4_format.h"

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

template<class T>
struct FloatRows {
  const T* src;
  int cols;
  const __nv_bfloat16* smooth = nullptr;
  __device__ float operator()(int row, int col) const {
    const float v = widen(src[std::size_t(row) * cols + col]);
    if (!smooth) return v;
    const float s = widen(smooth[col]);
    return isfinite(s) && s > 0.f ? v / s : CUDART_NAN_F;
  }
};

__device__ int signed_nibble(const std::uint8_t* codes, std::size_t i) {
  const int q = (codes[i / 2] >> (4 * (i & 1))) & 15;
  return q < 8 ? q : q - 16;
}

struct GroupI4Rows {
  const std::uint8_t* codes;
  const __half* scales;
  int rows, cols, group;
  __device__ float operator()(int row, int col) const {
    const float scale = __half2float(scales[std::size_t(col / group) * rows + row]);
    return isfinite(scale) && scale > 0.f
               ? float(signed_nibble(codes, std::size_t(row) * cols + col)) * scale
               : CUDART_NAN_F;
  }
};

struct Fp4Rows {
  const std::uint8_t* codes;
  const std::uint8_t* scales;
  int cols, stride;
  __device__ float operator()(int row, int col) const {
    const int block = col / nvfp4::k_block_elems;
    const std::size_t at = std::size_t(block / 4) * stride * 4 + std::size_t(row) * 4 + block % 4;
    const std::size_t i = std::size_t(row) * cols + col;
    const std::uint8_t q = (codes[i / 2] >> (4 * (i & 1))) & 15;
    return nvfp4::decode_e2m1(q) * nvfp4::decode_ue4m3(scales[at]);
  }
};

template<Encoding E>
struct Fp8Rows {
  const std::uint8_t* codes;
  int cols;
  __device__ float operator()(int row, int col) const {
    const unsigned code = codes[std::size_t(row) * cols + col];
    if constexpr (E == Encoding::fp8_e4m3) return nvfp4::decode_e4m3(std::uint8_t(code));
    const unsigned exp = (code >> 2) & 31, mant = code & 3;
    float mag;
    if (exp == 31) mag = mant ? CUDART_NAN_F : CUDART_INF_F;
    else if (exp == 0) mag = ldexpf(float(mant), -16);
    else mag = nvfp4::bits_to_float(((exp + 112u) << 23) | (mant << 21));
    return code & 128 ? -mag : mag;
  }
};

template<class Load, Rotation Rot>
__global__ void prepare_rows(Load load, __half* dst, int* exponents, int rows, int cols) {
  __shared__ float maxima[k_threads];
  __shared__ float rotation[Rot == Rotation::convrot256 ? (k_threads / 16) * k_convrot_group16_smem_stride : 1];
  for (int row = int(blockIdx.x); row < rows; row += int(gridDim.x)) {
    const std::size_t at = std::size_t(row) * cols;
    float maximum = 0.f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
      const float v = load(row, col);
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
    if constexpr (Rot == Rotation::convrot256) {
      const int lane = int(threadIdx.x) % 16, group = int(threadIdx.x) / 16;
      const unsigned mask = (group % 2) == 0 ? 0x0000ffffu : 0xffff0000u;
      float* sm = rotation + group * k_convrot_group16_smem_stride;
      for (int g = group; g < cols / 256; g += k_threads / 16) {
        const auto off = at + g * 256 + lane * 16;
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = load(row, g * 256 + lane * 16 + j) * scale;
        rotate_group16(v, sm, lane, mask);
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[off + j] = __float2half_rn(v[j]);
      }
    } else if constexpr (Rot == Rotation::walsh16) {
      for (int g = threadIdx.x; g < cols / 16; g += k_threads) {
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = load(row, g * 16 + j) * scale;
        nvfp4::hadamard16(v);
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[at + g * 16 + j] = __float2half_rn(v[j]);
      }
    } else if constexpr (Rot != Rotation::none) {
      constexpr int group_size = int(Rot), lanes = group_size / 8;
      const int lane = int(threadIdx.x) % lanes, group = int(threadIdx.x) / lanes;
      for (int g = group; g < cols / group_size; g += k_threads / lanes) {
        const int col = g * group_size + lane * 8;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = load(row, col + j) * scale;
        int4::detail::walsh_hadamard<group_size>(v, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[at + col + j] = __float2half_rn(v[j]);
      }
    } else {
      for (int col = threadIdx.x; col < cols; col += blockDim.x)
        dst[at + col] = __float2half_rn(load(row, col) * scale);
    }
    __syncthreads();
  }
}

template<Rotation Rot, class Load>
void prepare(Load load, __half* dst, int* exponents, int rows, int cols, cudaStream_t stream) {
  prepare_rows<Load, Rot><<<std::min(rows, 65535), k_threads, 0, stream>>>(load, dst, exponents, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

template<class T>
void prepare_float(const T* src, Rotation rot, __half* dst, int* exponents, int rows, int cols, cudaStream_t stream,
                   const __nv_bfloat16* smooth) {
  const FloatRows<T> load{src, cols, smooth};
  switch (rot) {
    case Rotation::none: return prepare<Rotation::none>(load,dst,exponents,rows,cols,stream);
    case Rotation::convrot256: return prepare<Rotation::convrot256>(load,dst,exponents,rows,cols,stream);
    case Rotation::walsh16: return prepare<Rotation::walsh16>(load,dst,exponents,rows,cols,stream);
    case Rotation::walsh64: return prepare<Rotation::walsh64>(load,dst,exponents,rows,cols,stream);
    case Rotation::walsh128: return prepare<Rotation::walsh128>(load,dst,exponents,rows,cols,stream);
    case Rotation::walsh256: return prepare<Rotation::walsh256>(load,dst,exponents,rows,cols,stream);
  }
  throw std::invalid_argument("a16: invalid rotation");
}

void prepare_input(const void* src, cudaDataType type, Rotation rot, __half* dst, int* exponents,
                   int rows, int cols, cudaStream_t stream, const __nv_bfloat16* smooth = nullptr) {
  switch (type) {
    case CUDA_R_32F: return prepare_float(static_cast<const float*>(src),rot,dst,exponents,rows,cols,stream,smooth);
    case CUDA_R_16F: return prepare_float(static_cast<const __half*>(src),rot,dst,exponents,rows,cols,stream,smooth);
    case CUDA_R_16BF: return prepare_float(static_cast<const __nv_bfloat16*>(src),rot,dst,exponents,rows,cols,stream,smooth);
    default: throw std::invalid_argument("a16: unsupported floating input type");
  }
}

template<bool Packed>
__global__ void decode_integer(const std::uint8_t* codes, __half* out, std::size_t count) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    const int v = Packed ? signed_nibble(codes, i) : int(reinterpret_cast<const std::int8_t*>(codes)[i]);
    out[i] = __int2half_rn(v);
  }
}

__global__ void restore(float* y, const int* x_exp, const int* w_exp, const float* scale, const __nv_bfloat16* bias,
                        int rows, int cols, bool global_scale) {
  const std::size_t count = std::size_t(rows) * cols;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    const int row = int(i / cols), col = int(i % cols);
    const int exponent = x_exp[row] + (w_exp ? w_exp[col] : 0);
    float v;
    if (scale) {
      int exp = 0;
      const float s = scale[global_scale ? 0 : col];
      const float mantissa = frexpf(s, &exp);
      v = isfinite(s) && s > 0.f ? ldexpf(y[i] * mantissa, exponent + exp) : CUDART_NAN_F;
    } else {
      v = ldexpf(y[i], exponent);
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

__global__ void transpose_group_scales(const __half* src, __half* dst, int rows, int groups) {
  const auto count = std::size_t(rows) * groups;
  for (std::size_t i = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
       i < count; i += std::size_t(gridDim.x)*blockDim.x)
    dst[(i % groups)*rows+i/groups] = src[i];
}

__global__ void pack_fp4_scales(const std::uint8_t* src, std::uint32_t* dst, int rows, int blocks, int stride) {
  const auto count = std::size_t((blocks+3)/4)*stride;
  for (std::size_t i = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
       i < count; i += std::size_t(gridDim.x)*blockDim.x) {
    const int row = int(i % stride), block = int(i / stride)*4;
    std::uint32_t word = 0;
    if (row < rows)
      for (int j = 0; j < 4 && block+j < blocks; ++j)
        word |= std::uint32_t(src[std::size_t(row)*blocks+block+j]) << (8*j);
    dst[i] = word;
  }
}

__global__ void fold_svd_down(const __nv_bfloat16* src, const __nv_bfloat16* smooth,
                              __nv_bfloat16* dst, int rank, int cols) {
  const auto count = std::size_t(rank)*cols;
  for (std::size_t i = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
       i < count; i += std::size_t(gridDim.x)*blockDim.x) {
    const float s = widen(smooth[i % cols]);
    dst[i] = __float2bfloat16_rn(isfinite(s) && s > 0.f ? widen(src[i])/s : CUDART_NAN_F);
  }
}

unsigned grid_for(std::size_t count) {
  return unsigned(std::min((count + k_threads - 1) / k_threads, std::size_t(65535)));
}

bool float_type(cudaDataType type) { return type == CUDA_R_16F || type == CUDA_R_16BF || type == CUDA_R_32F; }

Encoding encoding_of(cudaDataType type) {
  switch (type) {
    case CUDA_R_16F: return Encoding::f16;
    case CUDA_R_16BF: return Encoding::bf16;
    case CUDA_R_8I: return Encoding::i8;
    case CUDA_R_8F_E4M3: return Encoding::fp8_e4m3;
    case CUDA_R_8F_E5M2: return Encoding::fp8_e5m2;
    default: throw std::invalid_argument("a16: unsupported weight type");
  }
}

bool integer_rows(Encoding encoding) { return encoding == Encoding::i8 || encoding == Encoding::convrot_i4; }
bool fp8_rows(Encoding encoding) { return encoding == Encoding::fp8_e4m3 || encoding == Encoding::fp8_e5m2; }

Rotation validate_weight(const Weight& w, Encoding encoding, bool execute) {
  if (w.rows <= 0 || w.cols <= 0 ||
      std::size_t(w.rows) * w.cols > std::numeric_limits<std::size_t>::max() / 16)
    throw std::invalid_argument("a16: invalid weight shape");
  if (w.rank || w.lora_up || w.lora_down ||
      (w.smooth_scale && encoding != Encoding::group_i4 && encoding != Encoding::nvfp4))
    throw std::invalid_argument("a16: unsupported weight encoding; use FP32 Linear for native SVD factors");
  if (execute && !w.codes) throw std::invalid_argument("a16: null weight");
  if (encoding == Encoding::nvfp4) {
    if (w.w_scale || w.group_size != 16 || w.cols % 16 ||
        w.rows > std::numeric_limits<int>::max() - 3 || w.cols > std::numeric_limits<int>::max() - 63 ||
        (w.hadamard != 0 && w.hadamard != 16) || (execute && (!w.block_scale || !w.scale)))
      throw std::invalid_argument("a16: invalid native NVFP4 layout");
    return w.hadamard ? Rotation::walsh16 : Rotation::none;
  }
  if (w.block_scale) throw std::invalid_argument("a16: unexpected block scale");
  if (encoding == Encoding::group_i4) {
    if (w.scale || (execute && !w.w_scale) || w.hadamard ||
        (w.group_size != 64 && w.group_size != 128 && w.group_size != 256) || w.cols % w.group_size)
      throw std::invalid_argument("a16: invalid groupwise INT4 layout");
    return static_cast<Rotation>(w.group_size);
  }
  if (w.w_scale || w.group_size || (!integer_rows(encoding) && !fp8_rows(encoding) && w.scale) ||
      (execute && integer_rows(encoding) && !w.scale))
    throw std::invalid_argument("a16: invalid per-output scale layout");
  if (encoding == Encoding::convrot_i4 && w.hadamard != 256)
    throw std::invalid_argument("a16: packed ConvRot INT4 requires explicit H256");
  if (w.hadamard != 0 && (!integer_rows(encoding) || w.hadamard != 256 || w.cols % 256))
    throw std::invalid_argument("a16: invalid H256");
  if (encoding != Encoding::f16 && encoding != Encoding::bf16 && !integer_rows(encoding) && !fp8_rows(encoding))
    throw std::invalid_argument("a16: unknown encoding");
  return w.hadamard ? Rotation::convrot256 : Rotation::none;
}

void validate_run(const PreparedWeight& w, const Run& a) {
  if (a.rows < 0 || a.chunk_rows <= 0 || w.rows <= 0 || w.cols <= 0 || !float_type(a.x_type))
    throw std::invalid_argument("a16: invalid run shape, type or chunk size");
  constexpr auto limit = std::numeric_limits<std::size_t>::max() / 16;
  if (std::size_t(a.rows) * w.cols > limit || std::size_t(a.rows) * w.rows > limit)
    throw std::invalid_argument("a16: input or output exceeds addressable size");
}

}

void prepare_native_layout(const Weight& out, Encoding encoding, const void* scales_nk,
                           const __nv_bfloat16* down_raw, cudaStream_t stream) {
  if (encoding != Encoding::group_i4 && encoding != Encoding::nvfp4)
    throw std::invalid_argument("a16 native layout: expected grouped INT4 or NVFP4");
  if (out.rank < 0 || out.rank > int4::max_rank ||
      (out.rank > 0 && (!out.lora_down || !out.lora_up || !down_raw)) ||
      (out.rank == 0 && down_raw) || !scales_nk)
    throw std::invalid_argument("a16 native layout: invalid SVD factors or scales");
  if (out.rank > 0) {
    const auto bytes = std::size_t(out.rank)*out.cols*sizeof(__nv_bfloat16);
    // Distinct source and destination ensure retrying cannot divide the raw factor twice.
    if (out.cols <= 0 || overlaps(down_raw,bytes,out.lora_down,bytes))
      throw std::invalid_argument("a16 native layout: overlapping raw and effective down factors");
  }
  auto main = out;
  main.rank = 0; main.lora_up = nullptr; main.lora_down = nullptr;
  (void)validate_weight(main,encoding,true);
  if (encoding == Encoding::group_i4) {
    const int groups = out.cols/out.group_size;
    const auto count = std::size_t(out.rows)*groups;
    if (overlaps(scales_nk,count*sizeof(__half),out.w_scale,count*sizeof(__half)))
      throw std::invalid_argument("a16 native layout: overlapping group scales");
    transpose_group_scales<<<grid_for(count),k_threads,0,stream>>>(
        static_cast<const __half*>(scales_nk),const_cast<__half*>(out.w_scale),out.rows,groups);
  } else {
    const int blocks = out.cols/16, stride = nvfp4::scale_row_stride(out.rows);
    const auto count = std::size_t((blocks+3)/4)*stride;
    if (reinterpret_cast<std::uintptr_t>(out.block_scale)%alignof(std::uint32_t) ||
        overlaps(scales_nk,std::size_t(out.rows)*blocks,out.block_scale,count*sizeof(std::uint32_t)))
      throw std::invalid_argument("a16 native layout: unaligned or overlapping block scales");
    pack_fp4_scales<<<grid_for(count),k_threads,0,stream>>>(static_cast<const std::uint8_t*>(scales_nk),
        reinterpret_cast<std::uint32_t*>(const_cast<std::uint8_t*>(out.block_scale)),out.rows,blocks,stride);
  }
  CUDA_CHECK(cudaGetLastError());
  if (out.rank > 0) {
    auto* dst = const_cast<__nv_bfloat16*>(out.lora_down);
    const auto count = std::size_t(out.rank)*out.cols;
    if (out.smooth_scale) {
      fold_svd_down<<<grid_for(count),k_threads,0,stream>>>(down_raw,out.smooth_scale,dst,out.rank,out.cols);
      CUDA_CHECK(cudaGetLastError());
    } else {
      CUDA_CHECK(cudaMemcpyAsync(dst,down_raw,count*sizeof(*dst),cudaMemcpyDeviceToDevice,stream));
    }
  }
}

PreparedWeight prepare_weight(Bump& storage, const Weight& w, Encoding encoding, cudaStream_t stream) {
  const auto rotation = validate_weight(w,encoding,storage.base != nullptr);
  const bool integer = integer_rows(encoding);
  const auto count = std::size_t(w.rows) * w.cols;
  auto* codes = storage.alloc<__half>(count);
  auto* exponents = integer ? nullptr : storage.alloc<int>(w.rows);
  const int scale_count = (integer || fp8_rows(encoding)) ? w.rows : (encoding == Encoding::nvfp4 ? 1 : 0);
  auto* scale = scale_count ? storage.alloc<float>(scale_count) : nullptr;
  auto* bias = storage.alloc<__nv_bfloat16>(w.rows);
  auto* smooth = (encoding == Encoding::group_i4 || encoding == Encoding::nvfp4)
                     ? storage.alloc<__nv_bfloat16>(w.cols) : nullptr;
  PreparedWeight out{.codes=codes,.exponents=exponents,.scale=w.scale ? scale : nullptr,.bias=w.bias ? bias : nullptr,
                     .smooth=w.smooth_scale ? smooth : nullptr,.rows=w.rows,.cols=w.cols,.rotation=rotation,.encoding=encoding,.stream=stream};
  if (!storage.base) return out;
  CUDA_CHECK(cudaGetDevice(&out.device));
  if (integer) {
    const auto* src = static_cast<const std::uint8_t*>(w.codes);
    if (encoding == Encoding::convrot_i4)
      decode_integer<true><<<grid_for(count),k_threads,0,stream>>>(src,codes,count);
    else
      decode_integer<false><<<grid_for(count),k_threads,0,stream>>>(src,codes,count);
    CUDA_CHECK(cudaGetLastError());
  } else if (encoding == Encoding::group_i4) {
    prepare<Rotation::none>(GroupI4Rows{static_cast<const std::uint8_t*>(w.codes),w.w_scale,w.rows,w.cols,w.group_size},
                           codes,exponents,w.rows,w.cols,stream);
  } else if (encoding == Encoding::nvfp4) {
    prepare<Rotation::none>(Fp4Rows{static_cast<const std::uint8_t*>(w.codes),w.block_scale,w.cols,
                                    nvfp4::scale_row_stride(w.rows)},codes,exponents,w.rows,w.cols,stream);
  } else if (fp8_rows(encoding)) {
    const auto* src = static_cast<const std::uint8_t*>(w.codes);
    if (encoding == Encoding::fp8_e4m3)
      prepare<Rotation::none>(Fp8Rows<Encoding::fp8_e4m3>{src,w.cols},codes,exponents,w.rows,w.cols,stream);
    else
      prepare<Rotation::none>(Fp8Rows<Encoding::fp8_e5m2>{src,w.cols},codes,exponents,w.rows,w.cols,stream);
  } else {
    prepare_input(w.codes,encoding == Encoding::f16 ? CUDA_R_16F : CUDA_R_16BF,Rotation::none,
                  codes,exponents,w.rows,w.cols,stream);
  }
  if (scale_count && w.scale)
    CUDA_CHECK(cudaMemcpyAsync(scale,w.scale,std::size_t(scale_count)*sizeof(float),cudaMemcpyDeviceToDevice,stream));
  if (w.bias)
    CUDA_CHECK(cudaMemcpyAsync(bias,w.bias,std::size_t(w.rows)*sizeof(*bias),cudaMemcpyDeviceToDevice,stream));
  if (w.smooth_scale)
    CUDA_CHECK(cudaMemcpyAsync(smooth,w.smooth_scale,std::size_t(w.cols)*sizeof(*smooth),cudaMemcpyDeviceToDevice,stream));
  return out;
}

PreparedWeight prepare_weight(Bump& storage, const Weight& w, cudaDataType type, cudaStream_t stream) {
  return prepare_weight(storage,w,encoding_of(type),stream);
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
  if (!a.x || !a.y || !w.codes || (integer_rows(w.encoding) ? !w.scale : !w.exponents) ||
      (w.encoding == Encoding::nvfp4 && !w.scale))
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
    prepare_input(src,a.x_type,w.rotation,x,x_exp,m,k,stream,w.smooth);
    const auto bits = reinterpret_cast<std::uintptr_t>(w.codes) | reinterpret_cast<std::uintptr_t>(x) |
                      reinterpret_cast<std::uintptr_t>(y);
    const auto alignment = std::uint32_t(std::min<std::uintptr_t>(16, bits & (0 - bits)));
    std::uint64_t flags = 0;
    dense_gemm({.w=w.codes,.x=x,.y=y,.m=m,.n=n,.k=k,
                .ab_type=CUDA_R_16F,.cd_type=CUDA_R_32F,.compute=CUBLAS_COMPUTE_32F,
                .min_align=alignment,.workspace=workspace,.workspace_bytes=k_workspace_bytes,
                .numerical_impl_flags=a.numerical_impl_flags ? &flags : nullptr},stream);
    if (a.numerical_impl_flags) all_flags &= flags;
    restore<<<grid_for(std::size_t(m)*n), k_threads, 0, stream>>>(y,x_exp,w.exponents,w.scale,w.bias,m,n,w.encoding == Encoding::nvfp4);
    CUDA_CHECK(cudaGetLastError());
    row += m;
  }
  if (a.numerical_impl_flags) *a.numerical_impl_flags = all_flags;
}

void multiply(Bump& scratch, const Args& a, cudaStream_t stream) {
  validate_weight(a.w,encoding_of(a.w_type),scratch.base != nullptr);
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
