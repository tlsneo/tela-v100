#include "check.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/cuda_raii.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace h3;

namespace {

constexpr std::size_t k_workspace_bytes = std::size_t(32) << 20;

struct Shape {
  int m, n, k;
  int ldw, ldx, ldy;
};

struct Buffers {
  __half* w;
  __half* x;
  float* y;
  void* workspace;
};

Buffers carve(Bump& b, Shape s) {
  return {b.alloc<__half>(std::size_t(s.n) * s.ldw),
          b.alloc<__half>(std::size_t(s.m) * s.ldx),
          b.alloc<float>(std::size_t(s.m) * s.ldy),
          b.alloc(k_workspace_bytes)};
}

__host__ __device__ float value(std::size_t i, std::uint32_t seed, bool large) {
  if (large) return seed == 7 ? 128.f : 1.f;
  std::uint32_t x = std::uint32_t(i) ^ seed;
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return (int(x & 255) - 128) / 128.f;
}

__global__ void fill_half(__half* out, std::size_t count, std::uint32_t seed, bool large) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = __float2half_rn(value(i, seed, large));
}

__global__ void fill_float(float* out, std::size_t count, float v) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = v;
}

void init(Buffers b, Shape s, bool large, cudaStream_t stream) {
  const std::size_t nw = std::size_t(s.n) * s.ldw, nx = std::size_t(s.m) * s.ldx;
  const std::size_t ny = std::size_t(s.m) * s.ldy;
  fill_half<<<unsigned((nw + 255) / 256), 256, 0, stream>>>(b.w, nw, 19, large);
  CUDA_CHECK(cudaGetLastError());
  fill_half<<<unsigned((nx + 255) / 256), 256, 0, stream>>>(b.x, nx, 7, large);
  CUDA_CHECK(cudaGetLastError());
  fill_float<<<unsigned((ny + 255) / 256), 256, 0, stream>>>(b.y, ny, 3.f);
  CUDA_CHECK(cudaGetLastError());
}

double reference(Shape s, int row, int col, bool large) {
  double sum = 0;
  for (int k = 0; k < s.k; ++k)
    sum += double(value(std::size_t(row) * s.ldx + k, 7, large)) *
           value(std::size_t(col) * s.ldw + k, 19, large);
  return sum;
}

struct Error {
  double max_abs = 0, sum_sq = 0, ref_sq = 0;
  void add(float got, double ref) {
    check::require(std::isfinite(got), "nonfinite DenseGemm output");
    const double diff = double(got) - ref;
    max_abs = std::max(max_abs, std::abs(diff));
    sum_sq += diff * diff;
    ref_sq += ref * ref;
  }
  double relative() const { return std::sqrt(sum_sq / std::max(ref_sq, 1e-30)); }
  void verify() const {
    check::require(max_abs < 0.02 && relative() < 1e-4, "DenseGemm differs from FP64 reference");
  }
};

linear::DenseGemm args(Buffers b, Shape s) {
  return {.w = b.w, .x = b.x, .y = b.y, .m = s.m, .n = s.n, .k = s.k,
          .ab_type = CUDA_R_16F, .cd_type = CUDA_R_32F, .compute = CUBLAS_COMPUTE_32F,
          .ldx = s.ldx, .ldy = s.ldy, .workspace = b.workspace,
          .workspace_bytes = k_workspace_bytes, .ldw = s.ldw};
}

Buffers allocate(Arena& arena, Shape s) {
  Bump measure = Bump::measure();
  (void)carve(measure, s);
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  check::require(free > measure.bytes() + (std::size_t(256) << 20), "insufficient free GPU memory for bounded GEMM test");
  arena.resize(measure.bytes());
  auto b = Bump::over(arena.at(0), arena.capacity());
  return carve(b, s);
}

void check_strides(cudaStream_t stream) {
  const Shape s{13, 32, 64, 80, 80, 64};
  Arena arena;
  const auto b = allocate(arena, s);
  init(b, s, false, stream);
  auto g = args(b, s);
  g.alpha = 0.5f;
  g.beta = 2.f;
  linear::dense_gemm(g, stream);
  gpu::sync_download(stream);
  std::vector<float> y(std::size_t(s.m) * s.ldy);
  CUDA_CHECK(cudaMemcpy(y.data(), b.y, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
  Error error;
  for (int i = 0; i < s.m; ++i) {
    for (int j = 0; j < s.n; ++j)
      error.add(y[std::size_t(i) * s.ldy + j], 0.5 * reference(s, i, j, false) + 6);
    for (int j = s.n; j < s.ldy; ++j)
      check::require(y[std::size_t(i) * s.ldy + j] == 3.f, "output stride padding overwritten");
  }
  error.verify();
  std::printf("DenseGemm strides alpha/beta PASS cells=%d max_abs=%.9g rel_l2=%.9g\n",
              s.m * s.n, error.max_abs, error.relative());
}

void run_shape(Shape s, bool large, cudaStream_t stream) {
  Arena arena;
  const auto b = allocate(arena, s);
  init(b, s, large, stream);
  const auto g = args(b, s);
  for (int i = 0; i < 2; ++i) linear::dense_gemm(g, stream);
  gpu::sync_setup(stream);
  auto start = gpu::Event::create(cudaEventDefault);
  auto stop = gpu::Event::create(cudaEventDefault);
  start.record(stream);
  for (int i = 0; i < 8; ++i) linear::dense_gemm(g, stream);
  stop.record(stream);
  stop.sync();
  float elapsed_ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  const double ms = elapsed_ms / 8.;
  Error error;
  for (int t = 0; t < 32; ++t) {
    const int i = (t * 127 + 3) % s.m, j = (t * 431 + 17) % s.n;
    float got = 0;
    CUDA_CHECK(cudaMemcpy(&got, b.y + std::size_t(i) * s.ldy + j, sizeof(got), cudaMemcpyDeviceToHost));
    error.add(got, reference(s, i, j, large));
    if (large && t == 0) std::printf("DenseGemm FP32 range sample=%.0f expected=%.0f\n", got, reference(s, i, j, large));
  }
  error.verify();
  std::printf("DenseGemm M=%d N=%d K=%d ms=%.4f TFLOPS=%.2f max_abs=%.9g rel_l2=%.9g scratch_bytes=%zu\n",
              s.m, s.n, s.k, ms, 2. * s.m * s.n * s.k / ms / 1e9, error.max_abs, error.relative(), arena.capacity());
}

}

int main() {
  return check::run("kernels_dense_gemm", [] {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    if (prop.major < 7) throw check::Skip{"FP16 Tensor Core capability required"};
    std::printf("GPU%d %s sm_%d%d\n", device, prop.name, prop.major, prop.minor);
    auto stream = gpu::Stream::create();
    check_strides(stream);
    run_shape({128, 256, 1024, 1024, 1024, 256}, true, stream);
    for (int m : {1024, 4096}) {
      for (const auto& nk : {std::pair{21504, 5376}, std::pair{5376, 7168},
                            std::pair{28672, 5376}, std::pair{5376, 14336}}) {
        const auto [n, k] = nk;
        run_shape({m, n, k, k, k, n}, false, stream);
      }
    }
  });
}
