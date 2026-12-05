#include "check.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "kernels/linear/a16.h"
#include "nn/linear.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace h3;

namespace {

float value(std::size_t i, unsigned seed) {
  unsigned v = unsigned(i) ^ seed;
  v ^= v >> 16; v *= 0x7feb352du;
  v ^= v >> 15; v *= 0x846ca68bu; v ^= v >> 16;
  return float(int(v & 255) - 128) / 128.f;
}

struct Error {
  double max_abs = 0, sum_sq = 0, ref_sq = 0;
  void add(float got, double ref) {
    check::require(std::isfinite(got), "A16 nonfinite output");
    const double e = double(got) - ref;
    max_abs = std::max(max_abs, std::abs(e));
    sum_sq += e * e;
    ref_sq += ref * ref;
  }
  double relative() const { return std::sqrt(sum_sq / std::max(ref_sq, 1e-30)); }
};

template<class W> void run(int m, int n, int k, float x_gain, float w_gain, cudaStream_t stream, bool frontend) {
  std::vector<float> x(std::size_t(m) * k);
  std::vector<W> w(std::size_t(n) * k);
  std::vector<__nv_bfloat16> bias(n);
  std::vector<float> scales;
  constexpr bool i8 = std::is_same_v<W, std::int8_t>;
  if constexpr (i8) {
    scales.resize(n);
    for (int j = 0; j < n; ++j) scales[j] = w_gain * (1.f + float(j % 7) / 13.f);
  }
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = value(i, 7) * x_gain;
  for (std::size_t i = 0; i < w.size(); ++i) {
    if constexpr (i8) w[i] = W(value(i, 19) * 128.f);
    else w[i] = W(value(i, 19) * w_gain);
  }
  for (int j = 0; j < n; ++j) bias[j] = __float2bfloat16_rn(value(j, 31));
  Arena operands;
  auto carve = [&](Bump& b) {
    auto* dx = b.alloc<float>(x.size());
    auto* dw = b.alloc<W>(w.size());
    auto* db = b.alloc<__nv_bfloat16>(bias.size());
    auto* dy = b.alloc<float>(std::size_t(m) * n);
    auto* ds = i8 ? b.alloc<float>(n) : nullptr;
    return linear::a16::Args{.x=dx, .y=dy, .rows=m, .w={.codes=dw,.scale=ds,.bias=db,.rows=n,.cols=k},
                            .w_type=(i8 ? CUDA_R_8I : (std::is_same_v<W, __half> ? CUDA_R_16F : CUDA_R_16BF))};
  };
  Bump bm = Bump::measure(); (void)carve(bm);
  operands.resize(bm.bytes());
  auto b = Bump::over(operands.at(0), operands.capacity());
  auto a = carve(b);
  CUDA_CHECK(cudaMemcpy(const_cast<void*>(a.x), x.data(), x.size()*sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(a.w.codes, w.data(), w.size()*sizeof(W), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(a.w.bias), bias.data(), bias.size()*sizeof(bias[0]), cudaMemcpyHostToDevice));
  if constexpr (i8) CUDA_CHECK(cudaMemcpy(a.w.scale, scales.data(), scales.size()*sizeof(float), cudaMemcpyHostToDevice));
  nn::Linear lin{.w=a.w};
  auto call = [&](nn::Ctx& c) {
    if (frontend) lin.forward(c,{static_cast<const float*>(a.x),m,k},{a.y,m,n});
    else { auto scope = c.scope(); linear::a16::multiply(c.scratch,a,c.stream); }
  };
  auto measure = nn::Ctx::measure();
  call(measure);
  Arena scratch; scratch.resize(measure.total_bytes());
  auto c = nn::Ctx::over(scratch.at(0),scratch.capacity(),stream);
  call(c); call(c); gpu::sync_setup(stream);
  auto start = gpu::Event::create(cudaEventDefault), end = gpu::Event::create(cudaEventDefault);
  start.record(stream);
  for(int i=0;i<8;++i) call(c);
  end.record(stream); end.sync();
  float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,start,end)); ms/=8;
  Error err;
  const int samples = m*n<=4096 ? m*n : 64;
  for(int t=0;t<samples;++t) {
    int i=m*n<=4096?t/n:(t*127+3)%m, j=m*n<=4096?t%n:(t*431+17)%n;
    double ref=0;
    for(int q=0;q<k;++q) ref+=double(x[std::size_t(i)*k+q])*float(w[std::size_t(j)*k+q]);
    if constexpr (i8) ref *= scales[j];
    ref+=float(bias[j]);
    float got=0; CUDA_CHECK(cudaMemcpy(&got,a.y+std::size_t(i)*n+j,sizeof(got),cudaMemcpyDeviceToHost));
    err.add(got,ref);
  }
  check::require(err.relative()<1e-5,"A16 reference mismatch");
  check::require(c.total_bytes()==measure.total_bytes(),"measure/replay scratch mismatch");
  std::printf("A16 %s M=%d N=%d K=%d samples=%d max_abs=%.9g rel_l2=%.9g ms=%.4f scratch=%zu\n",
              i8 ? "INT8" : (frontend ? "BF16" : "FP16"),m,n,k,samples,err.max_abs,err.relative(),ms,scratch.capacity());
}

}

int main() {
  return check::run("nn_linear_a16", [] {
    auto stream = gpu::Stream::create();
    run<__half>(13,32,64,1.f,1.f,stream,false);
    run<__nv_bfloat16>(13,32,64,65536.f,65536.f,stream,true);
    run<__nv_bfloat16>(1024,21504,5376,1.f,1.f,stream,true);
    run<__half>(1024,28672,5376,1.f,1.f,stream,false);
    run<std::int8_t>(13,32,64,1.f,0.0037f,stream,false);
    run<std::int8_t>(13,32,64,65536.f,0.0037f,stream,false);
    run<std::int8_t>(1024,21504,5376,1.f,0.0037f,stream,false);
  });
}
