#include "check.h"
#include "a16_reference.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "nn/linear.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace h3;
namespace a16 = linear::a16;

namespace {

void walsh(std::span<double> row, int group) {
  for (std::size_t base = 0; base < row.size(); base += group) {
    for (int step = 1; step < group; step *= 2)
      for (int i = 0; i < group; i += 2 * step)
        for (int j = 0; j < step; ++j) {
          const double a = row[base + i + j], b = row[base + i + j + step];
          row[base + i + j] = a + b;
          row[base + i + j + step] = a - b;
        }
    for (int i = 0; i < group; ++i) row[base + i] /= std::sqrt(double(group));
  }
}

template<class T>
T* upload(Bump& b, const std::vector<T>& h) {
  if (h.empty()) return nullptr;
  T* p = b.alloc<T>(h.size());
  if (b.base) CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

float value(std::size_t i, unsigned seed) {
  unsigned v = unsigned(i) ^ seed;
  v ^= v >> 16; v *= 0x7feb352du;
  v ^= v >> 15; v *= 0x846ca68bu; v ^= v >> 16;
  return float(int(v & 255) - 128) / 128.f;
}

template<class F>
float mean_ms(cudaStream_t stream, F call) {
  call(); call(); gpu::sync_setup(stream);
  auto start = gpu::Event::create(cudaEventDefault), end = gpu::Event::create(cudaEventDefault);
  start.record(stream);
  for (int i = 0; i < 8; ++i) call();
  end.record(stream); end.sync();
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
  return ms / 8;
}

int code_at(const std::vector<std::uint8_t>& codes, std::size_t i) {
  const int nibble = (codes[i / 2] >> (4 * (i % 2))) & 15;
  return nibble >= 8 ? nibble - 16 : nibble;
}

void run_int4(int m, int n, int k, int group, bool rowwise, cudaStream_t stream) {
  const auto encoding = rowwise ? a16::Encoding::convrot_i4 : a16::Encoding::group_i4;
  std::vector<float> x(std::size_t(m) * k), scales(rowwise ? n : 0);
  std::vector<__half> gs(rowwise ? 0 : std::size_t(n) * (k / group));
  std::vector<std::uint8_t> codes(std::size_t(n) * k / 2);
  std::vector<__nv_bfloat16> bias(n);
  constexpr float gains[] = {1.f, 65536.f, 0.00390625f, 128.f, 32.f};
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < k; ++j) x[std::size_t(i) * k + j] = value(std::size_t(i) * k + j, 37) * gains[i % 5];
  for (std::size_t i = 0; i < codes.size(); ++i) codes[i] = i < 256 ? std::uint8_t(i) : std::uint8_t(int(value(i, 87) * 128.f) + 128);
  for (int j = 0; j < n; ++j) {
    if (rowwise) scales[j] = float(j % 7 + 1) / 13.f;
    else for (int g = 0; g < k / group; ++g)
      gs[std::size_t(g) * n + j] = __float2half_rn(float((g * 5 + j) % 19 + 1) / 128.f);
    bias[j] = __float2bfloat16_rn(value(j, 31));
  }
  auto carve = [&](Bump& b) {
    auto* dx = upload(b, x);
    auto* dy = b.alloc<float>(std::size_t(m) * n);
    auto* dw = upload(b, codes); auto* ds = upload(b, scales); auto* dg = upload(b, gs); auto* db = upload(b, bias);
    return a16::Args{.x=dx,.y=dy,.rows=m,.w={.codes=dw,.scale=ds,.bias=db,.rows=n,.cols=k,
                     .w_scale=dg,.group_size=rowwise?0:group,.hadamard=rowwise?256:0}};
  };
  auto bm = Bump::measure(); (void)carve(bm);
  Arena operands; operands.resize(bm.bytes());
  auto b = Bump::over(operands.at(0), operands.capacity()); const auto a = carve(b);
  auto pm = Bump::measure(); auto shape = a16::prepare_weight(pm,a.w,encoding,stream);
  Arena snapshot; snapshot.resize(pm.bytes());
  auto storage = Bump::over(snapshot.at(0),snapshot.capacity());
  auto w = a16::prepare_weight(storage,a.w,encoding,stream);
  if (m <= 17) {
    gpu::sync_download(stream);
    std::vector<__half> decoded(k);
    CUDA_CHECK(cudaMemcpy(decoded.data(),w.codes,k*sizeof(__half),cudaMemcpyDeviceToHost));
    int exp = 0;
    if (!rowwise) CUDA_CHECK(cudaMemcpy(&exp,w.exponents,sizeof(int),cudaMemcpyDeviceToHost));
    for (int q = 0; q < k; ++q) {
      const double ref = code_at(codes,q) * (rowwise ? 1. : double(float(gs[std::size_t(q/group)*n])));
      check::require(std::ldexp(double(float(decoded[q])),exp)==ref,"INT4 exact code/scale decode");
    }
  }
  const int chunk = m <= 17 ? 5 : m;
  std::uint64_t flags = 0;
  a16::Run run{.x=a.x,.y=a.y,.rows=m,.chunk_rows=chunk,.numerical_impl_flags=&flags};
  auto wm = Bump::measure(); a16::multiply(wm,shape,run,stream);
  Arena ws; ws.resize(wm.bytes());
  auto call = [&] {
    auto scratch = Bump::over(ws.at(0),ws.capacity());
    a16::multiply(scratch,w,run,stream);
    check::require(scratch.bytes() == wm.bytes(),"INT4 scratch parity");
  };
  call(); gpu::sync_download(stream);
  if (m >= 1024) check::require(flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_HMMA,"INT4 large GEMM HMMA");
  run.numerical_impl_flags = nullptr;
  const float ms = mean_ms(stream, call);
  double err = 0, norm = 0, row_max = 0, max_abs = 0;
  const int nr = m <= 17 ? m : 10, nc = m <= 17 ? n : 16;
  for (int r = 0; r < nr; ++r) {
    const int i = m <= 17 ? r : (r * (m / nr) + r) % m;
    std::vector<double> refx(x.begin() + std::size_t(i) * k, x.begin() + std::size_t(i + 1) * k);
    if (rowwise) a16_reference::rotate(refx); else walsh(refx,group);
    double sr = 0, er = 0;
    for (int c = 0; c < nc; ++c) {
      const int j = m <= 17 ? c : (c * (n / nc) + 13) % n;
      double ref = 0;
      for (int q = 0; q < k; ++q) {
        const double scale = rowwise ? scales[j] : float(gs[std::size_t(q / group) * n + j]);
        ref += refx[q] * code_at(codes,std::size_t(j)*k+q) * scale;
      }
      ref += float(bias[j]);
      float got = 0;
      CUDA_CHECK(cudaMemcpy(&got,a.y+std::size_t(i)*n+j,sizeof(got),cudaMemcpyDeviceToHost));
      check::require(std::isfinite(got),"INT4 nonfinite output");
      const double delta = got-ref;
      er += delta*delta; sr += ref*ref;
      max_abs = std::max(max_abs,std::abs(delta));
    }
    err += er; norm += sr;
    row_max = std::max(row_max,std::sqrt(er/std::max(sr,1e-30)));
  }
  const double rel = std::sqrt(err/std::max(norm,1e-30));
  std::printf("INT4 %s G=%d M=%d N=%d K=%d samples=%d rel_l2=%.9g max_row_rel=%.9g max_abs=%.9g ms=%.4f snapshot=%zu scratch=%zu flags=0x%llx\n",
      rowwise?"convrot":"walsh",group,m,n,k,nr*nc,rel,row_max,max_abs,ms,snapshot.capacity(),ws.capacity(),static_cast<unsigned long long>(flags));
  std::fflush(stdout);
  check::require(rel < 0.001 && row_max < 0.003,"INT4 reference mismatch");
  if (m <= 17) {
    nn::Linear lin{.w=a.w,.format=linear::Format::int4,.chunk_rows=chunk};
    auto measure = nn::Ctx::measure();
    lin.forward(measure,nn::Tensor<const float>{nullptr,m,k},nn::Tensor<float>{nullptr,m,n});
    Arena arena; arena.resize(measure.total_bytes());
    auto ctx = nn::Ctx::over(arena.at(0),arena.capacity(),stream);
    std::vector<float> ref(std::size_t(m)*n), got(ref.size());
    CUDA_CHECK(cudaMemcpy(ref.data(),a.y,ref.size()*sizeof(float),cudaMemcpyDeviceToHost));
    lin.forward(ctx,{static_cast<const float*>(a.x),m,k},{a.y,m,n});
    gpu::sync_download(stream);
    CUDA_CHECK(cudaMemcpy(got.data(),a.y,got.size()*sizeof(float),cudaMemcpyDeviceToHost));
    check::require(got==ref && ctx.total_bytes()==measure.total_bytes(),"INT4 frontend parity");
    auto bad = a.w;
    bad.cols -= 1;
    check::require(!check::error_of([&]{auto tmp=Bump::measure();(void)a16::prepare_weight(tmp,bad,encoding,stream);}).empty(),
                  "invalid INT4 shape rejected");
  }
}

}

int main() {
  return check::run("nn_a16_lowbit", [] {
    auto stream = gpu::Stream::create();
    run_int4(13,33,512,256,true,stream);
    for (int g : {64,128,256}) run_int4(13,33,512,g,false,stream);
    run_int4(1024,21504,5376,128,false,stream);
    run_int4(1024,8192,5120,256,true,stream);
  });
}
