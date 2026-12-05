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

double fp4(unsigned q) {
  constexpr double mag[]={0.,0.5,1.,1.5,2.,3.,4.,6.};
  return (q & 8) ? -mag[q & 7] : mag[q & 7];
}

double ue4m3(unsigned q) {
  q &= 127;
  if (q == 127) return std::numeric_limits<double>::quiet_NaN();
  const unsigned exp=q/8, mant=q%8;
  return exp ? std::ldexp(1.+mant/8.,int(exp)-7) : mant/512.;
}

double fp8(unsigned q, bool e5m2) {
  const int mant_bits=e5m2?2:3, bias=e5m2?15:7, mant_mask=(1<<mant_bits)-1;
  const int mag=q&127, exp=mag>>mant_bits, mant=mag&mant_mask;
  if ((!e5m2&&mag==127)||(e5m2&&exp==31))
    return std::numeric_limits<double>::quiet_NaN();
  const double frac=double(mant)/(1<<mant_bits);
  const double val=exp?std::ldexp(1.+frac,exp-bias):std::ldexp(frac,1-bias);
  return q&128?-val:val;
}

int code_at(const std::vector<std::uint8_t>& codes, std::size_t i) {
  const int nibble = (codes[i / 2] >> (4 * (i % 2))) & 15;
  return nibble >= 8 ? nibble - 16 : nibble;
}

void run_packed(int m, int n, int k, int group, a16::Encoding encoding, cudaStream_t stream, bool scaled_fp8 = true) {
  const bool rowwise = encoding == a16::Encoding::convrot_i4, nv = encoding == a16::Encoding::nvfp4;
  const bool e5m2=encoding==a16::Encoding::fp8_e5m2, is_fp8=e5m2||encoding==a16::Encoding::fp8_e4m3;
  const bool grouped=encoding==a16::Encoding::group_i4;
  std::vector<float> x(std::size_t(m) * k), scales(rowwise || (is_fp8 && scaled_fp8) ? n : (nv ? 1 : 0));
  std::vector<__half> gs(grouped ? std::size_t(n) * (k / group) : 0);
  const int sf_stride = (n+3)/4*4;
  std::vector<std::uint8_t> blocks(nv ? std::size_t((k+63)/64)*sf_stride*4 : 0,127);
  const auto sf_index = [&](int row,int block){return std::size_t(block/4)*sf_stride*4+row*4+block%4;};
  if (nv) scales[0]=0.0037f;
  std::vector<std::uint8_t> codes(std::size_t(n) * k / (is_fp8?1:2));
  std::vector<__nv_bfloat16> bias(n);
  constexpr float gains[] = {1.f, 65536.f, 0.00390625f, 128.f, 32.f};
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < k; ++j) x[std::size_t(i) * k + j] = value(std::size_t(i) * k + j, 37) * gains[i % 5];
  for (std::size_t i = 0; i < codes.size(); ++i) codes[i] = i < 256 ? std::uint8_t(i) : std::uint8_t(int(value(i, 87) * 128.f) + 128);
  if (is_fp8) for(auto& c:codes) if(!std::isfinite(fp8(c,e5m2))) c &= 0x7b;
  for (int j = 0; j < n; ++j) {
    if (rowwise || (is_fp8&&scaled_fp8)) scales[j] = float(j % 7 + 1) / 13.f;
    else if (nv) {
      for (int g=0;g<k/16;++g) blocks[sf_index(j,g)]=std::uint8_t((j*7+g*13)%127);
    } else if(grouped) for (int g = 0; g < k / group; ++g)
      gs[std::size_t(g) * n + j] = __float2half_rn(float((g * 5 + j) % 19 + 1) / 128.f);
    bias[j] = __float2bfloat16_rn(value(j, 31));
  }
  const auto raw = [&](int j,int q) {
    const auto i=std::size_t(j)*k+q;
    if (is_fp8) return fp8(codes[i],e5m2);
    if (nv) return fp4((codes[i/2]>>(4*(i%2)))&15)*ue4m3(blocks[sf_index(j,q/16)]);
    return code_at(codes,i)*(rowwise?1.:double(float(gs[std::size_t(q/group)*n+j])));
  };
  auto carve = [&](Bump& b) {
    auto* dx = upload(b, x);
    auto* dy = b.alloc<float>(std::size_t(m) * n);
    auto* dw = upload(b, codes); auto* ds = upload(b, scales); auto* dg = upload(b, gs); auto* db = upload(b, bias); auto* dsf=upload(b,blocks);
    return a16::Args{.x=dx,.y=dy,.rows=m,.w={.codes=dw,.scale=ds,.bias=db,.rows=n,.cols=k,
                     .w_scale=dg,.group_size=nv?16:(grouped?group:0),.block_scale=dsf,.hadamard=rowwise?256:(nv?group:0)}};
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
      const double ref = raw(0,q);
      check::require(std::ldexp(double(float(decoded[q])),exp)==ref,"packed exact code/scale decode");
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
    check::require(scratch.bytes() == wm.bytes(),"packed scratch parity");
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
    if (rowwise) a16_reference::rotate(refx); else if (group) walsh(refx,group);
    double sr = 0, er = 0;
    for (int c = 0; c < nc; ++c) {
      const int j = m <= 17 ? c : (c * (n / nc) + 13) % n;
      double ref = 0;
      for (int q = 0; q < k; ++q) ref += refx[q]*raw(j,q);
      if (!scales.empty()) ref *= scales[nv?0:j];
      ref += float(bias[j]);
      float got = 0;
      CUDA_CHECK(cudaMemcpy(&got,a.y+std::size_t(i)*n+j,sizeof(got),cudaMemcpyDeviceToHost));
      check::require(std::isfinite(got),"packed nonfinite output");
      const double delta = got-ref;
      er += delta*delta; sr += ref*ref;
      max_abs = std::max(max_abs,std::abs(delta));
    }
    err += er; norm += sr;
    row_max = std::max(row_max,std::sqrt(er/std::max(sr,1e-30)));
  }
  const double rel = std::sqrt(err/std::max(norm,1e-30));
  std::printf("%s G=%d M=%d N=%d K=%d samples=%d rel_l2=%.9g max_row_rel=%.9g max_abs=%.9g ms=%.4f snapshot=%zu scratch=%zu flags=0x%llx\n",
      nv?"NVFP4":(is_fp8?(e5m2?"FP8-E5M2":"FP8-E4M3FN"):(rowwise?"INT4-convrot":"INT4-walsh")),group,m,n,k,nr*nc,rel,row_max,max_abs,ms,snapshot.capacity(),ws.capacity(),static_cast<unsigned long long>(flags));
  std::fflush(stdout);
  check::require(rel < 0.001 && row_max < 0.003,"packed reference mismatch");
  if (m <= 17) {
    nn::Linear lin{.w=a.w,.format=nv?linear::Format::nvfp4:linear::Format::int4,.chunk_rows=chunk};
    auto measure = nn::Ctx::measure();
    auto oneshot=[&](nn::Ctx& ctx) {
      if (is_fp8) {
        auto scope=ctx.scope();
        auto args=a;
        args.w_type=e5m2?CUDA_R_8F_E5M2:CUDA_R_8F_E4M3;
        args.chunk_rows=chunk;
        linear::a16::multiply(ctx.scratch,args,ctx.stream);
      } else lin.forward(ctx,{static_cast<const float*>(a.x),m,k},{a.y,m,n});
    };
    oneshot(measure);
    Arena arena; arena.resize(measure.total_bytes());
    auto ctx = nn::Ctx::over(arena.at(0),arena.capacity(),stream);
    std::vector<float> ref(std::size_t(m)*n), got(ref.size());
    CUDA_CHECK(cudaMemcpy(ref.data(),a.y,ref.size()*sizeof(float),cudaMemcpyDeviceToHost));
    oneshot(ctx);
    gpu::sync_download(stream);
    CUDA_CHECK(cudaMemcpy(got.data(),a.y,got.size()*sizeof(float),cudaMemcpyDeviceToHost));
    check::require(got==ref && ctx.total_bytes()==measure.total_bytes(),"packed frontend parity");
    auto bad = a.w;
    if (is_fp8) bad.hadamard=16;
    else bad.cols -= 1;
    check::require(!check::error_of([&]{auto tmp=Bump::measure();(void)a16::prepare_weight(tmp,bad,encoding,stream);}).empty(),
                  "invalid packed shape rejected");
  }
}

void test_fp4_codes(cudaStream_t stream) {
  constexpr int n=129,k=16,m=16,stride=132;
  std::vector<std::uint8_t> codes(n*k/2),scales(stride*4,127);
  std::vector<float> x(m*k,0.f),global{0x1p20f};
  for (int i=0;i<m;++i)x[i*k+i]=1.f;
  for (int j=0;j<n;++j) {
    for (int q=0;q<k;q+=2)codes[j*k/2+q/2]=std::uint8_t(q|((q+1)<<4));
    scales[j*4]=std::uint8_t(j==128?126:j);
  }
  Arena operands; operands.resize(1u<<20);
  auto b=Bump::over(operands.at(0),operands.capacity());
  auto* dx=upload(b,x);auto* dy=b.alloc<float>(m*n);
  auto* dw=upload(b,codes);auto* ds=upload(b,scales);auto* dg=upload(b,global);
  linear::Weight w{.codes=dw,.scale=dg,.rows=n,.cols=k,.group_size=16,.block_scale=ds};
  auto measure=Bump::measure();auto shape=a16::prepare_weight(measure,w,a16::Encoding::nvfp4,stream);
  a16::Run run{.x=dx,.y=dy,.rows=m,.chunk_rows=7};
  a16::multiply(measure,shape,run,stream);
  Arena scratch;scratch.resize(measure.bytes());auto ws=Bump::over(scratch.at(0),scratch.capacity());
  auto prepared=a16::prepare_weight(ws,w,a16::Encoding::nvfp4,stream);
  a16::multiply(ws,prepared,run,stream);gpu::sync_download(stream);
  std::vector<float> y(m*n);CUDA_CHECK(cudaMemcpy(y.data(),dy,y.size()*sizeof(float),cudaMemcpyDeviceToHost));
  for(int i=0;i<m;++i)for(int j=0;j<n;++j) {
    const double ref=fp4(i)*ue4m3(scales[j*4])*global[0];
    if(j==127)check::require(std::isnan(y[i*n+j]),"NVFP4 invalid scale propagates");
    else check::require(y[i*n+j]==ref,"NVFP4 all-code identity");
  }
  std::printf("NVFP4 all E2M1 x UE4M3 pairs=%d PASS; invalid scale column isolated; K16 padded tail\n",127*16);
}

void test_fp8_codes(bool e5m2,cudaStream_t stream) {
  constexpr int n=256,k=16,m=16;
  std::vector<std::uint8_t> codes(n*k);
  std::vector<float> x(m*k,0.f),scale(n);
  for(int i=0;i<m;++i)x[i*k+i]=1.f;
  for(int j=0;j<n;++j) {
    scale[j]=j%2?0x1p-20f:0x1p20f;
    for(int q=0;q<k;++q)codes[j*k+q]=std::uint8_t(j);
  }
  Arena operands;operands.resize(1u<<20);
  auto b=Bump::over(operands.at(0),operands.capacity());
  auto* dx=upload(b,x);auto* dy=b.alloc<float>(m*n);
  auto* dw=upload(b,codes);auto* ds=upload(b,scale);
  a16::Args a{.x=dx,.y=dy,.rows=m,.w={.codes=dw,.scale=ds,.rows=n,.cols=k},
              .w_type=e5m2?CUDA_R_8F_E5M2:CUDA_R_8F_E4M3,.chunk_rows=7};
  auto measure=Bump::measure();a16::multiply(measure,a,stream);
  Arena scratch;scratch.resize(measure.bytes());auto ws=Bump::over(scratch.at(0),scratch.capacity());
  a16::multiply(ws,a,stream);gpu::sync_download(stream);
  std::vector<float> y(m*n);
  CUDA_CHECK(cudaMemcpy(y.data(),dy,y.size()*sizeof(float),cudaMemcpyDeviceToHost));
  int finite=0,nonfinite=0;
  for(int j=0;j<n;++j) {
    const double ref=fp8(j,e5m2)*scale[j];
    for(int i=0;i<m;++i) {
      if(std::isfinite(ref))check::require(y[i*n+j]==ref,"FP8 finite code identity");
      else check::require(std::isnan(y[i*n+j]),"FP8 nonfinite isolated");
    }
    if(std::isfinite(ref))++finite;else ++nonfinite;
  }
  std::printf("FP8 %s all codes=%d finite=%d nonfinite=%d exact output cells=%d PASS\n",
       e5m2?"E5M2":"E4M3FN",n,finite,nonfinite,finite*m);
}

}

int main() {
  return check::run("nn_a16_lowbit", [] {
    auto stream = gpu::Stream::create();
    run_packed(13,33,512,256,a16::Encoding::convrot_i4,stream);
    for (int g : {64,128,256}) run_packed(13,33,512,g,a16::Encoding::group_i4,stream);
    run_packed(1024,21504,5376,128,a16::Encoding::group_i4,stream);
    run_packed(1024,8192,5120,256,a16::Encoding::convrot_i4,stream);
    test_fp4_codes(stream);
    run_packed(13,33,528,0,a16::Encoding::nvfp4,stream);
    run_packed(13,33,528,16,a16::Encoding::nvfp4,stream);
    run_packed(1024,21504,5376,16,a16::Encoding::nvfp4,stream);
    test_fp8_codes(false,stream);
    test_fp8_codes(true,stream);
    run_packed(13,33,512,0,a16::Encoding::fp8_e4m3,stream,false);
    run_packed(13,33,512,0,a16::Encoding::fp8_e5m2,stream);
    run_packed(1024,21504,5376,0,a16::Encoding::fp8_e4m3,stream);
    run_packed(1024,5376,7168,0,a16::Encoding::fp8_e5m2,stream);
  });
}
