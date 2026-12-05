#include "check.h"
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

float value(std::size_t i, unsigned seed) {
  unsigned v=unsigned(i)^seed;
  v^=v>>16; v*=0x7feb352du; v^=v>>15; v*=0x846ca68bu; v^=v>>16;
  return float(int(v&255)-128)/128.f;
}

template<class T> T* upload(Bump& b, const std::vector<T>& h) {
  if (h.empty()) return nullptr;
  auto* p=b.alloc<T>(h.size());
  if(b.base) CUDA_CHECK(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));
  return p;
}

void walsh(std::vector<double>& a, int group) {
  if(!group) return;
  for(std::size_t base=0;base<a.size();base+=group) {
    for(int stride=1;stride<group;stride*=2)
      for(int i=0;i<group;i+=2*stride)
        for(int j=0;j<stride;++j) {
          const double u=a[base+i+j],v=a[base+i+j+stride];
          a[base+i+j]=u+v; a[base+i+j+stride]=u-v;
        }
    for(int i=0;i<group;++i)a[base+i]/=std::sqrt(double(group));
  }
}

double fp4(int q) {
  constexpr double a[]={0.,0.5,1.,1.5,2.,3.,4.,6.};
  return (q&8)?-a[q&7]:a[q&7];
}

double ue4m3(int q) {
  const int e=q/8,m=q%8;
  return e?std::ldexp(1.+m/8.,e-7):m/512.;
}

template<class F> float time_ms(cudaStream_t stream,F call) {
  call();call();gpu::sync_setup(stream);
  auto start=gpu::Event::create(cudaEventDefault),end=gpu::Event::create(cudaEventDefault);
  start.record(stream);
  for(int i=0;i<8;++i)call();
  end.record(stream);end.sync();
  float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));return ms/8;
}

void run_svd(int m,int n,int k,int group,int rank,bool nv,bool smooth,cudaStream_t stream) {
  const int g=nv?16:group,rot=group,blocks=k/g,stride=(n+3)/4*4,ext_rank=3;
  const auto encoding=nv?a16::Encoding::nvfp4:a16::Encoding::group_i4;
  const auto count=std::size_t(n)*k;
  std::vector<std::uint8_t> codes(count/2), scales8(nv?std::size_t(n)*blocks:0);
  std::vector<__half> scales4(nv?0:std::size_t(n)*blocks);
  std::vector<float> x(std::size_t(m)*k), global(nv?1:0,0.0037f);
  std::vector<__nv_bfloat16> s(smooth?k:0),raw(std::size_t(rank)*k),eff(raw.size()),
    up(std::size_t(n)*rank),ext_down(std::size_t(ext_rank)*k),ext_up(std::size_t(n)*ext_rank),bias(n);
  constexpr float gains[]={1.f,65536.f,0.00390625f,128.f,32.f};
  for(int i=0;i<m;++i)for(int q=0;q<k;++q)x[std::size_t(i)*k+q]=value(std::size_t(i)*k+q,13)*gains[i%5];
  for(std::size_t i=0;i<codes.size();++i)codes[i]=std::uint8_t(int(value(i,87)*128)+128);
  for(int j=0;j<n;++j) {
    for(int q=0;q<blocks;++q) {
      const auto at=std::size_t(j)*blocks+q;
      if(nv)scales8[at]=std::uint8_t(16+(j*7+q*3)%104);
      else scales4[at]=__float2half_rn(float((j+5*q)%19+1)/128.f);
    }
    bias[j]=__float2bfloat16_rn(value(j,39));
  }
  for(int q=0;q<int(s.size());++q)s[q]=__float2bfloat16_rn(float(3+q%19)/8.f);
  for(std::size_t i=0;i<raw.size();++i) {
    raw[i]=__float2bfloat16_rn(value(i,67)/4.f);
    eff[i]=__float2bfloat16_rn(float(raw[i])/(smooth?float(s[i%k]):1.f));
  }
  for(std::size_t i=0;i<up.size();++i)up[i]=__float2bfloat16_rn(value(i,91)/2.f);
  for(std::size_t i=0;i<ext_down.size();++i)ext_down[i]=__float2bfloat16_rn(value(i,42)/4.f);
  for(std::size_t i=0;i<ext_up.size();++i)ext_up[i]=__float2bfloat16_rn(value(i,76)/2.f);
  const auto packed_count=std::size_t((blocks+3)/4)*stride*4;
  struct Fixture {
    float *x,*y,*h;
    linear::Weight w;
    const void* scales;
    __nv_bfloat16* raw;
    lora::Factors external;
  };
  auto carve=[&](Bump& b) {
    auto* dx=upload(b,x);auto* dy=b.alloc<float>(std::size_t(m)*n);
    auto* dh=b.alloc<float>(std::size_t(m)*n);
    auto* dw=upload(b,codes);auto* ds=upload(b,global);auto* db=upload(b,bias);
    auto* dg=nv?nullptr:b.alloc<__half>(scales4.size());
    auto* df=nv?b.alloc<std::uint8_t>(packed_count):nullptr;
    const void* disk=nv?static_cast<const void*>(upload(b,scales8)):static_cast<const void*>(upload(b,scales4));
    auto* du=upload(b,up);auto* dr=upload(b,raw);auto* de=b.alloc<__nv_bfloat16>(eff.size());
    auto* sm=upload(b,s);auto* exd=upload(b,ext_down);auto* exu=upload(b,ext_up);
    return Fixture{dx,dy,dh,{.codes=dw,.scale=ds,.bias=db,.rows=n,.cols=k,.w_scale=dg,
                   .lora_up=rank?du:nullptr,.lora_down=rank?de:nullptr,.smooth_scale=sm,.rank=rank,
                   .group_size=g,.block_scale=df,.hadamard=nv?rot:0},disk,dr,{exd,exu,ext_rank,n,0.375f}};
  };
  auto bm=Bump::measure();(void)carve(bm);
  Arena operands;operands.resize(bm.bytes());auto b=Bump::over(operands.at(0),operands.capacity());auto a=carve(b);
  a16::prepare_native_layout(a.w,encoding,a.scales,a.raw,stream);gpu::sync_download(stream);
  std::vector<__nv_bfloat16> got_eff(eff.size());
  if(rank) {
    CUDA_CHECK(cudaMemcpy(got_eff.data(),a.w.lora_down,eff.size()*sizeof(eff[0]),cudaMemcpyDeviceToHost));
    for(std::size_t i=0;i<eff.size();++i)check::require(float(got_eff[i])==float(eff[i]),"SVD fold exact");
  }
  if(nv) {
    std::vector<std::uint8_t> got(packed_count),ref(packed_count,0);
    for(int j=0;j<n;++j)for(int q=0;q<blocks;++q)
      ref[std::size_t(q/4)*stride*4+j*4+q%4]=scales8[std::size_t(j)*blocks+q];
    CUDA_CHECK(cudaMemcpy(got.data(),a.w.block_scale,got.size(),cudaMemcpyDeviceToHost));
    check::require(got==ref,"native FP4 scale pack including padding");
  } else {
    std::vector<__half> got(scales4.size());
    CUDA_CHECK(cudaMemcpy(got.data(),a.w.w_scale,got.size()*sizeof(__half),cudaMemcpyDeviceToHost));
    for(int j=0;j<n;++j)for(int q=0;q<blocks;++q)
      check::require(float(got[std::size_t(q)*n+j])==float(scales4[std::size_t(j)*blocks+q]),"native INT4 scale transpose");
  }
  nn::Linear lin{.w=a.w,.format=nv?linear::Format::nvfp4:linear::Format::int4,
                 .branch=std::span<const lora::Factors>(&a.external,1),.chunk_rows=m<32?5:m};
  auto mc=nn::Ctx::measure();
  auto measure=lin.prepare_f32(mc);
  const auto snapshot_bytes=mc.scratch.bytes();
  measure.forward(mc,{a.x,m,k},{a.y,m,n});
  Arena arena;arena.resize(mc.total_bytes());
  auto ctx=nn::Ctx::over(arena.at(0),arena.capacity(),stream);
  auto prepared=lin.prepare_f32(ctx);
  check::require(prepared.branches.size()==std::size_t((rank>0)+1),"internal/external branch count");
  auto call=[&]{prepared.forward(ctx,{a.x,m,k},{a.y,m,n});};
  const float ms=time_ms(stream,call);
  check::require(ctx.total_bytes()==mc.total_bytes(),"SVD scratch parity");
  const int nr=m<=17?m:10,nc=n<=33?n:16;
  double er=0,sr=0,row_max=0;
  for(int r=0;r<nr;++r) {
    const int i=m<=17?r:(r*(m/nr)+r)%m;
    std::vector<double> xr(k),mid(rank,0.),ext_mid(ext_rank,0.);
    for(int q=0;q<k;++q) {
      const double v=x[std::size_t(i)*k+q];
      xr[q]=v/(smooth?float(s[q]):1.f);
      for(int h=0;h<rank;++h)mid[h]+=v*float(eff[std::size_t(h)*k+q]);
      for(int h=0;h<ext_rank;++h)ext_mid[h]+=v*float(ext_down[std::size_t(h)*k+q]);
    }
    walsh(xr,rot);
    double re=0,rs=0;
    for(int c=0;c<nc;++c) {
      const int j=n<=33?c:(c*(n/nc)+13)%n;
      double ref=0,lo=0,ext=0;
      for(int q=0;q<k;++q) {
        const auto at=std::size_t(j)*k+q;
        const int nib=(codes[at/2]>>(4*(at%2)))&15;
        const auto si=std::size_t(j)*blocks+q/g;
        ref+=xr[q]*(nv?fp4(nib)*ue4m3(scales8[si]):(nib>=8?nib-16:nib)*double(float(scales4[si])));
      }
      for(int h=0;h<rank;++h)lo+=mid[h]*float(up[std::size_t(j)*rank+h]);
      for(int h=0;h<ext_rank;++h)ext+=ext_mid[h]*float(ext_up[std::size_t(j)*ext_rank+h]);
      ref=ref*(nv?global[0]:1.)+lo+0.375*ext+float(bias[j]);
      float got=0;CUDA_CHECK(cudaMemcpy(&got,a.y+std::size_t(i)*n+j,sizeof(got),cudaMemcpyDeviceToHost));
      check::require(std::isfinite(got),"finite SVD output");
      re+=(got-ref)*(got-ref);rs+=ref*ref;
    }
    er+=re;sr+=rs;row_max=std::max(row_max,std::sqrt(re/std::max(rs,1e-30)));
  }
  const double rel=std::sqrt(er/std::max(sr,1e-30));
  std::printf("SVD %s H=%d rank=%d smooth=%d M=%d N=%d K=%d samples=%d rel_l2=%.9g max_row_rel=%.9g ms=%.4f snapshot=%zu total=%zu\n",
              nv?"NVFP4":"INT4",rot,rank,smooth,m,n,k,nr*nc,rel,row_max,ms,snapshot_bytes,arena.capacity());
  std::fflush(stdout);
  check::require(rel<0.0015&&row_max<0.004,"SVD FP64 reference mismatch");
  if(m<=17) {
    std::vector<float> y(std::size_t(m)*n),again(y.size()),gate(y.size(),10.f);
    CUDA_CHECK(cudaMemcpy(y.data(),a.y,y.size()*sizeof(float),cudaMemcpyDeviceToHost));
    auto mc2=nn::Ctx::measure();lin.add_to(mc2,{a.x,m,k},{.h={a.h,m,n}});
    Arena gmem;gmem.resize(mc2.total_bytes());
    auto gc=nn::Ctx::over(gmem.at(0),gmem.capacity(),stream);
    CUDA_CHECK(cudaMemcpy(a.h,gate.data(),gate.size()*sizeof(float),cudaMemcpyHostToDevice));
    lin.add_to(gc,{a.x,m,k},{.h={a.h,m,n}});gpu::sync_download(stream);
    CUDA_CHECK(cudaMemcpy(again.data(),a.h,again.size()*sizeof(float),cudaMemcpyDeviceToHost));
    for(std::size_t i=0;i<y.size();++i)check::require(std::abs(again[i]-(10.f+y[i]))<=1e-5f*std::max(1.f,std::abs(y[i])),"SVD gated residual");
    check::require(gc.total_bytes()==mc2.total_bytes(),"SVD gate measure parity");
    // Destroy original sources; prepared snapshots must be immutable.
    CUDA_CHECK(cudaMemsetAsync(a.w.codes,0,codes.size(),stream));
    if(smooth)CUDA_CHECK(cudaMemsetAsync(const_cast<__nv_bfloat16*>(a.w.smooth_scale),0,s.size()*sizeof(s[0]),stream));
    if(rank)CUDA_CHECK(cudaMemsetAsync(const_cast<__nv_bfloat16*>(a.w.lora_down),0,eff.size()*sizeof(eff[0]),stream));
    call();gpu::sync_download(stream);
    CUDA_CHECK(cudaMemcpy(again.data(),a.y,again.size()*sizeof(float),cudaMemcpyDeviceToHost));
    check::require(y==again,"SVD snapshot survives source changes");
    if(rank) {
      auto bad=lin;bad.w.lora_up=nullptr;
      auto temp=nn::Ctx::over(gmem.at(0),gmem.capacity(),stream);
      check::require(!check::error_of([&]{(void)bad.prepare_f32(temp);}).empty(),"missing SVD factor rejected");
      check::require(!check::error_of([&]{auto shape=Bump::measure();(void)a16::prepare_weight(shape,a.w,encoding,stream);}).empty(),"low-level API must not silently discard SVD");
    }
    if(smooth) {
      lin.forward(gc,{a.x,m,k},{a.y,m,n});gpu::sync_download(stream);
      CUDA_CHECK(cudaMemcpy(again.data(),a.y,again.size()*sizeof(float),cudaMemcpyDeviceToHost));
      for(float v:again)check::require(std::isnan(v),"invalid smooth must propagate NaN");
    }
    std::printf("SVD layout/fold/gate/snapshot/validation PASS\n");
  }
}

}

int main() {
  return check::run("nn_a16_svd",[]{
    auto stream=gpu::Stream::create();
    run_svd(13,33,512,128,64,false,true,stream);
    run_svd(13,33,528,16,32,true,true,stream);
    run_svd(13,33,528,0,32,true,false,stream);
    run_svd(13,33,512,256,0,false,true,stream);
    run_svd(1024,21504,5376,128,64,false,true,stream);
    run_svd(1024,5376,7168,16,32,true,true,stream);
  });
}
