#include "check.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/cuda_raii.h"
#include "kernels/attn/volta.h"
#include "kernels/attn/volta_prepare.h"
#include "kernels/norm/f32.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace h3;
namespace va=attn::volta;

namespace {

float val(std::size_t i,unsigned seed) {
  unsigned v=unsigned(i)^seed;
  v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;v^=v>>16;
  return float(int(v%4093)-2046)/1024.f;
}

template<class T>
void upload(T* dst,const std::vector<T>& src) {
  if(!src.empty())CUDA_CHECK(cudaMemcpy(dst,src.data(),src.size()*sizeof(T),cudaMemcpyHostToDevice));
}
template<class T>
std::vector<T> download(const T* src,std::size_t n) {
  std::vector<T> out(n);
  CUDA_CHECK(cudaMemcpy(out.data(),src,n*sizeof(T),cudaMemcpyDeviceToHost));
  return out;
}
template<class Fn>
float time_ms(cudaStream_t s,Fn fn) {
  fn();fn();gpu::sync_setup(s);
  auto a=gpu::Event::create(cudaEventDefault),b=gpu::Event::create(cudaEventDefault);
  a.record(s);for(int i=0;i<3;++i)fn();b.record(s);b.sync();
  float t=0;CUDA_CHECK(cudaEventElapsedTime(&t,a,b));return t/3;
}

void norm_test(int rows,int cols,bool center,int mode,cudaStream_t stream) {
  const bool ranged=mode==1,modulated=mode!=0,weighted=mode!=2;
  const std::size_t n=std::size_t(rows)*cols;
  std::vector<float> x(n),shift(3*cols),scale(3*cols);
  std::vector<__nv_bfloat16> w(cols);
  const float gains[]={0.f,1e-20f,1e20f,1e30f,1.f};
  for(int r=0;r<rows;++r)for(int c=0;c<cols;++c)
    x[std::size_t(r)*cols+c]=(r%7==6?1.f:val(std::size_t(r)*cols+c,9))*gains[r%5];
  for(int c=0;c<cols;++c)w[c]=__float2bfloat16_rn(.75f+.2f*val(c,2));
  for(std::size_t i=0;i<shift.size();++i){shift[i]=.1f*val(i,17);scale[i]=.2f*val(i,25);}
  const std::vector<norm::Range> ranges={{1,rows/2+1,1},{rows/2+1,rows+1,2}};
  auto carve=[&](Bump& b) {
    return norm::F32Args{.x=b.alloc<float>(n),.out=b.alloc<float>(n),.rows=rows,.cols=cols,
      .weight=weighted?b.alloc<__nv_bfloat16>(cols):nullptr,.eps=1e-6f,
      .shift=modulated?b.alloc<float>(shift.size()):nullptr,.scale=modulated?b.alloc<float>(scale.size()):nullptr,
      .ranges=ranged?b.alloc<norm::Range>(ranges.size()):nullptr,.count=ranged?2:0,.stride=ranged?cols:0,
      .mods=ranged?3:0,.row_begin=ranged?1:0,.center_mean=center};
  };
  auto bm=Bump::measure();carve(bm);Arena mem;mem.resize(bm.bytes());
  auto b=Bump::over(mem.at(0),mem.capacity());const auto a=carve(b);
  upload(const_cast<float*>(a.x),x);
  if(weighted)upload(const_cast<__nv_bfloat16*>(a.weight),w);
  if(modulated){upload(const_cast<float*>(a.shift),shift);upload(const_cast<float*>(a.scale),scale);}
  if(ranged)upload(const_cast<norm::Range*>(a.ranges),ranges);
  const float ms=time_ms(stream,[&]{norm::normalize(a,stream);});
  double abs=0.,err=0.,ref=0.;std::size_t cells=0;
  const int count=rows<200?rows:7;
  for(int t=0;t<count;++t) {
    const int r=rows<200?t:(t==6?rows-1:t);
    const auto* xr=x.data()+std::size_t(r)*cols;
    double mean=0,ss=0;
    if(center){for(int c=0;c<cols;++c)mean+=xr[c];mean/=cols;}
    for(int c=0;c<cols;++c){const double z=xr[c]-mean;ss+=z*z;}
    const double inv=1/std::sqrt(ss/cols+a.eps);
    const int mod=ranged?(r<rows/2?1:2):0;
    const auto got=download(a.out+std::size_t(r)*cols,cols);
    for(int c=0;c<cols;++c) {
      double y=(xr[c]-mean)*inv*(weighted?float(w[c]):1.f);
      if(modulated)y=y*(1+double(scale[mod*cols+c]))+shift[mod*cols+c];
      const double e=got[c]-y;
      check::require(std::isfinite(e),"nonfinite FP32 norm");
      abs=std::max(abs,std::abs(e));err+=e*e;ref+=y*y;++cells;
    }
  }
  const double rel=std::sqrt(err/std::max(ref,1e-30));
  std::printf("norm rows=%d cols=%d center=%d mode=%d cells=%zu ms=%.4f rel=%.9g abs=%.9g arena=%zu\n",
              rows,cols,center,mode,cells,ms,rel,abs,mem.capacity());
  check::require(rel<1e-5&&abs<1e-4,"FP32 norm reference mismatch");
  auto bad=a;bad.out=const_cast<float*>(a.x);
  check::require(!check::error_of([&]{norm::validate(bad,true);}).empty(),"norm alias");
  bad=a;bad.eps=0;
  check::require(!check::error_of([&]{norm::validate(bad,false);}).empty(),"norm epsilon");
  if(ranged&&rows<200) {
    bad=a;bad.ranges=nullptr;
    norm::validate(bad,false);
    check::require(!check::error_of([&]{norm::validate(bad,true);}).empty(),"missing ranges");
    auto invalid=ranges;invalid[0].mod=3;
    upload(const_cast<norm::Range*>(a.ranges),invalid);
    norm::normalize(a,stream);gpu::sync_download(stream);
    const auto invalid_out=download(a.out,cols);
    for(float y:invalid_out)check::require(std::isnan(y),"invalid modulation index not isolated");
  }
}

std::vector<double> qk_ref(const float* src,const std::vector<__nv_bfloat16>& w,
                           const __nv_bfloat16* rope,int pairs,int d,float eps) {
  double ss=0;for(int c=0;c<d;++c)ss+=double(src[c])*src[c];
  const double inv=1/std::sqrt(ss/d+eps);
  std::vector<double> y(d);
  for(int c=0;c<d;++c)y[c]=double(src[c])*inv*float(w[c]);
  for(int c=0;c<pairs;++c) {
    const double a=y[c],b=y[c+pairs];const auto* m=rope+c*4;
    y[c]=float(m[0])*a+float(m[1])*b;y[c+pairs]=float(m[2])*a+float(m[3])*b;
  }
  return y;
}

void prepare_test(int rows,int heads,int kv,int d,int pairs,bool wide,cudaStream_t stream) {
  const int width=(heads+2*kv)*d;
  const std::size_t qn=std::size_t(rows)*heads*d,kn=std::size_t(rows)*kv*d;
  std::vector<float> qkv(std::size_t(rows)*width),peak(kv,0.f);
  std::vector<__nv_bfloat16> qw(d),kw(d),rope(std::size_t(rows)*pairs*4);
  for(int c=0;c<d;++c){qw[c]=__float2bfloat16_rn(.9f+.2f*val(c,1));kw[c]=__float2bfloat16_rn(.7f+.2f*val(c,2));}
  for(int r=0;r<rows;++r) {
    const float gain=wide?(r%4==0?0.f:r%4==1?1e30f:r%4==2?1e-20f:1.f):1.f;
    for(int c=0;c<(heads+kv)*d;++c)qkv[std::size_t(r)*width+c]=gain*val(std::size_t(r)*width+c,11);
    for(int h=0;h<kv;++h)for(int c=0;c<d;++c) {
      const std::size_t i=std::size_t(r)*width+(heads+kv+h)*d+c;
      const float gains[]={0.f,1e-18f,1e18f,1.f};
      const float v=(wide?gains[h%4]:1.f)*val(i,73);qkv[i]=v;peak[h]=std::max(peak[h],std::abs(v));
    }
    for(int j=0;j<pairs;++j) {
      const double angle=.07*r+.03*j;
      auto* m=rope.data()+(std::size_t(r)*pairs+j)*4;
      m[0]=m[3]=__float2bfloat16_rn(float(std::cos(angle)));
      m[2]=__float2bfloat16_rn(float(std::sin(angle)));m[1]=__float2bfloat16_rn(-float(m[2]));
    }
  }
  auto carve=[&](Bump& b) {
    return va::Prepare{.qkv=b.alloc<float>(qkv.size()),.q=b.alloc<__half>(qn),.k=b.alloc<__half>(kn),.v=b.alloc<__half>(kn),
      .v_peak=b.alloc<float>(kv),.q_norm=b.alloc<__nv_bfloat16>(d),.k_norm=b.alloc<__nv_bfloat16>(d),
      .rope=pairs?b.alloc<__nv_bfloat16>(rope.size()):nullptr,.rows=rows,.heads=heads,.kv_heads=kv,.dim=d,.rope_pairs=pairs};
  };
  auto bm=Bump::measure();carve(bm);Arena mem;mem.resize(bm.bytes());
  auto b=Bump::over(mem.at(0),mem.capacity());const auto a=carve(b);
  upload(const_cast<float*>(a.qkv),qkv);upload(const_cast<__nv_bfloat16*>(a.q_norm),qw);
  upload(const_cast<__nv_bfloat16*>(a.k_norm),kw);upload(const_cast<__nv_bfloat16*>(a.rope),rope);
  const float ms=time_ms(stream,[&]{va::prepare(a,stream);});
  check::require(download(a.v_peak,kv)==peak,"incorrect V peak");
  double qk_abs=0,v_rel=0.;std::size_t cells=0;
  const bool all=rows<200;
  for(int t=0;t<(all?rows:3);++t) {
    const int r=all?t:(t==0?0:t==1?rows/2:rows-1);
    for(int h=0;h<heads+kv;++h) {
      if(!all&&h!=0&&h!=heads-1&&h!=heads&&h!=heads+kv-1)continue;
      const bool query=h<heads;const int j=query?h:h-heads;
      const float* src=qkv.data()+std::size_t(r)*width+h*d;
      const auto ref=qk_ref(src,query?qw:kw,pairs?rope.data()+std::size_t(r)*pairs*4:nullptr,pairs,d,a.eps);
      const auto got=download((query?a.q:a.k)+(std::size_t(r)*(query?heads:kv)+j)*d,d);
      for(int c=0;c<d;++c){check::require(std::isfinite(float(got[c])),"QK nonfinite");qk_abs=std::max(qk_abs,std::abs(float(got[c])-ref[c]));++cells;}
      if(!query) {
        const auto v=download(a.v+(std::size_t(r)*kv+j)*d,d);
        const double s=peak[j]>0?std::max(double(peak[j])/32768.,double(FLT_MIN)):1.;
        for(int c=0;c<d;++c) {
          const double target=qkv[std::size_t(r)*width+(heads+kv+j)*d+c];
          const double delta=double(float(v[c]))*s-target;
          check::require(std::isfinite(delta),"packed V nonfinite");
          v_rel=std::max(v_rel,std::abs(delta)/std::max(double(peak[j]),1e-38));
        }
      }
    }
  }
  std::printf("prepare rows=%d H/KV=%d/%d D=%d pairs=%d wide=%d cells=%zu ms=%.4f qk_abs=%.9g v_peak_rel=%.9g arena=%zu\n",
              rows,heads,kv,d,pairs,wide,cells,ms,qk_abs,v_rel,mem.capacity());
  check::require(qk_abs<.003&&v_rel<.001,"QKV prep FP64 mismatch");
  auto bad=a;bad.rope_pairs=d;check::require(!check::error_of([&]{va::validate(bad,false);}).empty(),"invalid RoPE pairs");
  bad=a;bad.v=bad.k;check::require(!check::error_of([&]{va::validate(bad,true);}).empty(),"overlap QKV storage");
  if(!all)return;
  Arena om;om.resize(qn*4);
  auto* out=reinterpret_cast<float*>(om.at(0));
  va::Args args{.q={a.q,heads*d,d},.k={a.k,kv*d,d},.v={a.v,kv*d,d},.out={out,heads*d,d},
                .queries=rows,.keys=rows,.heads=heads,.kv_heads=kv,.dim=d,.scale=1/std::sqrt(float(d))};
  va::attend(args,stream);va::restore_values(out,a.v_peak,rows,heads,kv,d,stream);gpu::sync_download(stream);
  const auto got=download(out,qn);
  double max_rel=0;
  std::vector<std::vector<double>> qs,ks;
  for(int r=0;r<rows;++r) {
    const auto* rot=pairs?rope.data()+std::size_t(r)*pairs*4:nullptr;
    for(int h=0;h<heads;++h)qs.push_back(qk_ref(qkv.data()+std::size_t(r)*width+h*d,qw,rot,pairs,d,a.eps));
    for(int h=0;h<kv;++h)ks.push_back(qk_ref(qkv.data()+std::size_t(r)*width+(heads+h)*d,kw,rot,pairs,d,a.eps));
  }
  for(int r=0;r<rows;++r)for(int h=0;h<heads;++h) {
    const int kh=h/(heads/kv);std::vector<double> scores(rows),ref(d);
    double mx=-INFINITY,sum=0;
    const auto& q=qs[r*heads+h];
    for(int j=0;j<rows;++j) {
      const auto& k=ks[j*kv+kh];double dot=0;for(int c=0;c<d;++c)dot+=q[c]*k[c];
      scores[j]=dot*args.scale;mx=std::max(mx,scores[j]);
    }
    for(int j=0;j<rows;++j) {
      const double w=std::exp(scores[j]-mx);sum+=w;
      for(int c=0;c<d;++c)ref[c]+=w*qkv[std::size_t(j)*width+(heads+kv+kh)*d+c];
    }
    for(int c=0;c<d;++c) {
      const double delta=got[(std::size_t(r)*heads+h)*d+c]-ref[c]/sum;
      check::require(std::isfinite(delta),"restored FP32 attention nonfinite");
      max_rel=std::max(max_rel,std::abs(delta)/std::max(double(peak[kh]),1e-38));
    }
  }
  std::printf("restore attention D=%d wide=%d max_error_over_peak=%.9g\n",d,wide,max_rel);
  check::require(max_rel<.003,"restored attention reference mismatch");
}

void padding_test(cudaStream_t stream) {
  constexpr int rows=4,heads=2,kv=1,d=64,width=(heads+2*kv)*d;
  std::vector<float> x(rows*width,1.f);
  for(int r=2;r<rows;++r)
    for(int c=heads*d;c<width;++c)x[r*width+c]=c<(heads+kv)*d?NAN:1e30f;
  for(int c=0;c<heads*d;++c)x[3*width+c]=NAN;
  auto carve=[&](Bump& b){
    return va::Prepare{.qkv=b.alloc<float>(x.size()),.q=b.alloc<__half>(rows*heads*d),
      .k=b.alloc<__half>(rows*kv*d),.v=b.alloc<__half>(rows*kv*d),.v_peak=b.alloc<float>(kv),
      .rows=rows,.heads=heads,.kv_heads=kv,.dim=d,.valid_queries=3,.valid_keys=2};
  };
  auto bm=Bump::measure();carve(bm);Arena mem;mem.resize(bm.bytes());
  auto b=Bump::over(mem.at(0),mem.capacity());const auto a=carve(b);
  upload(const_cast<float*>(a.qkv),x);va::prepare(a,stream);gpu::sync_download(stream);
  check::require(download(a.v_peak,kv)[0]==1.f,"padding contaminated V scale");
  const auto q=download(a.q,rows*heads*d),k=download(a.k,rows*kv*d),v=download(a.v,rows*kv*d);
  for(int i=0;i<rows*heads*d;++i)
    check::require(i<3*heads*d?std::abs(float(q[i])-1.f)<.001f:float(q[i])==0.f,"invalid padded Q");
  for(int i=0;i<rows*kv*d;++i) {
    check::require(i<2*kv*d?std::abs(float(k[i])-1.f)<.001f:float(k[i])==0.f,"invalid padded K");
    check::require(float(v[i])==(i<2*kv*d?32768.f:0.f),"invalid padded V");
  }
  std::puts("prepare independent valid lengths: NaN/1e30 padding isolated PASS");
}

}

int main(){return check::run("kernels_volta_prepare",[]{
  auto stream=gpu::Stream::create();
  int dev=0,major=0,minor=0;CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev));
  if(major!=7||minor!=0)throw check::Skip{"SM70 required"};
  norm_test(17,133,false,0,stream);
  norm_test(17,5376,false,1,stream);
  norm_test(17,137,true,1,stream);
  norm_test(17,137,true,2,stream);
  norm_test(4096,5376,false,1,stream);
  prepare_test(19,8,4,64,0,true,stream);
  prepare_test(23,4,4,72,18,true,stream);
  prepare_test(67,8,4,128,48,true,stream);
  prepare_test(4096,56,56,128,48,false,stream);
  padding_test(stream);
});}
