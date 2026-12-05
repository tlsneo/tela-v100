#include "check.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "nn/attention_f32.h"
#include "nn/norm_f32.h"
#include "nn/mlp.h"
#include "volta_pipeline_reference.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace h3;
namespace vr=volta_reference;
namespace va=attn::volta;

namespace {

float val(std::size_t i,unsigned seed) {
  unsigned v=unsigned(i)^seed;
  v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;v^=v>>16;
  return float(int(v%4093)-2046)/1024.f;
}

template<class T>
T* upload(Bump& b,const std::vector<T>& src) {
  auto* p=b.alloc<T>(src.size());
  if(b.base&&!src.empty())CUDA_CHECK(cudaMemcpy(p,src.data(),src.size()*sizeof(T),cudaMemcpyHostToDevice));
  return p;
}

struct Projection {
  int n,k;
  int a(int j)const{return (j*17+3)%k;}
  int b(int j)const{return (a(j)+k/2)%k;}
  float wa(int j)const{return j%2?.5f:-.5f;}
  float wb(int j)const{return j%3?.125f:-.25f;}
  float bias(int j)const{return float(j%7-3)/128.f;}
  nn::Linear upload_to(Bump& mem,int chunk)const {
    auto* w=mem.alloc<__nv_bfloat16>(std::size_t(n)*k);
    auto* z=mem.alloc<__nv_bfloat16>(n);
    if(mem.base) {
      std::vector<__nv_bfloat16> host(std::size_t(n)*k),biases(n);
      for(int j=0;j<n;++j) {
        host[std::size_t(j)*k+a(j)]=__float2bfloat16_rn(wa(j));
        host[std::size_t(j)*k+b(j)]=__float2bfloat16_rn(wb(j));
        biases[j]=__float2bfloat16_rn(bias(j));
      }
      CUDA_CHECK(cudaMemcpy(w,host.data(),host.size()*2,cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(z,biases.data(),biases.size()*2,cudaMemcpyHostToDevice));
    }
    return {.w={.codes=w,.bias=z,.rows=n,.cols=k},.chunk_rows=chunk};
  }
  std::vector<double> operator()(std::span<const double> x)const {
    std::vector<double> y(n);
    for(int j=0;j<n;++j)y[j]=x[a(j)]*wa(j)+x[b(j)]*wb(j)+bias(j);
    return y;
  }
};

struct Spec {
  int rows,hidden,heads,kv,dim,pairs,ff,chunk;
  bool masked;
};

struct Error {
  double err=0,ref=0,max_abs=0;
  void add(float got,double expected) {
    const double e=got-expected;
    check::require(std::isfinite(e),"nonfinite NN output");
    err+=e*e;ref+=expected*expected;max_abs=std::max(max_abs,std::abs(e));
  }
  double rel()const{return std::sqrt(err/std::max(ref,1e-30));}
};

void run(Spec s,cudaStream_t stream) {
  const vr::Shape shape{s.rows,s.heads,s.kv,s.dim};
  const int rows=s.rows,h=s.hidden,split=rows/2;
  const Projection qkv{shape.width(),h},out{h,s.heads*s.dim},fc1{2*s.ff,h},fc2{h,s.ff};
  std::vector<float> input(std::size_t(rows+2)*h),shift(2*h),scale(2*h),g1(2*h),g2(2*h);
  std::vector<__nv_bfloat16> n1(h),n2(h),qw(s.dim),kw(s.dim),rope(std::size_t(rows)*s.pairs*4);
  const std::vector<norm::Range> ranges={{1,split+1,0},{split+1,rows+1,1}};
  for(std::size_t i=0;i<input.size();++i)input[i]=val(i,19)*(i/h%4==0?8.f:1.f);
  for(int c=0;c<h;++c){n1[c]=__float2bfloat16_rn(.8f+.2f*val(c,1));n2[c]=__float2bfloat16_rn(.9f+.2f*val(c,2));}
  for(int c=0;c<s.dim;++c){qw[c]=__float2bfloat16_rn(.9f+.1f*val(c,3));kw[c]=__float2bfloat16_rn(.8f+.1f*val(c,4));}
  for(int i=0;i<2*h;++i){shift[i]=.05f*val(i,5);scale[i]=.1f*val(i,6);g1[i]=.2f*val(i,7);g2[i]=.3f*val(i,8);}
  for(int r=0;r<rows;++r)for(int j=0;j<s.pairs;++j) {
    const auto angle=.03*r+.07*j;auto* m=rope.data()+(std::size_t(r)*s.pairs+j)*4;
    m[0]=m[3]=__float2bfloat16_rn(float(std::cos(angle)));
    m[2]=__float2bfloat16_rn(float(std::sin(angle)));m[1]=__float2bfloat16_rn(-float(m[2]));
  }
  struct Data {
    float *x,*lse,*projected;
    nn::AttentionF32 a;
    nn::Mlp mlp;
    nn::NormF32 n1,n2;
    nn::GateF32 g1,g2;
    nn::AttentionF32::Options o;
  };
  auto carve=[&](Bump& b) {
    auto* x=upload(b,input);auto* dr=upload(b,ranges);
    auto* ds=upload(b,shift);auto* dc=upload(b,scale);
    auto* g1d=upload(b,g1);auto* g2d=upload(b,g2);
    auto* dn1=upload(b,n1);auto* dn2=upload(b,n2);
    auto* dqw=upload(b,qw);auto* dkw=upload(b,kw);auto* drope=upload(b,rope);
    const nn::NormF32 norm1{.weight=dn1,.shift=ds,.scale=dc,.ranges=dr,.count=2,.stride=h,.mods=2,.row_begin=1};
    auto norm2=norm1;norm2.weight=dn2;
    auto* lse=b.alloc<float>(std::size_t(rows)*s.heads);
    auto* projected=b.alloc<float>(std::size_t(rows)*h);
    const va::Mask mask=s.masked?va::Mask{.valid_queries=rows-2,.valid_keys=rows-3,.query_offset=1,.causal=true}:va::Mask{};
    return Data{x,lse,projected,
      {.qkv=qkv.upload_to(b,s.chunk),.out=out.upload_to(b,s.chunk),.heads=s.heads,.kv_heads=s.kv,.dim=s.dim,
       .rope_pairs=s.pairs,.q_norm=dqw,.k_norm=dkw},
      {.fc1=fc1.upload_to(b,s.chunk),.fc2=fc2.upload_to(b,s.chunk),.chunk_rows=s.chunk},
      norm1,norm2,{.h={x,rows+2,h},.scale=g1d,.stride=h,.ranges=dr,.count=2,.begin=1},
      {.h={x,rows+2,h},.scale=g2d,.stride=h,.ranges=dr,.count=2,.begin=1},
      {.rope=drope,.mask=mask,.lse=lse}};
  };
  auto bm=Bump::measure();carve(bm);Arena mem;mem.resize(bm.bytes());
  auto b=Bump::over(mem.at(0),mem.capacity());const auto data=carve(b);
  const nn::Tensor<float> x{data.x+h,rows,h};
  auto run_block=[&](nn::Ctx& c,bool separate) {
    {
      auto scope=c.scope();
      auto normalized=data.n1(c,x);
      if(separate) {
        data.a.forward(c,normalized,{data.projected,rows,h},data.o);
        nn::add_gated(c,data.g1,{data.projected,rows,h});
      } else data.a.add_to(c,normalized,data.g1,data.o);
    }
    {
      auto scope=c.scope();
      data.mlp.add_to(c,data.n2(c,x),data.g2);
    }
  };
  auto measure=nn::Ctx::measure();run_block(measure,false);
  Arena scratch;scratch.resize(measure.total_bytes());
  auto execute=[&] {
    auto c=nn::Ctx::over(scratch.at(0),scratch.capacity(),stream);
    run_block(c,false);
    check::require(c.total_bytes()==measure.total_bytes(),"NN scratch parity");
  };
  auto reset=[&]{CUDA_CHECK(cudaMemcpy(data.x,input.data(),input.size()*4,cudaMemcpyHostToDevice));};
  execute();gpu::sync_setup(stream);reset();
  auto start=gpu::Event::create(cudaEventDefault),end=gpu::Event::create(cudaEventDefault);
  start.record(stream);execute();end.record(stream);end.sync();
  float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));
  std::vector<float> got(input.size()),lse(std::size_t(rows)*s.heads);
  CUDA_CHECK(cudaMemcpy(got.data(),data.x,got.size()*4,cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(lse.data(),data.lse,lse.size()*4,cudaMemcpyDeviceToHost));
  for(int c=0;c<h;++c)check::require(got[c]==input[c]&&got[std::size_t(rows+1)*h+c]==input[std::size_t(rows+1)*h+c],"gate slice overwritten");
  if(rows<200) {
    reset();auto m=nn::Ctx::measure();run_block(m,true);
    Arena ws;ws.resize(m.total_bytes());auto c=nn::Ctx::over(ws.at(0),ws.capacity(),stream);
    run_block(c,true);gpu::sync_download(stream);
    check::require(c.total_bytes()==m.total_bytes(),"forward scratch parity");
    std::vector<float> separate(got.size());CUDA_CHECK(cudaMemcpy(separate.data(),data.x,separate.size()*4,cudaMemcpyDeviceToHost));
    Error e;for(std::size_t i=0;i<got.size();++i)e.add(separate[i],got[i]);
    check::require(e.rel()<.001,"forward/add_to disagreement");
  }
  std::vector<double> ref_qkv(std::size_t(rows)*shape.width()),row(h);
  for(int r=0;r<rows;++r) {
    for(int c=0;c<h;++c)row[c]=input[std::size_t(r+1)*h+c];
    const int mod=r<split?0:1;
    auto q=qkv(vr::normalize(row,n1.data(),data.n1.eps,shift.data()+mod*h,scale.data()+mod*h));
    const auto* rot=s.pairs?rope.data()+std::size_t(r)*s.pairs*4:nullptr;
    for(int head=0;head<s.heads+s.kv;++head)
      vr::qk({q.data()+head*s.dim,std::size_t(s.dim)},head<s.heads?qw.data():kw.data(),data.a.eps,rot,s.pairs);
    std::copy(q.begin(),q.end(),ref_qkv.begin()+std::size_t(r)*shape.width());
  }
  Error err;double lse_abs=0;int checked=0;
  const bool all=rows<200;
  for(int t=0;t<(all?rows:3);++t) {
    const int r=all?t:t==0?0:t==1?rows/2:rows-1,mod=r<split?0:1;
    std::vector<double> lref(s.heads);
    const auto inner=vr::attention_row(ref_qkv,shape,r,1/std::sqrt(float(s.dim)),lref,[&](int q,int k){
      return !s.masked||(q<rows-2&&k<rows-3&&k<=q+1);
    });
    const auto delta=out(inner);
    for(int c=0;c<h;++c)row[c]=input[std::size_t(r+1)*h+c]+g1[mod*h+c]*delta[c];
    const auto pre=fc1(vr::normalize(row,n2.data(),data.n2.eps,shift.data()+mod*h,scale.data()+mod*h));
    std::vector<double> activated(s.ff);
    for(int c=0;c<s.ff;++c)activated[c]=pre[c]/(1+std::exp(-pre[c]))*pre[c+s.ff];
    const auto mlp=fc2(activated);
    for(int c=0;c<h;++c)err.add(got[std::size_t(r+1)*h+c],row[c]+g2[mod*h+c]*mlp[c]);
    for(int head=0;head<s.heads;++head) {
      const float z=lse[std::size_t(head)*rows+r];
      if(lref[head]==-INFINITY)check::require(z==-INFINITY,"NN masked LSE");
      else {check::require(std::isfinite(z),"NN nonfinite LSE");lse_abs=std::max(lse_abs,std::abs(z-lref[head]));}
    }
    ++checked;
  }
  std::printf("NN rows=%d hidden=%d H/KV=%d/%d D=%d ff=%d masked=%d checked=%d cells=%d ms=%.4f rel=%.9g abs=%.9g lse_abs=%.9g operands=%zu scratch=%zu\n",
    rows,h,s.heads,s.kv,s.dim,s.ff,s.masked,checked,checked*h,ms,err.rel(),err.max_abs,lse_abs,mem.capacity(),scratch.capacity());
  check::require(err.rel()<.002&&lse_abs<.01,"NN FP64 oracle mismatch");
  auto bad=data.o;bad.plan.keys=attn::Keys::listed;
  check::require(!check::error_of([&]{auto c=nn::Ctx::measure();data.a.forward(c,{nullptr,rows,h},{nullptr,rows,h},bad);}).empty(),"sparse plan rejected");
  bad=data.o;bad.plan.rows.reuse=attn::Reuse::load;
  check::require(!check::error_of([&]{auto c=nn::Ctx::measure();data.a.forward(c,{nullptr,rows,h},{nullptr,rows,h},bad);}).empty(),"reuse plan rejected");
  bad=data.o;bad.mask.valid_keys=rows+1;
  check::require(!check::error_of([&]{auto c=nn::Ctx::measure();data.a.forward(c,{nullptr,rows,h},{nullptr,rows,h},bad);}).empty(),"invalid length rejected");
}

}

int main(){return check::run("nn_attention_f32",[]{
  auto stream=gpu::Stream::create();
  int dev=0,major=0,minor=0;CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev));
  if(major!=7||minor!=0)throw check::Skip{"SM70 required"};
  run({17,256,4,2,64,16,384,7,true},stream);
  run({19,256,4,2,72,18,384,8,true},stream);
  run({4096,5376,56,56,128,48,14336,1024,false},stream);
});}
