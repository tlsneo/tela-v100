#include "check.h"
#include "a16_reference.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "nn/mlp.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace h3;

namespace {

template<class T> T* upload(Bump& b, const std::vector<T>& h) {
  T* p = b.alloc<T>(h.size());
  CUDA_CHECK(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));
  return p;
}

template<class F> void execute(F call, cudaStream_t stream) {
  auto mc=nn::Ctx::measure(); call(mc);
  Arena scratch; scratch.resize(mc.total_bytes());
  auto c=nn::Ctx::over(scratch.at(0),scratch.capacity(),stream); call(c);
  gpu::sync_download(stream);
  check::require(c.total_bytes()==mc.total_bytes(),"epilogue scratch parity");
}

template<int rank> void test_branch_gate(cudaStream_t stream) {
  constexpr int m=5,n=32,k=256;
  std::vector<float> x(m*k), scale(n), h((m+2)*n,100000.f), table(2*n);
  std::vector<std::int8_t> w(n*k);
  std::vector<__nv_bfloat16> bias(n), down(rank*k), up(n*rank);
  for(int i=0;i<m*k;++i)x[i]=float((i%17)-8)*8192;
  for(int j=0;j<n;++j) {
    scale[j]=0.001f*(j%7+1); bias[j]=__float2bfloat16_rn(float(j%5-2));
    table[j]=0.25f; table[n+j]=-0.5f;
  }
  for(int i=0;i<n*k;++i)w[i]=std::int8_t(i%23-11);
  for(int i=0;i<rank*k;++i)down[i]=__float2bfloat16_rn(float(i%7-3)/16);
  for(int i=0;i<n*rank;++i)up[i]=__float2bfloat16_rn(float(i%5-2)/4);
  std::vector<norm::Range> ranges{{1,3,0},{3,6,1}};
  Arena mem; mem.resize(4u<<20); auto b=Bump::over(mem.at(0),mem.capacity());
  auto* dx=upload(b,x); auto* dh=upload(b,h); auto* dw=upload(b,w); auto* ds=upload(b,scale);
  auto* db=upload(b,bias); auto* da=upload(b,down); auto* du=upload(b,up);
  auto* dt=upload(b,table); auto* dr=upload(b,ranges);
  lora::Factors f{da,du,rank,n,0.125f};
  nn::Linear lin{.w={.codes=dw,.scale=ds,.bias=db,.rows=n,.cols=k},
                 .format=linear::Format::int8,.branch=std::span<const lora::Factors>(&f,1),.chunk_rows=2};
  nn::GateF32 gate{.h={dh,m+2,n},.scale=dt,.stride=n,.ranges=dr,.count=2,.begin=1};
  execute([&](nn::Ctx& c){lin.add_to(c,{dx,m,k},gate);},stream);
  std::vector<float> got(h.size());
  CUDA_CHECK(cudaMemcpy(got.data(),dh,got.size()*sizeof(float),cudaMemcpyDeviceToHost));
  double ss=0,rr=0,maxerr=0;
  for(int i=0;i<m;++i) {
    std::vector<double> xr(x.begin()+i*k,x.begin()+(i+1)*k);
    a16_reference::rotate(xr);
    double mid[rank]{};
    for(int q=0;q<rank;++q)for(int j=0;j<k;++j)mid[q]+=double(x[i*k+j])*float(down[q*k+j]);
    for(int j=0;j<n;++j){
      double dot=0,lo=0;for(int q=0;q<k;++q)dot+=xr[q]*w[j*k+q];
      for(int q=0;q<rank;++q)lo+=mid[q]*float(up[j*rank+q]);
      double ref=100000.+(dot*scale[j]+float(bias[j])+0.125*lo)*table[(i<2?0:n)+j];
      double err=got[(i+1)*n+j]-ref;
      check::require(std::isfinite(got[(i+1)*n+j]),"nonfinite gate");
      ss+=err*err; rr+=ref*ref; maxerr=std::max(maxerr,std::abs(err));
    }
  }
  for(int j=0;j<n;++j)check::require(got[j]==h[j]&&got[(m+1)*n+j]==h[(m+1)*n+j],"gate slice overwritten");
  double rel=std::sqrt(ss/rr);
  check::require(rel<0.001,"FP32 LoRA/gated residual mismatch");
  std::printf("H256 LoRA rank=%d gated residual cells=%d max_abs=%.9g rel_l2=%.9g PASS\n",rank,m*n,maxerr,rel);
}

void test_mlp(cudaStream_t stream) {
  constexpr int m=7,k=32,f=32,n=32;
  std::vector<float> x(m*k), h(m*n,90000.f);
  std::vector<__nv_bfloat16> a(2*f*k),w(n*f);
  for(int i=0;i<m*k;++i)x[i]=float(i%11+1)*8192.f;
  for(int j=0;j<f;++j){a[j*k+j]=__float2bfloat16_rn(2);a[(j+f)*k+j]=__float2bfloat16_rn(3);w[j*f+j]=__float2bfloat16_rn(0.25f);}
  Arena mem;mem.resize(1u<<20);auto b=Bump::over(mem.at(0),mem.capacity());
  auto* dx=upload(b,x);auto* dh=upload(b,h);auto* da=upload(b,a);auto* dw=upload(b,w);
  nn::Mlp mlp{.fc1={.w={.codes=da,.rows=2*f,.cols=k}},
              .fc2={.w={.codes=dw,.rows=n,.cols=f}},.chunk_rows=3};
  execute([&](nn::Ctx& c){mlp.add_to(c,{dx,m,k},{.h={dh,m,n}});},stream);
  CUDA_CHECK(cudaMemcpy(h.data(),dh,h.size()*sizeof(float),cudaMemcpyDeviceToHost));
  double maxrel=0;
  for(int i=0;i<m*n;++i) {
    double ref=90000.+1.5*double(x[i])*x[i];
    check::require(std::isfinite(h[i]),"wide SwiGLU overflow");
    maxrel=std::max(maxrel,std::abs(h[i]-ref)/ref);
  }
  check::require(maxrel<1e-5,"wide SwiGLU mismatch");
  std::printf("FP32 MLP residual cells=%d max_rel=%.9g first=%.9g PASS\n",m*n,maxrel,h[0]);
  mlp.act=nn::Activation::gelu_tanh;
  check::require(!check::error_of([&]{auto c=nn::Ctx::measure();mlp.forward(c,{dx,m,k},{dh,m,n});}).empty(),"unsupported activation rejected");
}

}

int main() {
  return check::run("nn_a16_epilogue",[] {
    auto stream=gpu::Stream::create();
    test_branch_gate<1>(stream);
    test_branch_gate<3>(stream);
    test_branch_gate<4>(stream);
    test_mlp(stream);
  });
}
