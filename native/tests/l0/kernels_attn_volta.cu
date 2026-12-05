#include "check.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/cuda_raii.h"
#include "kernels/attn/volta.h"

#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace h3;
namespace va=attn::volta;

namespace {

float value(std::size_t i,unsigned seed) {
  unsigned v=unsigned(i)^seed;
  v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;v^=v>>16;
  return float(int(v%4093)-2046)/1024.f;
}

template<bool Input>
__global__ void map_frag(int* out) {
  using T=std::conditional_t<Input,__half,float>;
  __shared__ __align__(32) T ids[256];
  for(int i=threadIdx.x;i<256;i+=32)ids[i]=T(float(i));
  __syncwarp();
  if constexpr(Input) {
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,16,16,16,__half,nvcuda::wmma::row_major> f;
    nvcuda::wmma::load_matrix_sync(f,ids,16);
    for(int i=0;i<f.num_elements;++i)out[threadIdx.x*f.num_elements+i]=int(float(f.x[i]));
  } else {
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator,16,16,16,float> f;
    nvcuda::wmma::load_matrix_sync(f,ids,16,nvcuda::wmma::mem_row_major);
    for(int i=0;i<f.num_elements;++i)out[threadIdx.x*f.num_elements+i]=int(f.x[i]);
  }
}
void verify_map(cudaStream_t stream) {
  Arena mem;mem.resize(3072);
  auto* dst=reinterpret_cast<int*>(mem.at(0));
  map_frag<true><<<1,32,0,stream>>>(dst);CUDA_CHECK(cudaGetLastError());
  map_frag<false><<<1,32,0,stream>>>(dst+512);CUDA_CHECK(cudaGetLastError());
  gpu::sync_download(stream);
  int got[768];CUDA_CHECK(cudaMemcpy(got,dst,sizeof(got),cudaMemcpyDeviceToHost));
  for(int lane=0;lane<32;++lane) {
    for(int i=0;i<16;++i)
      check::require(got[lane*16+i]==16*((lane&3)+((lane&4)<<1)+((lane&16)>>2))+i,"SM70 A fragment mapping");
    for(int i=0;i<8;++i) {
      const int row=(lane&1)+((lane&4)<<1)+((lane&16)>>2)+(i&2);
      const int col=(lane&2)+(lane&8)+(i&1)+(i&4);
      check::require(got[512+lane*8+i]==16*row+col,"SM70 accumulator fragment mapping");
    }
  }
  std::puts("SM70 fragment mapping 768/768 PASS");
}
void run(int sq,int sk,int heads,cudaStream_t stream) {
  constexpr int d=128;
  const auto nq=std::size_t(sq)*heads*d,nk=std::size_t(sk)*heads*d;
  std::vector<__half> q(nq),k(nk),v(nk);
  for(std::size_t i=0;i<nq;++i)q[i]=__float2half_rn(value(i,17));
  for(std::size_t i=0;i<nk;++i){k[i]=__float2half_rn(value(i,31));v[i]=__float2half_rn(value(i,73));}
  auto carve=[&](Bump& b){
    return va::Args{.q={b.alloc<__half>(nq),d,std::int64_t(sq)*d},
      .k={b.alloc<__half>(nk),d,std::int64_t(sk)*d},.v={b.alloc<__half>(nk),d,std::int64_t(sk)*d},
      .out={b.alloc<float>(nq),d,std::int64_t(sq)*d},.queries=sq,.keys=sk,.heads=heads,.kv_heads=heads,
      .dim=d,.scale=1/std::sqrt(float(d))};
  };
  auto bm=Bump::measure();(void)carve(bm);
  Arena mem;mem.resize(bm.bytes());auto b=Bump::over(mem.at(0),mem.capacity());auto a=carve(b);
  CUDA_CHECK(cudaMemcpy(const_cast<__half*>(a.q.data),q.data(),nq*2,cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(const_cast<__half*>(a.k.data),k.data(),nk*2,cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(const_cast<__half*>(a.v.data),v.data(),nk*2,cudaMemcpyHostToDevice));
  auto call=[&]{va::attend(a,stream);};
  call();call();gpu::sync_setup(stream);
  auto start=gpu::Event::create(cudaEventDefault),end=gpu::Event::create(cudaEventDefault);
  start.record(stream);for(int i=0;i<3;++i)call();end.record(stream);end.sync();
  float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));ms/=3;
  double err=0,norm=0,max_abs=0;int cells=0;
  for(int h:{0,heads-1})for(int row:{0,sq/2,sq-1}) {
    std::vector<double> score(sk),ref(d,0.);
    double mx=-INFINITY,sum=0;
    for(int j=0;j<sk;++j) {
      double dot=0;for(int c=0;c<d;++c)dot+=double(float(q[(std::size_t(h)*sq+row)*d+c]))*float(k[(std::size_t(h)*sk+j)*d+c]);
      score[j]=dot*a.scale;mx=std::max(mx,score[j]);
    }
    for(int j=0;j<sk;++j) {
      const double p=std::exp(score[j]-mx);sum+=p;
      for(int c=0;c<d;++c)ref[c]+=p*float(v[(std::size_t(h)*sk+j)*d+c]);
    }
    std::vector<float> got(d);
    CUDA_CHECK(cudaMemcpy(got.data(),a.out.data+(std::size_t(h)*sq+row)*d,d*sizeof(float),cudaMemcpyDeviceToHost));
    for(int c=0;c<d;++c) {
      const double target=ref[c]/sum,delta=got[c]-target;
      check::require(std::isfinite(delta),"nonfinite dense attention");
      err+=delta*delta;norm+=target*target;max_abs=std::max(max_abs,std::abs(delta));++cells;
    }
  }
  const double rel=std::sqrt(err/std::max(norm,1e-30));
  std::printf("native Sq=%d Sk=%d H=%d D=%d cells=%d ms=%.4f rel=%.9g abs=%.9g arena=%zu\n",
              sq,sk,heads,d,cells,ms,rel,max_abs,mem.capacity());
  std::fflush(stdout);
  check::require(rel<0.003&&max_abs<0.003,"dense FP64 reference mismatch");
  auto bad=a;bad.out.data=reinterpret_cast<float*>(const_cast<__half*>(a.q.data));
  check::require(!check::error_of([&]{va::validate(bad,true);}).empty(),"output alias rejected");
}

}

int main(){return check::run("kernels_attn_volta",[]{
  auto stream=gpu::Stream::create();
  int dev=0,major=0,minor=0;CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev));
  if(major!=7||minor!=0)throw check::Skip{"SM70 required"};
  verify_map(stream);
  run(67,131,3,stream);
  run(193,193,3,stream);
  run(4096,4096,56,stream);
  run(16384,16384,14,stream);
});}
