#include "kernels/attn/volta_prepare.h"
#include "core/check.h"
#include "core/math.h"

#include <cfloat>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace h3::attn::volta {
namespace {

constexpr int k_threads=256,k_warps=k_threads/32,k_v_rows=16;
constexpr unsigned k_warp_mask=0xffffffffu;

__device__ float warp_max(float x) {
#pragma unroll
  for(int s=16;s;s>>=1)x=fmaxf(x,__shfl_xor_sync(k_warp_mask,x,s));
  return x;
}
__device__ float warp_sum(float x) {
#pragma unroll
  for(int s=16;s;s>>=1)x+=__shfl_xor_sync(k_warp_mask,x,s);
  return x;
}

__device__ float value_scale(float peak) {
  return peak>0.f?fmaxf(peak/32768.f,FLT_MIN):1.f;
}

__global__ void peak_values(Prepare a) {
  const int h=blockIdx.y;
  const int width=(a.heads+2*a.kv_heads)*a.dim;
  const int begin=int(blockIdx.x)*k_v_rows;
  const int offset=(a.heads+a.kv_heads+h)*a.dim;
  float peak=0.f;
  for(int i=threadIdx.x;i<k_v_rows*a.dim;i+=k_threads) {
    const int row=begin+i/a.dim;
    if(row<a.valid_keys)peak=fmaxf(peak,fabsf(a.qkv[std::size_t(row)*width+offset+i%a.dim]));
  }
  peak=warp_max(peak);
  if(threadIdx.x%32==0)atomicMax(reinterpret_cast<unsigned*>(a.v_peak+h),__float_as_uint(peak));
}

template<int D>
__global__ void pack_qk(Prepare a) {
  const int lane=threadIdx.x%32;
  const std::size_t item=std::size_t(blockIdx.x)*k_warps+threadIdx.x/32;
  const int qk_heads=a.heads+a.kv_heads;
  if(item>=std::size_t(a.rows)*qk_heads)return;
  const int row=int(item/qk_heads),h=int(item%qk_heads);
  const int width=(a.heads+2*a.kv_heads)*D;
  const float* src=a.qkv+std::size_t(row)*width+h*D;
  const bool query=h<a.heads;
  const auto* weight=query?a.q_norm:a.k_norm;
  auto* dst=query?a.q+(std::size_t(row)*a.heads+h)*D:a.k+(std::size_t(row)*a.kv_heads+h-a.heads)*D;
  if(row>=(query?a.valid_queries:a.valid_keys)) {
    for(int c=lane;c<D;c+=32)dst[c]=__float2half_rn(0.f);
    return;
  }
  float peak=0.f;
  for(int c=lane;c<D;c+=32)peak=fmaxf(peak,fabsf(src[c]));
  peak=fmaxf(warp_max(peak),sqrtf(a.eps));
  float ss=0.f;
  for(int c=lane;c<D;c+=32){const float z=src[c]/peak;ss=fmaf(z,z,ss);}
  const float inv=rsqrtf(warp_sum(ss)/D+(a.eps/peak)/peak);
  const auto norm=[&](int c){return (src[c]/peak)*inv*(weight?__bfloat162float(weight[c]):1.f);};
  for(int c=lane;c<D;c+=32) {
    float z=norm(c);
    if(c<2*a.rope_pairs) {
      const bool low=c<a.rope_pairs;
      const int pair=low?c:c-a.rope_pairs;
      const float other=norm(low?c+a.rope_pairs:pair);
      const auto* m=a.rope+(std::size_t(row)*a.rope_pairs+pair)*4;
      z=low?fmaf(__bfloat162float(m[0]),z,__bfloat162float(m[1])*other):
            fmaf(__bfloat162float(m[2]),other,__bfloat162float(m[3])*z);
    }
    dst[c]=__float2half_rn(z);
  }
}

__global__ void pack_v(Prepare a) {
  const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  const int width=a.kv_heads*a.dim;
  if(i>=std::size_t(a.rows)*width)return;
  const int row=int(i/width),col=int(i%width),h=col/a.dim;
  if(row>=a.valid_keys){a.v[i]=__float2half_rn(0.f);return;}
  const int total=(a.heads+2*a.kv_heads)*a.dim;
  const float v=a.qkv[std::size_t(row)*total+(a.heads+a.kv_heads)*a.dim+col];
  a.v[i]=__float2half_rn(v/value_scale(a.v_peak[h]));
}

__global__ void restore(float* out,const float* peak,std::size_t n,int heads,int kv_heads,int dim) {
  const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=n)return;
  const int h=int(i/dim%heads)/(heads/kv_heads);
  out[i]*=value_scale(peak[h]);
}

void shape(int rows,int heads,int kv,int dim) {
  constexpr int lim=std::numeric_limits<int>::max();
  if(rows<=0||rows>lim-k_v_rows||heads<=0||heads>65535||kv<=0||heads%kv||
     (dim!=64&&dim!=72&&dim!=128)||std::size_t(rows)*heads*dim>std::size_t(lim)*k_threads)
    throw std::invalid_argument("Volta QKV: invalid shape");
}

template<class T>
bool aligned(const T* p){return reinterpret_cast<std::uintptr_t>(p)%alignof(T)==0;}

}

void validate(const Prepare& a,bool execute) {
  shape(a.rows,a.heads,a.kv_heads,a.dim);
  if(a.rope_pairs<0||a.rope_pairs>a.dim/2||!std::isfinite(a.eps)||a.eps<=0.f||
     a.valid_queries< -1||a.valid_queries>a.rows||a.valid_keys< -1||a.valid_keys>a.rows)
    throw std::invalid_argument("Volta QKV: invalid normalization or RoPE");
  if(!execute)return;
  if(!a.qkv||!a.q||!a.k||!a.v||!a.v_peak||(a.rope_pairs&&!a.rope)||
     !aligned(a.qkv)||!aligned(a.q)||!aligned(a.k)||!aligned(a.v)||!aligned(a.v_peak)||
     !aligned(a.q_norm)||!aligned(a.k_norm)||!aligned(a.rope))
    throw std::invalid_argument("Volta QKV: invalid storage");
  struct Span {const void* p;std::size_t n;};
  const auto qn=std::size_t(a.rows)*a.heads*a.dim,kn=std::size_t(a.rows)*a.kv_heads*a.dim;
  const Span spans[]={{a.q,qn*2},{a.k,kn*2},{a.v,kn*2},{a.v_peak,std::size_t(a.kv_heads)*4},
    {a.qkv,(qn+2*kn)*4},{a.q_norm,a.q_norm?std::size_t(a.dim)*2:0},{a.k_norm,a.k_norm?std::size_t(a.dim)*2:0},
    {a.rope,a.rope?std::size_t(a.rows)*a.rope_pairs*8:0}};
  for(int i=0;i<4;++i)for(int j=i+1;j<8;++j)
    if(spans[j].n&&overlaps(spans[i].p,spans[i].n,spans[j].p,spans[j].n))
      throw std::invalid_argument("Volta QKV: overlapping storage");
}

void prepare(const Prepare& input,cudaStream_t stream) {
  validate(input,true);
  auto a=input;
  if(a.valid_queries<0)a.valid_queries=a.rows;
  if(a.valid_keys<0)a.valid_keys=a.rows;
  CUDA_CHECK(cudaMemsetAsync(a.v_peak,0,std::size_t(a.kv_heads)*sizeof(float),stream));
  peak_values<<<dim3(1+(a.rows-1)/k_v_rows,a.kv_heads),k_threads,0,stream>>>(a);
  CUDA_CHECK(cudaGetLastError());
  const auto blocks=blocks_for(std::size_t(a.rows)*(a.heads+a.kv_heads),k_warps);
  switch(a.dim) {
    case 64:pack_qk<64><<<blocks,k_threads,0,stream>>>(a);break;
    case 72:pack_qk<72><<<blocks,k_threads,0,stream>>>(a);break;
    case 128:pack_qk<128><<<blocks,k_threads,0,stream>>>(a);break;
  }
  CUDA_CHECK(cudaGetLastError());
  pack_v<<<blocks_for(std::size_t(a.rows)*a.kv_heads*a.dim,k_threads),k_threads,0,stream>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

void restore_values(float* out,const float* v_peak,int rows,int heads,int kv_heads,int dim,cudaStream_t stream) {
  shape(rows,heads,kv_heads,dim);
  const auto n=std::size_t(rows)*heads*dim;
  if(!out||!v_peak||!aligned(out)||!aligned(v_peak)||overlaps(out,n*4,v_peak,std::size_t(kv_heads)*4))
    throw std::invalid_argument("Volta QKV: invalid restore storage");
  restore<<<blocks_for(n,k_threads),k_threads,0,stream>>>(out,v_peak,n,heads,kv_heads,dim);
  CUDA_CHECK(cudaGetLastError());
}

}
