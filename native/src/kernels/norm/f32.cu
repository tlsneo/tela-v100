#include "kernels/norm/f32.h"
#include "core/check.h"
#include "core/math.h"
#include <math_constants.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace h3::norm {
namespace {

constexpr int k_threads = 256, k_warps = k_threads/32;

template<bool Max>
__device__ float combine(float a,float b) {
  if constexpr(Max)return fmaxf(a,b);
  else return a+b;
}

template<bool Max>
__device__ float reduce(float x,float* sm) {
  const int lane=threadIdx.x%32,warp=threadIdx.x/32;
#pragma unroll
  for(int s=16;s;s>>=1)x=combine<Max>(x,__shfl_xor_sync(0xffffffffu,x,s));
  if(lane==0)sm[warp]=x;
  __syncthreads();
  if(warp==0) {
    x=lane<k_warps?sm[lane]:0.f;
#pragma unroll
    for(int s=k_warps/2;s;s>>=1)x=combine<Max>(x,__shfl_xor_sync(0xffffffffu,x,s));
    if(lane==0)sm[0]=x;
  }
  __syncthreads();
  x=sm[0];
  __syncthreads();
  return x;
}

template<bool Center>
__global__ void normalize_rows(F32Args a) {
  const int r=blockIdx.x;
  const float* x=a.x+std::size_t(r)*a.cols;
  float* y=a.out+std::size_t(r)*a.cols;
  __shared__ float sm[k_warps];
  __shared__ int mod;
  if(threadIdx.x==0) {
    mod=0;
    for(int i=0;i<a.count;++i) {
      const auto range=a.ranges[i];
      if(r+a.row_begin>=range.begin&&r+a.row_begin<range.end){mod=range.mod;break;}
    }
  }
  __syncthreads();
  if(mod<0||(a.count&&mod>=a.mods)) {
    for(int c=threadIdx.x;c<a.cols;c+=k_threads)y[c]=CUDART_NAN_F;
    return;
  }
  float peak=0.f;
  for(int c=threadIdx.x;c<a.cols;c+=k_threads)peak=fmaxf(peak,fabsf(x[c]));
  peak=fmaxf(reduce<true>(peak,sm),sqrtf(a.eps));
  float mean=0.f;
  if constexpr(Center) {
    for(int c=threadIdx.x;c<a.cols;c+=k_threads)mean+=x[c]/peak;
    mean=reduce<false>(mean,sm)/a.cols;
  }
  float ss=0.f;
  for(int c=threadIdx.x;c<a.cols;c+=k_threads) {
    const float z=x[c]/peak-mean;ss=fmaf(z,z,ss);
  }
  const float variance=reduce<false>(ss,sm)/a.cols;
  const float inv=variance==0.f?0.f:rsqrtf(variance+(a.eps/peak)/peak);
  const auto off=std::size_t(mod)*a.stride;
  for(int c=threadIdx.x;c<a.cols;c+=k_threads) {
    const float w=a.weight?__bfloat162float(a.weight[c]):1.f;
    const float z=(x[c]/peak-mean)*inv*w;
    y[c]=fmaf(z,1.f+(a.scale?a.scale[off+c]:0.f),a.shift?a.shift[off+c]:0.f);
  }
}

template<class T>
bool aligned(const T* p) {
  return reinterpret_cast<std::uintptr_t>(p)%alignof(T)==0;
}

}

void validate(const F32Args& a,bool execute) {
  constexpr int lim=std::numeric_limits<int>::max()-k_threads;
  if(a.rows<0||a.rows>lim||a.cols<=0||a.cols>lim||a.row_begin<0||a.row_begin>lim-a.rows||
     !std::isfinite(a.eps)||a.eps<=0.f||a.count<0||a.stride<0||a.mods<0||
     (a.count>0&&(a.stride<a.cols||a.mods<=0))||(!a.count&&(a.ranges||a.mods)))
    throw std::invalid_argument("FP32 norm: invalid dimensions or modulation");
  if(!execute||!a.rows)return;
  if(!a.x||!a.out||(a.count&&!a.ranges)||!aligned(a.x)||!aligned(a.out)||!aligned(a.weight)||!aligned(a.shift)||
     !aligned(a.scale)||!aligned(a.ranges))
    throw std::invalid_argument("FP32 norm: invalid pointer");
  const auto bytes=std::size_t(a.rows)*a.cols*sizeof(float);
  const auto mod_bytes=(a.count?std::size_t(a.mods-1)*a.stride+a.cols:std::size_t(a.cols))*sizeof(float);
  if(overlaps(a.x,bytes,a.out,bytes)||
     (a.weight&&overlaps(a.weight,std::size_t(a.cols)*sizeof(__nv_bfloat16),a.out,bytes))||
     (a.shift&&overlaps(a.shift,mod_bytes,a.out,bytes))||
     (a.scale&&overlaps(a.scale,mod_bytes,a.out,bytes))||
     (a.ranges&&overlaps(a.ranges,std::size_t(a.count)*sizeof(Range),a.out,bytes)))
    throw std::invalid_argument("FP32 norm: overlapping output");
}

void normalize(const F32Args& a,cudaStream_t stream) {
  validate(a,true);
  if(!a.rows)return;
  if(a.center_mean)normalize_rows<true><<<a.rows,k_threads,0,stream>>>(a);
  else normalize_rows<false><<<a.rows,k_threads,0,stream>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

}
