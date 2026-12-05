#include "kernels/attn/volta.h"

#include "core/check.h"
#include "core/math.h"

#include <mma.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace h3::attn::volta {
namespace {

namespace wm = nvcuda::wmma;
constexpr int k_warps = 8, k_query = 16, k_keys = 64, k_threads = 32*k_warps;

template<int D>
union alignas(32) Tiles {
  static constexpr int ld = D+8;
  __half q[k_warps*k_query*ld];
  struct {
    __half k[k_keys*ld], v[k_keys*ld];
  } kv;
};

using Acc = wm::fragment<wm::accumulator,16,16,16,float>;
using A = wm::fragment<wm::matrix_a,16,16,16,__half,wm::row_major>;
using K = wm::fragment<wm::matrix_b,16,16,16,__half,wm::col_major>;
using V = wm::fragment<wm::matrix_b,16,16,16,__half,wm::row_major>;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
constexpr unsigned k_warp_mask = 0xffffffffu;
template<int D,int LogicalD>
__device__ void load_tile(__half* dst, View<const __half> src, int head, int begin, int rows, int length) {
  constexpr int ld=D+8;
  const bool aligned=(reinterpret_cast<std::uintptr_t>(src.data)%16==0) &&
                     src.head_stride%8==0 && src.row_stride%8==0;
  for(int i=threadIdx.x;i<rows*D/8;i+=blockDim.x) {
    const int row=i/(D/8),col=(i%(D/8))*8;
    uint4 data{};
    if(col<LogicalD && begin+row<length) {
      const auto* ptr=src.data+std::int64_t(head)*src.head_stride+std::int64_t(begin+row)*src.row_stride+col;
      if(aligned)data=*reinterpret_cast<const uint4*>(ptr);
      else {
        auto* halfs=reinterpret_cast<__half*>(&data);
#pragma unroll
        for(int j=0;j<8;++j)halfs[j]=ptr[j];
      }
    }
    *reinterpret_cast<uint4*>(dst+row*ld+col)=data;
  }
}

// SM70 accumulator coordinates are verified by the L0 fragment-load probe.
__device__ int acc_row(int lane,int i) {
  return (lane&1)+((lane&4)<<1)+((lane&16)>>2)+(i&2);
}
__device__ int acc_col(int lane,int i) {
  return (lane&2)+(lane&8)+(i&1)+(i&4);
}
__device__ unsigned pack_pair(float a,float b) {
  const __half2_raw raw=__floats2half2_rn(a,b);
  return unsigned(raw.x)|(unsigned(raw.y)<<16);
}

__device__ A probability(const Acc& p,int lane) {
  // SM70 WMMA A has 16 half elements and accumulator has 8 floats per lane.
  static_assert(A::num_elements==16 && Acc::num_elements==8);
  const unsigned lo0=pack_pair(p.x[0],p.x[1]),lo1=pack_pair(p.x[2],p.x[3]);
  const unsigned hi0=pack_pair(p.x[4],p.x[5]),hi1=pack_pair(p.x[6],p.x[7]);
  const bool second=lane&2;
  const unsigned other_lo=__shfl_xor_sync(k_warp_mask,second?lo0:lo1,2);
  const unsigned other_hi=__shfl_xor_sync(k_warp_mask,second?hi0:hi1,2);
  const unsigned pairs[4]={second?other_lo:lo0,second?lo1:other_lo,
                           second?other_hi:hi0,second?hi1:other_hi};
  A out;
#pragma unroll
  for(int i=0;i<4;++i) {
    const unsigned opposite=__shfl_xor_sync(k_warp_mask,pairs[i],8);
    const unsigned first=lane&8?opposite:pairs[i],last=lane&8?pairs[i]:opposite;
    out.x[2*i]=__ushort_as_half(first&65535u);
    out.x[2*i+1]=__ushort_as_half(first>>16);
    out.x[8+2*i]=__ushort_as_half(last&65535u);
    out.x[9+2*i]=__ushort_as_half(last>>16);
  }
  return out;
}

struct Bounds { int lo,hi,prefix; };

__device__ Bounds bounds(const Args& a,int row) {
  if(row>=a.mask.valid_queries)return {0,0,0};
  int lo=0,hi=a.mask.valid_keys,prefix=0;
  if(a.mask.ranges) {
    const auto r=a.mask.ranges[row];
    // Clamp before subtracting to avoid overflow for arbitrary device range values.
    lo=max(r.begin,a.mask.key_offset)-a.mask.key_offset;
    hi=max(r.end,a.mask.key_offset)-a.mask.key_offset;
    prefix=max(a.mask.prefix_end,a.mask.key_offset)-a.mask.key_offset;
  }
  if(a.mask.causal) {
    const int upper=max(a.mask.query_offset+row+1,a.mask.key_offset)-a.mask.key_offset;
    hi=min(hi,upper);prefix=min(prefix,upper);
  }
  return {lo,min(hi,a.mask.valid_keys),min(prefix,a.mask.valid_keys)};
}

template<bool Masked>
__device__ void softmax(Acc (&qk)[k_keys/16],float (&mx)[2],float (&sum)[2],
                        float (&alpha)[2],int start,int keys,float scale,int lane,const Bounds (&range)[2]) {
  float next[2]={mx[0],mx[1]};
#pragma unroll
  for(int j=0;j<k_keys/16;++j)
#pragma unroll
    for(int i=0;i<Acc::num_elements;++i) {
      const int row=(i>>1)&1,col=start+j*16+acc_col(lane,i);
      bool allowed=col<keys;
      if constexpr(Masked)allowed=allowed&&(col<range[row].prefix||(col>=range[row].lo&&col<range[row].hi));
      qk[j].x[i]=allowed?qk[j].x[i]*scale:-CUDART_INF_F;
      next[row]=fmaxf(next[row],qk[j].x[i]);
    }
#pragma unroll
  for(int row=0;row<2;++row) {
    next[row]=fmaxf(next[row],__shfl_xor_sync(k_warp_mask,next[row],2));
    next[row]=fmaxf(next[row],__shfl_xor_sync(k_warp_mask,next[row],8));
    alpha[row]=next[row]==-CUDART_INF_F?0.f:__expf(mx[row]-next[row]);
  }
  float add[2]={0.f,0.f};
#pragma unroll
  for(int j=0;j<k_keys/16;++j)
#pragma unroll
    for(int i=0;i<Acc::num_elements;++i) {
      const int row=(i>>1)&1;
      const float p=next[row]==-CUDART_INF_F?0.f:__expf(qk[j].x[i]-next[row]);
      qk[j].x[i]=p;add[row]+=p;
    }
#pragma unroll
  for(int row=0;row<2;++row) {
    add[row]+=__shfl_xor_sync(k_warp_mask,add[row],2);
    add[row]+=__shfl_xor_sync(k_warp_mask,add[row],8);
    sum[row]=sum[row]*alpha[row]+add[row];mx[row]=next[row];
  }
}

#endif

template<int D,int LogicalD,bool Masked>
__global__ __launch_bounds__(k_threads,1) void dense(Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  __shared__ Tiles<D> sm;
  constexpr int ld=Tiles<D>::ld;
  const int warp=threadIdx.x/32,lane=threadIdx.x%32;
  const int head=blockIdx.y,kv_head=head/(a.heads/a.kv_heads),q_begin=int(blockIdx.x)*k_warps*k_query;
  load_tile<D,LogicalD>(sm.q,a.q,head,q_begin,k_warps*k_query,a.mask.valid_queries);
  __syncthreads();
  A query[D/16];
  Acc acc[D/16];
#pragma unroll
  for(int c=0;c<D/16;++c) {
    wm::load_matrix_sync(query[c],sm.q+warp*k_query*ld+c*16,ld);
    wm::fill_fragment(acc[c],0.f);
  }
  __syncthreads();
  float mx[2]={-CUDART_INF_F,-CUDART_INF_F},sum[2]={0.f,0.f};
  Bounds range[2]{};
  if constexpr(Masked) {
#pragma unroll
    for(int i=0;i<2;++i)range[i]=bounds(a,q_begin+warp*k_query+acc_row(lane,2*i));
  }
  int key_limit=q_begin<a.mask.valid_queries?a.mask.valid_keys:0;
  if constexpr(Masked) {
    if(a.mask.causal) {
      const int last=q_begin+min(k_warps*k_query,max(0,a.mask.valid_queries-q_begin));
      key_limit=min(key_limit,max(a.mask.query_offset+last,a.mask.key_offset)-a.mask.key_offset);
    }
  }
  for(int start=0;start<key_limit;start+=k_keys) {
    load_tile<D,LogicalD>(sm.kv.k,a.k,kv_head,start,k_keys,key_limit);
    load_tile<D,LogicalD>(sm.kv.v,a.v,kv_head,start,k_keys,key_limit);
    __syncthreads();
    Acc qk[k_keys/16];
#pragma unroll
    for(int j=0;j<k_keys/16;++j)wm::fill_fragment(qk[j],0.f);
#pragma unroll
    for(int c=0;c<D/16;++c) {
#pragma unroll
      for(int j=0;j<k_keys/16;++j) {
        K k;
        wm::load_matrix_sync(k,sm.kv.k+j*16*ld+c*16,ld);
        wm::mma_sync(qk[j],query[c],k,qk[j]);
      }
    }
    float alpha[2];
    softmax<Masked>(qk,mx,sum,alpha,start,key_limit,a.scale,lane,range);
#pragma unroll
    for(int c=0;c<D/16;++c)
#pragma unroll
      for(int i=0;i<Acc::num_elements;++i)acc[c].x[i]*=alpha[(i>>1)&1];
#pragma unroll
    for(int j=0;j<k_keys/16;++j) {
      const A p=probability(qk[j],lane);
#pragma unroll
      for(int c=0;c<D/16;++c) {
        V v;
        wm::load_matrix_sync(v,sm.kv.v+j*16*ld+c*16,ld);
        wm::mma_sync(acc[c],p,v,acc[c]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for(int c=0;c<D/16;++c)
#pragma unroll
    for(int i=0;i<Acc::num_elements;++i) {
      const int row=q_begin+warp*k_query+acc_row(lane,i),col=c*16+acc_col(lane,i);
      if(row<a.queries && col<LogicalD) {
        const float denom=sum[(i>>1)&1];
        a.out.data[std::int64_t(row)*a.out.row_stride+std::int64_t(head)*a.out.head_stride+col]
            = denom==0.f?0.f:acc[c].x[i]/denom;
      }
    }
  if(a.lse&&(lane&10)==0) {
#pragma unroll
    for(int i=0;i<2;++i) {
      const int row=q_begin+warp*k_query+acc_row(lane,2*i);
      if(row<a.queries)a.lse[std::int64_t(head)*a.queries+row]=sum[i]>0.f?mx[i]+logf(sum[i]):-CUDART_INF_F;
    }
  }
#else
  (void)a;
#endif
}

template<class T>
std::size_t extent(View<T> v,int rows,int heads,int dim,bool execute) {
  if(rows==0)return 0;
  if(v.row_stride<dim || v.head_stride<dim)
    throw std::invalid_argument("volta attention: invalid view strides");
  constexpr auto limit=std::numeric_limits<std::int64_t>::max()/sizeof(T);
  if(v.row_stride>limit/std::max(rows,1) || v.head_stride>limit/std::max(heads,1))
    throw std::invalid_argument("volta attention: view extent overflow");
  const auto r=std::int64_t(rows-1)*v.row_stride,h=std::int64_t(heads-1)*v.head_stride;
  if(r>limit-h-dim)throw std::invalid_argument("volta attention: view extent overflow");
  if(rows>1&&heads>1 && v.row_stride<h+dim && v.head_stride<r+dim)
    throw std::invalid_argument("volta attention: overlapping view rows/heads");
  if(execute && (!v.data || reinterpret_cast<std::uintptr_t>(v.data)%alignof(T)))
    throw std::invalid_argument("volta attention: null/unaligned view");
  return std::size_t(r+h+dim)*sizeof(T);
}

}

void validate(const Args& a,bool execute) {
  if(a.queries<=0||a.keys<0||a.queries>std::numeric_limits<int>::max()-k_warps*k_query||
     a.keys>std::numeric_limits<int>::max()-64||a.heads<=0||a.heads>65535||
     a.kv_heads<=0||a.heads%a.kv_heads||(a.dim!=64&&a.dim!=72&&a.dim!=128)||!std::isfinite(a.scale)||a.scale<=0.f)
    throw std::invalid_argument("volta attention: invalid dense shape or scale");
  const auto& m=a.mask;
  constexpr int limit=std::numeric_limits<int>::max();
  if(m.valid_queries< -1||m.valid_queries>a.queries||m.valid_keys< -1||m.valid_keys>a.keys||
     m.query_offset<0||m.key_offset<0||m.query_offset>limit-a.queries||m.key_offset>limit-a.keys||
     m.prefix_end<0||(m.prefix_end&&!m.ranges))
    throw std::invalid_argument("volta attention: invalid mask bounds");
  const auto q=extent(a.q,a.queries,a.heads,a.dim,execute);
  const auto k=extent(a.k,a.keys,a.kv_heads,a.dim,execute);
  const auto v=extent(a.v,a.keys,a.kv_heads,a.dim,execute);
  const auto o=extent(a.out,a.queries,a.heads,a.dim,execute);
  if(execute&&(overlaps(a.q.data,q,a.out.data,o)||overlaps(a.k.data,k,a.out.data,o)||overlaps(a.v.data,v,a.out.data,o)))
    throw std::invalid_argument("volta attention: output aliases input");
  const std::size_t rb=m.ranges?std::size_t(a.queries)*sizeof(KeyRange):0;
  if(execute&&m.ranges&&(reinterpret_cast<std::uintptr_t>(m.ranges)%alignof(KeyRange)||overlaps(m.ranges,rb,a.out.data,o)))
    throw std::invalid_argument("volta attention: invalid range storage");
  if(execute&&a.lse) {
    const auto lb=std::size_t(a.heads)*a.queries*sizeof(float);
    if(reinterpret_cast<std::uintptr_t>(a.lse)%alignof(float)||
       overlaps(a.lse,lb,a.q.data,q)||overlaps(a.lse,lb,a.k.data,k)||overlaps(a.lse,lb,a.v.data,v)||
       overlaps(a.lse,lb,a.out.data,o)||overlaps(a.lse,lb,m.ranges,rb))
      throw std::invalid_argument("volta attention: invalid LSE storage");
  }
}

void attend(const Args& a,cudaStream_t stream) {
  validate(a,true);
  int device=0,major=0,minor=0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device));
  if(major!=7||minor!=0)throw std::invalid_argument("volta attention: requires SM70");
  Args args=a;
  if(args.mask.valid_queries<0)args.mask.valid_queries=a.queries;
  if(args.mask.valid_keys<0)args.mask.valid_keys=a.keys;
  const dim3 grid(1+(a.queries-1)/(k_warps*k_query),a.heads);
  const auto launch=[&]<bool Masked>() {
    switch(a.dim) {
      case 64: dense<64,64,Masked><<<grid,k_threads,0,stream>>>(args);break;
      case 72: dense<80,72,Masked><<<grid,k_threads,0,stream>>>(args);break;
      case 128:dense<128,128,Masked><<<grid,k_threads,0,stream>>>(args);break;
    }
  };
  if(args.mask.causal||args.mask.ranges||args.mask.valid_queries!=a.queries)launch.template operator()<true>();
  else launch.template operator()<false>();
  CUDA_CHECK(cudaGetLastError());
}

}
