#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#if defined(R11_FA)
#include "kernel_forward.h"
#else
#include "ggml-cutlass-sm70-attention.cuh"
#include "ggml-flashinfer-sm70-attention.cuh"
extern "C" void ggml_abort(const char* file,int line,const char* fmt,...) {
  std::fprintf(stderr,"ggml abort %s:%d %s\n",file,line,fmt); std::abort();
}
void ggml_cuda_error(const char* stmt,const char*,const char*,int,const char* msg) {
  std::fprintf(stderr,"%s: %s\n",stmt,msg); std::abort();
}
#endif

void check(cudaError_t err) {
  if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
}
template<class T> struct Buffer {
  T* p=nullptr;
  explicit Buffer(std::size_t n){check(cudaMalloc(&p,n*sizeof(T)));}
  ~Buffer(){cudaFree(p);}
  Buffer(const Buffer&)=delete;
  Buffer& operator=(const Buffer&)=delete;
};
float value(std::size_t i,unsigned seed) {
  unsigned v=unsigned(i)^seed;
  v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;v^=v>>16;
  return float(int(v%4093)-2046)/1024.f;
}
#if defined(R11_FA)
template<int Q,int K,int D>
void fa(const half* q,const half* k,const half* v,half* out,float* lse,int sq,int sk,int h,int kv,int d,bool causal,float scale){
  using A=AttentionKernel<cutlass::half_t,cutlass::arch::Sm70,true,Q,K,D,false,false,DefaultToBatchHook,true>;
  typename A::Params p{};
  p.query_ptr=reinterpret_cast<cutlass::half_t*>(const_cast<half*>(q));
  p.key_ptr=reinterpret_cast<cutlass::half_t*>(const_cast<half*>(k));
  p.value_ptr=reinterpret_cast<cutlass::half_t*>(const_cast<half*>(v));
  p.output_ptr=reinterpret_cast<cutlass::half_t*>(out);
  p.logsumexp_ptr=lse;p.scale=scale;p.num_heads=h;p.num_batches=1;p.head_dim=d;p.head_dim_value=d;
  p.num_queries=sq;p.num_keys=sk;p.num_keys_absolute=sk;p.kv_head_ratio=h/kv;
  p.custom_mask_type=causal?A::CausalFromBottomRight:A::NoCustomMask;
  p.q_strideM=d;p.k_strideM=d;p.v_strideM=d;p.o_strideM=d;
  p.q_strideH=sq*d;p.k_strideH=sk*d;p.v_strideH=sk*d;
  p.q_strideB=std::int64_t(h)*sq*d;p.k_strideB=p.v_strideB=std::int64_t(kv)*sk*d;
  if(!A::check_supported(p))throw std::runtime_error("FA params unsupported");
  const int smem=sizeof(typename A::SharedStorage);
  if(smem>48*1024)check(cudaFuncSetAttribute(attention_kernel_batched_impl<A>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
  attention_kernel_batched_impl<A><<<p.getBlocksGrid(),p.getThreadsGrid(),smem>>>(p);
  check(cudaGetLastError());
}
#endif
void run(int sq,int sk,int h,int kv,int d,bool causal,int mode) {
  const std::size_t nq=std::size_t(sq)*h*d,nk=std::size_t(sk)*kv*d;
  const int ls=(sq+31)/32*32;
  std::vector<half> q(nq),k(nk),v(nk);
  for(std::size_t i=0;i<nq;++i)q[i]=__float2half(value(i,17));
  for(std::size_t i=0;i<nk;++i){k[i]=__float2half(value(i,31));v[i]=__float2half(value(i,73));}
  Buffer<half> dq(nq),dk(nk),dv(nk),out(nq);Buffer<float> lse(std::size_t(h)*ls);
  check(cudaMemcpy(dq.p,q.data(),nq*2,cudaMemcpyHostToDevice));
  check(cudaMemcpy(dk.p,k.data(),nk*2,cudaMemcpyHostToDevice));
  check(cudaMemcpy(dv.p,v.data(),nk*2,cudaMemcpyHostToDevice));
  const float scale=1/std::sqrt(float(d));
  auto call=[&] {
#if defined(R11_FA)
    if(d==64)fa<64,64,64>(dq.p,dk.p,dv.p,out.p,lse.p,sq,sk,h,kv,d,causal,scale);
    else fa<32,128,128>(dq.p,dk.p,dv.p,out.p,lse.p,sq,sk,h,kv,d,causal,scale);
#else
    if(causal||h!=kv||d!=128)throw std::runtime_error("unsupported GGML direct params");
    if(mode==0) {
      ggml_cuda_cutlass_sm70_attention_params a{dq.p,dk.p,dv.p,out.p,sq,sk,h,1,scale,64,128,
        d,std::int64_t(sq)*d,std::int64_t(sq)*h*d,d,std::int64_t(sk)*d,std::int64_t(sk)*h*d,
        d,std::int64_t(sk)*d,std::int64_t(sk)*h*d,d,std::int64_t(sq)*d,std::int64_t(sq)*h*d};
      ggml_cuda_cutlass_sm70_attention(a,nullptr);
    }else{
      if(sq!=sk)throw std::runtime_error("FlashInfer requires equal lengths");
      ggml_cuda_flashinfer_sm70_attention_params a{dq.p,dk.p,dv.p,out.p,sq,h,1,scale,
        d,std::int64_t(sq)*d,std::int64_t(sq)*h*d,d,std::int64_t(sk)*d,std::int64_t(sk)*h*d,
        d,std::int64_t(sk)*d,std::int64_t(sk)*h*d,d,std::int64_t(sq)*d,std::int64_t(sq)*h*d};
      ggml_cuda_flashinfer_sm70_attention(a,nullptr);
    }
#endif
  };
  call();call();check(cudaStreamSynchronize(nullptr));
  cudaEvent_t a,b;check(cudaEventCreate(&a));check(cudaEventCreate(&b));check(cudaEventRecord(a));
  for(int i=0;i<3;++i)call();
  check(cudaEventRecord(b));check(cudaEventSynchronize(b));float ms=0;check(cudaEventElapsedTime(&ms,a,b));ms/=3;
  check(cudaEventDestroy(a));check(cudaEventDestroy(b));
  double err=0,norm=0,maxabs=0,lse_err=0;int cells=0;
  for(int head:{0,h-1})for(int row:{0,sq/2,sq-1}) {
    const int kh=head/(h/kv),valid=causal?std::clamp(row+sk-sq+1,0,sk):sk;
    std::vector<double> scores(valid),ref(d,0.);
    double max=-INFINITY,sum=0;
    for(int j=0;j<valid;++j){
      double dot=0;for(int c=0;c<d;++c)dot+=double(float(q[(std::size_t(head)*sq+row)*d+c]))*float(k[(std::size_t(kh)*sk+j)*d+c]);
      scores[j]=dot*scale;max=std::max(max,scores[j]);
    }
    for(int j=0;j<valid;++j){double p=std::exp(scores[j]-max);sum+=p;
      for(int c=0;c<d;++c)ref[c]+=p*float(v[(std::size_t(kh)*sk+j)*d+c]);}
    std::vector<half> got(d);check(cudaMemcpy(got.data(),out.p+(std::size_t(head)*sq+row)*d,d*2,cudaMemcpyDeviceToHost));
    for(int c=0;c<d;++c){double target=sum?ref[c]/sum:0,delta=float(got[c])-target;
      if(!std::isfinite(delta))throw std::runtime_error("nonfinite output");err+=delta*delta;norm+=target*target;maxabs=std::max(maxabs,std::abs(delta));++cells;}
#if defined(R11_FA)
    float l;check(cudaMemcpy(&l,lse.p+std::size_t(head)*ls+row,sizeof(l),cudaMemcpyDeviceToHost));
    if(sum)lse_err=std::max(lse_err,std::abs(l-max-std::log(sum)));
    else if(l!=-INFINITY)throw std::runtime_error("empty row LSE not -inf");
#endif
  }
  const double rel=std::sqrt(err/std::max(norm,1e-30));
  std::printf("backend=%s Sq=%d Sk=%d H=%d KV=%d D=%d causal=%d cells=%d ms=%.4f rel=%.9g abs=%.9g lse_err=%.9g\n",
#if defined(R11_FA)
    "fa-cutlass",
#else
    mode==0?"ggml-cutlass":"ggml-flashinfer",
#endif
    sq,sk,h,kv,d,causal,cells,ms,rel,maxabs,lse_err);
  std::fflush(stdout);
  if(rel>0.003||lse_err>0.002)throw std::runtime_error("reference mismatch");
}
int main(){
  try {
#if defined(R11_FA)
    run(67,131,4,2,128,false,0);
    run(67,131,4,2,128,true,0);
    run(63,95,4,2,64,true,0);
    run(63,95,4,2,72,false,0);
    run(4096,4096,56,56,128,false,0);
    run(16384,16384,14,14,128,false,0);
#else
    run(67,131,3,3,128,false,0);
    for(int mode:{0,1}){
      run(193,193,3,3,128,false,mode);
      run(4096,4096,56,56,128,false,mode);
      run(16384,16384,14,14,128,false,mode);
    }
#endif
    std::puts("R11V PASS");
  }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
