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
template<class T>
struct HostView {
  std::vector<T> data;
  std::int64_t rs,hs;
  int rows,heads,dim;
  HostView(int r,int h,int d,bool token_major,bool padded):rows(r),heads(h),dim(d) {
    if(token_major) {hs=d+(padded?1:0);rs=hs*h+(padded?3:0);}
    else {rs=d+(padded?3:0);hs=rs*r+(padded?1:0);}
    data.resize(std::size_t(rows-1)*rs+std::size_t(heads-1)*hs+dim);
  }
  std::size_t index(int h,int row,int d) const {return std::size_t(h)*hs+std::size_t(row)*rs+d;}
  T& at(int h,int row,int d){return data[index(h,row,d)];}
};

void run(int sq,int sk,int heads,cudaStream_t stream,int kv=0,int d=128,bool padded=false,bool wide=false) {
  if(!kv)kv=heads;
  HostView<__half> q(sq,heads,d,padded,padded),k(sk,kv,d,false,padded),v(sk,kv,d,padded,padded);
  HostView<float> out(sq,heads,d,padded,padded);
  if(padded) {
    for(auto* view:{&q,&k,&v})std::fill(view->data.begin(),view->data.end(),__float2half_rn(60000.f));
  }
  std::fill(out.data.begin(),out.data.end(),-12345.f);
  std::vector<bool> live(out.data.size(),false);
  for(int h=0;h<heads;++h)for(int row=0;row<sq;++row)for(int c=0;c<d;++c) {
    float x=value((std::size_t(h)*sq+row)*d+c,17);
    if(wide)x*=row%4==0?0.f:(row%4==1?256.f:(row%4==2?1.f:1.f/65536.f));
    q.at(h,row,c)=__float2half_rn(x);live[out.index(h,row,c)]=true;
  }
  for(int h=0;h<kv;++h)for(int row=0;row<sk;++row)for(int c=0;c<d;++c) {
    const auto i=(std::size_t(h)*sk+row)*d+c;
    k.at(h,row,c)=__float2half_rn(value(i,31)*(wide?64.f:1.f));
    v.at(h,row,c)=__float2half_rn(value(i,73)*(wide?16384.f:1.f));
  }
  auto carve=[&](Bump& b){
    return va::Args{.q={b.alloc<__half>(q.data.size()),q.rs,q.hs},
      .k={b.alloc<__half>(k.data.size()),k.rs,k.hs},.v={b.alloc<__half>(v.data.size()),v.rs,v.hs},
      .out={b.alloc<float>(out.data.size()),out.rs,out.hs},.queries=sq,.keys=sk,.heads=heads,.kv_heads=kv,
      .dim=d,.scale=1/std::sqrt(float(d))};
  };
  auto bm=Bump::measure();(void)carve(bm);
  Arena mem;mem.resize(bm.bytes());auto b=Bump::over(mem.at(0),mem.capacity());auto a=carve(b);
  CUDA_CHECK(cudaMemcpy(const_cast<__half*>(a.q.data),q.data.data(),q.data.size()*2,cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(const_cast<__half*>(a.k.data),k.data.data(),k.data.size()*2,cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(const_cast<__half*>(a.v.data),v.data.data(),v.data.size()*2,cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(a.out.data,out.data.data(),out.data.size()*sizeof(float),cudaMemcpyHostToDevice));
  auto call=[&]{va::attend(a,stream);};
  call();call();gpu::sync_setup(stream);
  auto start=gpu::Event::create(cudaEventDefault),end=gpu::Event::create(cudaEventDefault);
  start.record(stream);for(int i=0;i<3;++i)call();end.record(stream);end.sync();
  float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));ms/=3;
  double err=0,norm=0,max_abs=0;int cells=0;
  const bool full=sq<200&&sk<200;
  const int nh=full?heads:2,nr=full?sq:3;
  for(int hh=0;hh<nh;++hh)for(int rr=0;rr<nr;++rr) {
    const int h=full?hh:(hh==0?0:heads-1),row=full?rr:(rr==0?0:(rr==1?sq/2:sq-1)),kh=h/(heads/kv);
    std::vector<double> score(sk),ref(d,0.);
    double mx=-INFINITY,sum=0;
    for(int j=0;j<sk;++j) {
      double dot=0;for(int c=0;c<d;++c)dot+=double(float(q.at(h,row,c)))*float(k.at(kh,j,c));
      score[j]=dot*a.scale;mx=std::max(mx,score[j]);
    }
    for(int j=0;j<sk;++j) {
      const double p=std::exp(score[j]-mx);sum+=p;
      for(int c=0;c<d;++c)ref[c]+=p*float(v.at(kh,j,c));
    }
    std::vector<float> got(d);
    CUDA_CHECK(cudaMemcpy(got.data(),a.out.data+out.index(h,row,0),d*sizeof(float),cudaMemcpyDeviceToHost));
    for(int c=0;c<d;++c) {
      const double target=ref[c]/sum,delta=got[c]-target;
      check::require(std::isfinite(delta),"nonfinite dense attention");
      err+=delta*delta;norm+=target*target;max_abs=std::max(max_abs,std::abs(delta));++cells;
    }
  }
  const double rel=std::sqrt(err/std::max(norm,1e-30));
  std::printf("native Sq=%d Sk=%d H=%d KV=%d D=%d padded=%d wide=%d cells=%d ms=%.4f rel=%.9g abs=%.9g arena=%zu\n",
              sq,sk,heads,kv,d,padded,wide,cells,ms,rel,max_abs,mem.capacity());
  std::fflush(stdout);
  check::require(rel<0.003&&max_abs<0.003*(wide?32768.:1.),"dense FP64 reference mismatch");
  if(padded) {
    CUDA_CHECK(cudaMemcpy(out.data.data(),a.out.data,out.data.size()*sizeof(float),cudaMemcpyDeviceToHost));
    for(std::size_t i=0;i<live.size();++i)if(!live[i])check::require(out.data[i]==-12345.f,"attention overwrote output padding");
  }
  auto bad=a;bad.out.data=reinterpret_cast<float*>(const_cast<__half*>(a.q.data));
  check::require(!check::error_of([&]{va::validate(bad,true);}).empty(),"output alias rejected");
  bad=a;bad.kv_heads=heads+1;
  check::require(!check::error_of([&]{va::validate(bad,false);}).empty(),"invalid GQA ratio rejected");
  bad=a;bad.dim=71;
  check::require(!check::error_of([&]{va::validate(bad,false);}).empty(),"invalid dimension rejected");
  bad=a;bad.q.row_stride=d-1;
  check::require(!check::error_of([&]{va::validate(bad,false);}).empty(),"undersized stride rejected");
  if(sq>1&&heads>1) {
    bad=a;bad.q.row_stride=d;bad.q.head_stride=d;
    check::require(!check::error_of([&]{va::validate(bad,false);}).empty(),"overlapping rows and heads rejected");
  }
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
  run(67,131,4,stream,2,64,true,true);
  run(63,95,4,stream,2,72,true,false);
  run(17,129,8,stream,1,128,true,true);
  run(4096,4096,64,stream,8,128);
  run(4096,4096,16,stream,16,72);
  run(4096,4096,32,stream,32,64);
});}
