#include "check.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "nn/linear.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace h3;
namespace a16 = linear::a16;

namespace {

template<class F> float elapsed(cudaStream_t stream, F call) {
  call();
  call();
  gpu::sync_setup(stream);
  auto start = gpu::Event::create(cudaEventDefault), end = gpu::Event::create(cudaEventDefault);
  start.record(stream);
  for (int i=0;i<8;++i) call();
  end.record(stream); end.sync();
  float ms=0;
  CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));
  return ms/8;
}

void test_chunks(cudaStream_t stream) {
  constexpr int m=1025,n=21504,k=5376,chunk=256;
  const auto in_count=std::size_t(m)*k, w_count=std::size_t(n)*k, out_count=std::size_t(m)*n;
  Arena mem;
  Bump bm=Bump::measure();
  auto carve=[&](Bump& b) {
    return a16::Args{.x=b.alloc<float>(in_count),.y=b.alloc<float>(out_count),.rows=m,
      .w={.codes=b.alloc<std::int8_t>(w_count),.scale=b.alloc<float>(n),.bias=b.alloc<__nv_bfloat16>(n),
      .rows=n,.cols=k,.hadamard=256},.w_type=CUDA_R_8I,.chunk_rows=m};
  };
  (void)carve(bm); mem.resize(bm.bytes());
  auto b=Bump::over(mem.at(0),mem.capacity()); auto args=carve(b);
  std::vector<float> x(in_count),scale(n,0.01f);
  std::vector<std::int8_t> w(w_count);
  std::vector<__nv_bfloat16> bias(n,__float2bfloat16_rn(0.25f));
  for(std::size_t i=0;i<x.size();++i)x[i]=float(int(i%23)-11)/16;
  for(std::size_t i=0;i<w.size();++i)w[i]=std::int8_t(int(i%31)-15);
  CUDA_CHECK(cudaMemcpy(const_cast<void*>(args.x),x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(args.w.codes,w.data(),w.size(),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(args.w.scale,scale.data(),scale.size()*sizeof(float),cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(args.w.bias),bias.data(),bias.size()*sizeof(bias[0]),cudaMemcpyHostToDevice));
  auto run=[&](int rows) {
    auto a=args; a.chunk_rows=rows;
    auto measure=Bump::measure(); a16::multiply(measure,a,stream);
    Arena scratch; scratch.resize(measure.bytes());
    auto call=[&]{auto ws=Bump::over(scratch.at(0),scratch.capacity());a16::multiply(ws,a,stream);
      check::require(ws.bytes()==measure.bytes(),"chunk scratch parity");};
    float ms=elapsed(stream,call);
    return std::pair{scratch.capacity(),ms};
  };
  const auto [full_bytes,full_ms]=run(m);
  std::vector<float> reference(out_count),got(out_count);
  CUDA_CHECK(cudaMemcpy(reference.data(),args.y,out_count*sizeof(float),cudaMemcpyDeviceToHost));
  const auto [chunk_bytes,chunk_ms]=run(chunk);
  CUDA_CHECK(cudaMemcpy(got.data(),args.y,out_count*sizeof(float),cudaMemcpyDeviceToHost));
  double max_abs=0,ss=0,rr=0;
  for(std::size_t i=0;i<got.size();++i){
    double e=double(got[i])-reference[i];max_abs=std::max(max_abs,std::abs(e));ss+=e*e;rr+=double(reference[i])*reference[i];
  }
  const double rel=std::sqrt(ss/std::max(rr,1e-30));
  check::require(rel<1e-5 && chunk_bytes<full_bytes,"chunked QKV parity or memory budget");
  std::printf("chunked QKV M=%d N=%d K=%d chunk=%d full_bytes=%zu chunk_bytes=%zu full_ms=%.4f chunk_ms=%.4f max_abs=%.9g rel_l2=%.9g PASS\n",
      m,n,k,chunk,full_bytes,chunk_bytes,full_ms,chunk_ms,max_abs,rel);
  Bump pm=Bump::measure(); const auto pw_shape=a16::prepare_weight(pm,args.w,args.w_type,stream);
  const a16::Run r{.x=args.x,.y=args.y,.rows=m,.chunk_rows=chunk};
  Bump wm=Bump::measure();a16::multiply(wm,pw_shape,r,stream);
  Arena weights,ws_mem;weights.resize(pm.bytes());ws_mem.resize(wm.bytes());
  auto storage=Bump::over(weights.at(0),weights.capacity());
  const auto pw=a16::prepare_weight(storage,args.w,args.w_type,stream);
  auto call=[&]{auto ws=Bump::over(ws_mem.at(0),ws_mem.capacity());a16::multiply(ws,pw,r,stream);
      check::require(ws.bytes()==wm.bytes(),"prepared workspace parity");};
  const float reuse_ms=elapsed(stream,call);
  CUDA_CHECK(cudaMemcpy(got.data(),args.y,out_count*sizeof(float),cudaMemcpyDeviceToHost));
  for(std::size_t i=0;i<got.size();++i)check::require(std::abs(double(got[i])-reference[i])<=1e-5*std::max(1.,std::abs(double(reference[i]))),"prepared parity");
  const auto chunk_result=got;
  // Change all source tensors, leaving the snapshot alive.
  CUDA_CHECK(cudaMemsetAsync(args.w.codes,0,w_count,stream));
  CUDA_CHECK(cudaMemsetAsync(args.w.scale,0,n*sizeof(float),stream));
  CUDA_CHECK(cudaMemsetAsync(const_cast<__nv_bfloat16*>(args.w.bias),0,n*sizeof(__nv_bfloat16),stream));
  call();gpu::sync_download(stream);
  CUDA_CHECK(cudaMemcpy(got.data(),args.y,out_count*sizeof(float),cudaMemcpyDeviceToHost));
  check::require(got==chunk_result,"prepared snapshot changed with original source");
  auto other=gpu::Stream::create();
  check::require(!check::error_of([&]{auto ws=Bump::over(ws_mem.at(0),ws_mem.capacity());a16::multiply(ws,pw,r,other);}).empty(),
                "prepared weight wrong stream rejected");
  storage=Bump::over(weights.at(0),weights.capacity());
  std::fill(scale.begin(),scale.end(),1.f);
  CUDA_CHECK(cudaMemcpyAsync(args.w.scale,scale.data(),n*sizeof(float),cudaMemcpyHostToDevice,stream));
  auto fresh=a16::prepare_weight(storage,args.w,args.w_type,stream);
  auto ws=Bump::over(ws_mem.at(0),ws_mem.capacity());a16::multiply(ws,fresh,r,stream);gpu::sync_download(stream);
  CUDA_CHECK(cudaMemcpy(got.data(),args.y,out_count*sizeof(float),cudaMemcpyDeviceToHost));
  check::require(std::all_of(got.begin(),got.end(),[](float v){return v==0.f;}),"reprepare must see updated tensors");
  std::printf("prepared snapshot_bytes=%zu run_bytes=%zu warm_ms=%.4f reuse/source-mutation/reprepare/stream guard PASS\n",
              weights.capacity(),ws_mem.capacity(),reuse_ms);
}

}
int main() {return check::run("nn_a16_chunk",[]{auto stream=gpu::Stream::create();test_chunks(stream);});}
