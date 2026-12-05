#include "check.h"
#include "a16_reference.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "nn/linear.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

using namespace h3;
namespace a16 = linear::a16;
namespace {

constexpr std::string_view quant_text=R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})";
struct Projection { const char* name; int n,k; };
constexpr Projection projections[]={{"attn.qkv_proj",21504,5376},{"attn.out_proj",5376,7168},
                                    {"mlp.fc1",28672,5376},{"mlp.fc2",5376,14336}};

float input(std::size_t row,int col) {
  std::uint32_t v=std::uint32_t(row*0x9e3779b9u+unsigned(col)*0x85ebca6bu+712u);
  v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;v^=v>>16;
  constexpr float gains[]={1.f,65536.f,0.001f,128.f,0.125f,4096.f,2.f,32.f};
  return (float(int(v%4093)-2046)/2048.f)*gains[row%8];
}

struct Error { double rel=0, max_row_rel=0, max_abs=0; };

Error verify(const std::vector<float>& x,const float* y,const std::int8_t* codes,
             const std::vector<float>& scale,const std::vector<__nv_bfloat16>& bias,
             int m,int n,int k) {
  double sum=0,ref_sum=0,max_row_rel=0,max_abs=0;
  std::vector<double> w(k);
  for(int ri=0;ri<8;++ri) {
    const int i=m<=8?ri:ri*(m/8)+ri;
    double sr=0,er=0;
    for(int cj=0;cj<8;++cj) {
      int j=(cj*(n/8)+ri*37+13)%n;
      for(int q=0;q<k;++q)w[q]=codes[std::size_t(j)*k+q];
      // Independent original-domain reference: undo the weight rotation, not rotate x.
      a16_reference::rotate(w);
      double ref=0;
      for(int q=0;q<k;++q)ref+=double(x[std::size_t(i)*k+q])*w[q];
      ref*=scale[j]; if(!bias.empty())ref+=float(bias[j]);
      float got=0;CUDA_CHECK(cudaMemcpy(&got,y+std::size_t(i)*n+j,sizeof(got),cudaMemcpyDeviceToHost));
      check::require(std::isfinite(got),"checkpoint nonfinite output");
      double e=double(got)-ref;er+=e*e;sr+=ref*ref;max_abs=std::max(max_abs,std::abs(e));
    }
    max_row_rel=std::max(max_row_rel,std::sqrt(er/std::max(sr,1e-30)));
    sum+=er;ref_sum+=sr;
  }
  Error e{std::sqrt(sum/std::max(ref_sum,1e-30)),max_row_rel,max_abs};
  check::require(e.rel<0.001 && e.max_row_rel<0.002,"checkpoint reference mismatch");
  return e;
}

template<class F> float mean_ms(cudaStream_t stream,F call) {
  call();call();gpu::sync_setup(stream);
  auto start=gpu::Event::create(cudaEventDefault),end=gpu::Event::create(cudaEventDefault);
  start.record(stream);for(int i=0;i<8;++i)call();end.record(stream);end.sync();
  float ms=0;CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));return ms/8;
}

Error run(const Safetensors& file,int block,Projection p,int m,bool bench,cudaStream_t stream) {
  const auto stem="blocks."+std::to_string(block)+"."+p.name;
  const auto& v=expect_tensor(file,stem+".weight",Dtype::i8,{p.n,p.k});
  expect_tensor(file,stem+".weight_scale",Dtype::f32,{p.n,1});
  const auto& quant=file.at(stem+".comfy_quant");
  check::require(std::string_view(reinterpret_cast<const char*>(quant.data),quant.bytes)==quant_text,"checkpoint H256 metadata");
  const auto scale=read_as<float>(file,stem+".weight_scale");
  check::require(std::all_of(scale.begin(),scale.end(),[](float s){return s>0.f&&std::isfinite(s);}),"checkpoint invalid scale");
  std::vector<__nv_bfloat16> bias;
  if(file.has(stem+".bias")) {
    expect_float(file,stem+".bias",{p.n});bias=read_as<__nv_bfloat16>(file,stem+".bias");
  }
  std::vector<float> x(std::size_t(m)*p.k);
  for(int i=0;i<m;++i)for(int q=0;q<p.k;++q)x[std::size_t(i)*p.k+q]=input(i,q);
  auto carve=[&](Bump& b){
    return a16::Args{.x=b.alloc<float>(x.size()),.y=b.alloc<float>(std::size_t(m)*p.n),.rows=m,
      .w={.codes=b.alloc<std::int8_t>(v.bytes),.scale=b.alloc<float>(p.n),
          .bias=bias.empty()?nullptr:b.alloc<__nv_bfloat16>(p.n),.rows=p.n,.cols=p.k,.hadamard=256},
      .w_type=CUDA_R_8I,.chunk_rows=m};
  };
  Bump bm=Bump::measure();(void)carve(bm);
  Arena mem;mem.resize(bm.bytes());auto b=Bump::over(mem.at(0),mem.capacity());auto a=carve(b);
  CUDA_CHECK(cudaMemcpyAsync(a.w.codes,v.data,v.bytes,cudaMemcpyHostToDevice,stream));
  CUDA_CHECK(cudaMemcpyAsync(a.w.scale,scale.data(),p.n*sizeof(float),cudaMemcpyHostToDevice,stream));
  CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(a.x),x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
  if(!bias.empty())CUDA_CHECK(cudaMemcpyAsync(const_cast<__nv_bfloat16*>(a.w.bias),bias.data(),p.n*sizeof(bias[0]),cudaMemcpyHostToDevice,stream));
  const auto* codes=reinterpret_cast<const std::int8_t*>(v.data);
  Error err{};
  if(!bench){
    nn::Linear lin{.w=a.w,.format=linear::Format::int8,.chunk_rows=5};
    auto measure=nn::Ctx::measure();lin.forward(measure,nn::Tensor<const float>{nullptr,m,p.k},nn::Tensor<float>{nullptr,m,p.n});
    Arena scratch;scratch.resize(measure.total_bytes());
    auto c=nn::Ctx::over(scratch.at(0),scratch.capacity(),stream);
    lin.forward(c,{static_cast<const float*>(a.x),m,p.k},{a.y,m,p.n});
    gpu::sync_download(stream);
    check::require(c.total_bytes()==measure.total_bytes(),"checkpoint scratch parity");
    err=verify(x,a.y,codes,scale,bias,m,p.n,p.k);
    std::printf("real block=%d %s M=%d N=%d K=%d scale_min=%.9g scale_max=%.9g rel_l2=%.9g max_row_rel=%.9g max_abs=%.9g PASS\n",
      block,p.name,m,p.n,p.k,*std::min_element(scale.begin(),scale.end()),*std::max_element(scale.begin(),scale.end()),err.rel,err.max_row_rel,err.max_abs);
  }else{
    Bump pm=Bump::measure();auto shape=a16::prepare_weight(pm,a.w,a.w_type,stream);
    std::uint64_t flags=0;
    const a16::Run r{.x=a.x,.y=a.y,.rows=m,.chunk_rows=m,.numerical_impl_flags=&flags};
    Bump wm=Bump::measure();a16::multiply(wm,shape,r,stream);
    Arena pw_mem,ws_mem;pw_mem.resize(pm.bytes());ws_mem.resize(wm.bytes());
    auto prepare=[&]{auto storage=Bump::over(pw_mem.at(0),pw_mem.capacity());return a16::prepare_weight(storage,a.w,a.w_type,stream);};
    auto pw=prepare();
    auto call=[&]{auto ws=Bump::over(ws_mem.at(0),ws_mem.capacity());a16::multiply(ws,pw,r,stream);};
    call();gpu::sync_download(stream);
    check::require((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_HMMA)!=0,"production Lt algorithm is not HMMA");
    // Diagnostic call outside the timed loop: no attribute-query overhead in timing.
    auto timed=r;timed.numerical_impl_flags=nullptr;
    auto execute=[&]{auto ws=Bump::over(ws_mem.at(0),ws_mem.capacity());a16::multiply(ws,pw,timed,stream);};
    const float warm=mean_ms(stream,execute);
    const float cold=mean_ms(stream,[&]{pw=prepare();execute();});
    err=verify(x,a.y,codes,scale,bias,m,p.n,p.k);
    std::printf("bench block=%d %s M=%d N=%d K=%d warm_ms=%.4f cold_ms=%.4f snapshot_bytes=%zu run_bytes=%zu operands_bytes=%zu flags=0x%llx HMMA=1 rel_l2=%.9g max_row_rel=%.9g max_abs=%.9g PASS\n",
      block,p.name,m,p.n,p.k,warm,cold,pw_mem.capacity(),ws_mem.capacity(),mem.capacity(),static_cast<unsigned long long>(flags),err.rel,err.max_row_rel,err.max_abs);
  }
  file.advise_dontneed(v.data,v.bytes);
  std::fflush(stdout);
  return err;
}

}

int main(){return check::run("nn_a16_checkpoint",[]{
  const auto path=os::env_var("H3_REF2VA_CHECKPOINT");
  if(path.empty())throw check::Skip{"set H3_REF2VA_CHECKPOINT to original Ref2VA H256 INT8 checkpoint"};
  check::require(std::filesystem::is_regular_file(path),"checkpoint path missing");
  Safetensors file(path);
  std::printf("checkpoint bytes=%llu\n",static_cast<unsigned long long>(std::filesystem::file_size(path)));
  auto stream=gpu::Stream::create();
  Error worst{};int count=0;
  for(int block=0;block<50;++block)for(auto p:projections){
    const auto e=run(file,block,p,8,false,stream);
    worst.rel=std::max(worst.rel,e.rel);worst.max_row_rel=std::max(worst.max_row_rel,e.max_row_rel);
    worst.max_abs=std::max(worst.max_abs,e.max_abs);++count;
  }
  std::printf("real projections=%d sample_cells=%d max_layer_rel=%.9g max_row_rel=%.9g max_abs=%.9g PASS\n",
      count,count*64,worst.rel,worst.max_row_rel,worst.max_abs);
  for(int m:{1024,4096})for(auto p:projections)run(file,0,p,m,true,stream);
});}
