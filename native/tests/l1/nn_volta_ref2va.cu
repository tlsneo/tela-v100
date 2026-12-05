#include "a16_checkpoint_test.h"
#include "core/config.h"
#include "kernels/attn/volta_prepare.h"
#include "nn/attention_f32.h"
#include "nn/norm_f32.h"
#include "nn/mlp.h"
#include "volta_pipeline_reference.h"

#include <thread>

using namespace h3;
namespace vr=volta_reference;

namespace {
constexpr int hidden=model::hidden,heads=model::heads,dim=model::head_dim,pairs=48,ff=model::ffn,inner=heads*dim,width=3*inner;
constexpr float eps=model::eps;
constexpr std::string_view quant_text=R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})";

template<class T>
T* upload(Bump& b,std::span<const T> data) {
  auto* p=b.alloc<T>(data.size());
  if(b.base&&!data.empty())CUDA_CHECK(cudaMemcpy(p,data.data(),data.size_bytes(),cudaMemcpyHostToDevice));
  return p;
}
template<class T>
T* upload(Bump& b,const std::vector<T>& data) {return upload(b,std::span<const T>(data));}

struct Projection {
  int n,k;
  const TensorView& weights;
  std::vector<float> scale;
  std::vector<__nv_bfloat16> bias;
  Projection(const Safetensors& f,std::string stem,int n_,int k_):
      n(n_),k(k_),weights(expect_tensor(f,stem+".weight",Dtype::i8,{n,k})) {
    const auto& quant=f.at(stem+".comfy_quant");
    check::require(std::string_view(reinterpret_cast<const char*>(quant.data),quant.bytes)==quant_text,"H256 metadata");
    expect_tensor(f,stem+".weight_scale",Dtype::f32,{n,1});
    scale=read_as<float>(f,stem+".weight_scale");
    for(float x:scale)check::require(x>0&&std::isfinite(x),"invalid real scale");
    if(f.has(stem+".bias")){expect_float(f,stem+".bias",{n});bias=read_as<__nv_bfloat16>(f,stem+".bias");}
  }
  nn::Linear device(Bump& b,int chunk) const {
    auto* codes=upload(b,std::span<const std::int8_t>(reinterpret_cast<const std::int8_t*>(weights.data),weights.bytes));
    auto* ds=upload(b,scale);
    auto* db=bias.empty()?nullptr:upload(b,bias);
    return {.w={.codes=codes,.scale=ds,.bias=db,.rows=n,.cols=k,.hadamard=256},
      .format=linear::Format::int8,.chunk_rows=chunk};
  }
  std::vector<double> reference(std::vector<double> x) const {
    check::require(x.size()==std::size_t(k),"reference input width");
    a16_reference::rotate(x);
    const auto* w=reinterpret_cast<const std::int8_t*>(weights.data);
    std::vector<double> y(n);
    // Independent FP64 ConvRot math and original signed codes/scales.
    constexpr int workers=16;
    std::vector<std::jthread> pool;
    for(int t=0;t<workers;++t)pool.emplace_back([&,t]{
      for(int j=t*n/workers;j<(t+1)*n/workers;++j) {
        double sum=0;
        const auto* row=w+std::size_t(j)*k;
        for(int c=0;c<k;++c)sum+=double(row[c])*x[c];
        y[j]=sum*double(scale[j])+(bias.empty()?0.:float(bias[j]));
      }
    });
    pool.clear();
    return y;
  }
};

std::vector<__nv_bfloat16> norm_weight(const Safetensors& f,const std::string& name,int n) {
  expect_float(f,name,{n});auto out=read_as<__nv_bfloat16>(f,name);
  for(auto x:out)check::require(std::isfinite(float(x)),"nonfinite norm weight");
  return out;
}
struct Error {
  double err=0.,ref=0.,max_abs=0.;
  std::size_t cells=0;
  void add(double got,double expected) {
    const double e=got-expected;
    check::require(std::isfinite(e),"nonfinite real pipeline output");
    err+=e*e;ref+=expected*expected;max_abs=std::max(max_abs,std::abs(e));++cells;
  }
  double rel()const{return std::sqrt(err/std::max(ref,1e-30));}
};

void run(const Safetensors& f,int block,int rows,cudaStream_t stream) {
  const std::string stem="blocks."+std::to_string(block)+".";
  const Projection qkv(f,stem+"attn.qkv_proj",width,hidden),out(f,stem+"attn.out_proj",hidden,inner),
      fc1(f,stem+"mlp.fc1",2*ff,hidden),fc2(f,stem+"mlp.fc2",hidden,ff);
  const auto n1=norm_weight(f,stem+"norm1.weight",hidden),n2=norm_weight(f,stem+"norm2.weight",hidden),
      qw=norm_weight(f,stem+"attn.q_norm.weight",dim),kw=norm_weight(f,stem+"attn.k_norm.weight",dim);
  const int split=rows/2,chunk=std::min(rows,1024);
  const std::size_t cells=std::size_t(rows)*hidden;
  const std::vector<int> samples=rows<=3?std::vector<int>{0,1,2}:std::vector<int>{0,split,rows-1};
  const std::vector<norm::Range> ranges={{0,split,0},{split,rows,1}};
  std::vector<float> input(cells),table(12*hidden);
  std::vector<__nv_bfloat16> rope(std::size_t(rows)*pairs*4);
  for(int r=0;r<rows;++r)for(int c=0;c<hidden;++c)
    input[std::size_t(r)*hidden+c]=a16_checkpoint_test::input(r,c);
  for(int mod=0;mod<2;++mod)for(int slot=0;slot<6;++slot)for(int c=0;c<hidden;++c)
    table[(mod*6+slot)*hidden+c]=.1f*a16_checkpoint_test::input(slot+mod*8,c)/
       (slot==1?65536.f:slot==3?128.f:slot==4?.125f:slot==5?4096.f:1.f);
  for(int r=0;r<rows;++r)for(int j=0;j<pairs;++j) {
    const double angle=.03*r+.07*j;auto* m=rope.data()+(std::size_t(r)*pairs+j)*4;
    m[0]=m[3]=__float2bfloat16_rn(float(std::cos(angle)));
    m[2]=__float2bfloat16_rn(float(std::sin(angle)));m[1]=__float2bfloat16_rn(-float(m[2]));
  }
  struct Device {
    float *x,*lse,*mid;
    nn::AttentionF32 a;
    nn::Mlp mlp;
    nn::NormF32 n1,n2;
    nn::GateF32 g1,g2;
    nn::AttentionF32::Options o;
  };
  auto carve=[&](Bump& b){
    auto* x=upload(b,input);auto* t=upload(b,table);auto* r=upload(b,ranges);
    auto* w1=upload(b,n1);auto* w2=upload(b,n2);auto* q=upload(b,qw);auto* k=upload(b,kw);
    auto* rot=upload(b,rope);auto* lse=b.alloc<float>(std::size_t(rows)*heads);
    auto* mid=b.alloc<float>(samples.size()*hidden);
    auto norm=[&](auto* w,int off){
      return nn::NormF32{.weight=w,.eps=eps,.shift=t?t+off*hidden:nullptr,.scale=t?t+(off+1)*hidden:nullptr,
        .ranges=r,.count=2,.stride=6*hidden,.mods=2};
    };
    auto gate=[&](int off){
      return nn::GateF32{.h={x,rows,hidden},.scale=t?t+off*hidden:nullptr,.stride=6*hidden,.ranges=r,.count=2};
    };
    return Device{x,lse,mid,
      {.qkv=qkv.device(b,chunk),.out=out.device(b,chunk),.heads=heads,.kv_heads=heads,.dim=dim,.rope_pairs=pairs,
        .q_norm=q,.k_norm=k,.eps=eps},
      {.fc1=fc1.device(b,chunk),.fc2=fc2.device(b,chunk),.chunk_rows=chunk},
      norm(w1,0),norm(w2,3),gate(2),gate(5),{.rope=rot,.lse=lse}};
  };
  auto bm=Bump::measure();carve(bm);Arena mem;mem.resize(bm.bytes());
  auto b=Bump::over(mem.at(0),mem.capacity());const auto d=carve(b);
  const nn::Tensor<float> x{d.x,rows,hidden};
  auto forward=[&](nn::Ctx& c,bool capture){
    {auto scope=c.scope();d.a.add_to(c,d.n1(c,x),d.g1,d.o);}
    if(capture)for(std::size_t i=0;i<samples.size();++i)
      CUDA_CHECK(cudaMemcpyAsync(d.mid+i*hidden,d.x+std::size_t(samples[i])*hidden,hidden*4,cudaMemcpyDeviceToDevice,stream));
    {auto scope=c.scope();d.mlp.add_to(c,d.n2(c,x),d.g2);}
  };
  auto m=nn::Ctx::measure();forward(m,false);Arena scratch;scratch.resize(m.total_bytes());
  auto execute=[&](bool capture){
    auto c=nn::Ctx::over(scratch.at(0),scratch.capacity(),stream);forward(c,capture);
    check::require(c.total_bytes()==m.total_bytes(),"real pipeline scratch mismatch");
  };
  auto reset=[&]{CUDA_CHECK(cudaMemcpy(d.x,input.data(),cells*4,cudaMemcpyHostToDevice));};
  execute(false);gpu::sync_setup(stream);
  float ms=0;
  for(int i=0;i<3;++i) {
    reset();auto start=gpu::Event::create(cudaEventDefault),end=gpu::Event::create(cudaEventDefault);
    start.record(stream);execute(false);end.record(stream);end.sync();
    float t=0;CUDA_CHECK(cudaEventElapsedTime(&t,start,end));ms+=t/3;
  }
  std::vector<float> got(cells),replay(cells),mid(samples.size()*hidden),lse(std::size_t(rows)*heads);
  CUDA_CHECK(cudaMemcpy(got.data(),d.x,cells*4,cudaMemcpyDeviceToHost));
  reset();execute(true);gpu::sync_download(stream);
  CUDA_CHECK(cudaMemcpy(replay.data(),d.x,cells*4,cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(mid.data(),d.mid,mid.size()*4,cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(lse.data(),d.lse,lse.size()*4,cudaMemcpyDeviceToHost));
  check::require(got==replay,"real pipeline replay mismatch");
  for(float v:got)check::require(std::isfinite(v),"nonfinite real output");
  for(float v:lse)check::require(std::isfinite(v),"nonfinite real LSE");
  std::printf("real pipeline block=%d rows=%d ms=%.4f weights_and_operands=%zu scratch=%zu finite_cells=%zu replay=exact\n",
      block,rows,ms,mem.capacity(),scratch.capacity(),cells);
  std::fflush(stdout);

  // Check ungated projection outputs directly, avoiding cancellation when the
  // residual magnitude is much larger than the update. This diagnostic replay
  // is outside the timed measurement, and uses an independent scratch arena.
  std::vector<float> adelta(samples.size()*hidden),mdelta(samples.size()*hidden);
  {
    reset();Arena projected;projected.resize(cells*4);
    nn::Tensor<float> y{reinterpret_cast<float*>(projected.at(0)),rows,hidden};
    auto separate=[&](nn::Ctx& c,bool mlp){
      auto scope=c.scope();
      if(mlp)d.mlp.forward(c,d.n2(c,x),y);
      else d.a.forward(c,d.n1(c,x),y,d.o);
      nn::add_gated(c,mlp?d.g2:d.g1,y);
    };
    auto cm=nn::Ctx::measure();separate(cm,false);separate(cm,true);
    Arena work;work.resize(cm.total_bytes());
    auto stage=[&](bool mlp,std::vector<float>& delta){
      auto c=nn::Ctx::over(work.at(0),work.capacity(),stream);separate(c,mlp);
      gpu::sync_download(stream);
      for(std::size_t j=0;j<samples.size();++j)
        CUDA_CHECK(cudaMemcpy(delta.data()+j*hidden,y.data+std::size_t(samples[j])*hidden,hidden*4,cudaMemcpyDeviceToHost));
    };
    stage(false,adelta);stage(true,mdelta);
    CUDA_CHECK(cudaMemcpy(replay.data(),d.x,cells*4,cudaMemcpyDeviceToHost));
    check::require(got==replay,"separate forward/gate differs from add_to");
  }

  // Full independent QKV for small cases. Production: use GPU projections for
  // unsampled rows only; replace three full rows by independent FP64 QKV.
  // Retain actual packed Q/K as a separate oracle for the FP32 softmax itself.
  const vr::Shape shape{rows,heads,heads,dim};
  std::vector<double> raw(std::size_t(rows)*width);
  std::vector<float> packed_q(std::size_t(rows)*inner),packed_k(packed_q.size());
  {
    reset();
    Arena cap;cap.resize(std::size_t(rows)*width*4);
    auto* p=reinterpret_cast<float*>(cap.at(0));
    auto capture=[&](nn::Ctx& c){auto scope=c.scope();d.a.qkv.forward(c,d.n1(c,x),{p,rows,width});};
    auto cm=nn::Ctx::measure();capture(cm);Arena work;work.resize(cm.total_bytes());
    auto c=nn::Ctx::over(work.at(0),work.capacity(),stream);capture(c);gpu::sync_download(stream);
    std::vector<float> tmp(raw.size());CUDA_CHECK(cudaMemcpy(tmp.data(),p,tmp.size()*4,cudaMemcpyDeviceToHost));
    std::copy(tmp.begin(),tmp.end(),raw.begin());
    auto carve_pack=[&](Bump& b){
      return attn::volta::Prepare{.qkv=p,.q=b.alloc<__half>(packed_q.size()),.k=b.alloc<__half>(packed_q.size()),
        .v=b.alloc<__half>(packed_q.size()),.v_peak=b.alloc<float>(heads),.q_norm=d.a.q_norm,
        .k_norm=d.a.k_norm,.rope=d.o.rope,.rows=rows,.heads=heads,.kv_heads=heads,.dim=dim,.rope_pairs=pairs,.eps=eps};
    };
    auto pm=Bump::measure();carve_pack(pm);Arena pack;pack.resize(pm.bytes());
    auto pb=Bump::over(pack.at(0),pack.capacity());const auto a=carve_pack(pb);
    attn::volta::prepare(a,stream);gpu::sync_download(stream);
    std::vector<__half> halfs(packed_q.size());
    auto copy_half=[&](const __half* src,std::vector<float>& dst){
      CUDA_CHECK(cudaMemcpy(halfs.data(),src,halfs.size()*2,cudaMemcpyDeviceToHost));
      std::transform(halfs.begin(),halfs.end(),dst.begin(),[](__half v){return float(v);});
    };
    copy_half(a.q,packed_q);copy_half(a.k,packed_k);
  }
  auto norm_ref=[&](int r,int slot,std::span<const double> z,const auto& w){
    const auto* t=table.data()+(6*(r<split?0:1)+slot)*hidden;
    return vr::normalize(z,w.data(),eps,t,t+hidden);
  };
  auto input_row=[&](int r){auto it=input.begin()+std::size_t(r)*hidden;return std::vector<double>(it,it+hidden);};
  Error qerr;
  for(int r:samples) {
    const auto q=qkv.reference(norm_ref(r,0,input_row(r),n1));
    auto* dst=raw.data()+std::size_t(r)*width;
    for(int i=0;i<width;++i)qerr.add(dst[i],q[i]);
    std::copy(q.begin(),q.end(),dst);
  }
  for(int r=0;r<rows;++r)for(int h=0;h<2*heads;++h)
    vr::qk({raw.data()+std::size_t(r)*width+h*dim,dim},h<heads?qw.data():kw.data(),eps,
        rope.data()+std::size_t(r)*pairs*4,pairs);
  Error aerr,merr,finalerr,qkerr,logiterr;
  double lse_abs=0,lse_kernel_abs=0,lse_kernel_rel=0,logit_rel=0,logit_norm_rel=0;
  for(int r=0;r<rows;++r)for(int i=0;i<inner;++i) {
    qkerr.add(packed_q[std::size_t(r)*inner+i],raw[std::size_t(r)*width+i]);
    qkerr.add(packed_k[std::size_t(r)*inner+i],raw[std::size_t(r)*width+inner+i]);
  }
  for(std::size_t j=0;j<samples.size();++j) {
    const int r=samples[j],mod=r<split?0:1;const auto* t=table.data()+mod*6*hidden;
    auto initial=input_row(r);std::vector<double> lref(heads);
    const auto delta=out.reference(vr::attention_row(raw,shape,r,1/std::sqrt(float(dim)),lref,[](int,int){return true;}));
    auto after=initial;
    for(int i=0;i<hidden;++i) {
      after[i]+=double(t[2*hidden+i])*delta[i];
      aerr.add(adelta[j*hidden+i],delta[i]);
      check::require(mid[j*hidden+i]==std::fma(adelta[j*hidden+i],t[2*hidden+i],float(initial[i])),
          "attention gate/residual rounding mismatch");
    }
    const auto pre=fc1.reference(norm_ref(r,3,after,n2));
    std::vector<double> sw(ff);for(int i=0;i<ff;++i)sw[i]=pre[i]/(1+std::exp(-pre[i]))*pre[ff+i];
    const auto md=fc2.reference(std::move(sw));
    for(int i=0;i<hidden;++i) {
      const double expected=double(t[5*hidden+i])*md[i];
      const double g=got[std::size_t(r)*hidden+i];
      merr.add(mdelta[j*hidden+i],md[i]);
      check::require(g==std::fma(mdelta[j*hidden+i],t[5*hidden+i],mid[j*hidden+i]),
          "MLP gate/residual rounding mismatch");
      finalerr.add(g,after[i]+expected);
    }
    for(int h=0;h<heads;++h) {
      const double scale=1/std::sqrt(float(dim));
      std::vector<double> scores(rows);
      double mx=-INFINITY,logit_diff=0,logit_peak=1.;
      const auto* q=packed_q.data()+std::size_t(r)*inner+h*dim;
      const auto* rq=raw.data()+std::size_t(r)*width+h*dim;
      double qnorm=0;for(int c=0;c<dim;++c)qnorm+=rq[c]*rq[c];
      for(int k=0;k<rows;++k) {
        const auto* pk=packed_k.data()+std::size_t(k)*inner+h*dim;
        const auto* rk=raw.data()+std::size_t(k)*width+inner+h*dim;
        double exact=0,ref=0,knorm=0;
        for(int c=0;c<dim;++c){exact+=double(q[c])*pk[c];ref+=rq[c]*rk[c];knorm+=rk[c]*rk[c];}
        scores[k]=exact*scale;mx=std::max(mx,scores[k]);
        logit_diff=std::max(logit_diff,std::abs(scores[k]-ref*scale));
        logit_peak=std::max(logit_peak,std::abs(ref*scale));
        logiterr.add(scores[k],ref*scale);
        // Dot-product cancellation can make an individual logit's relative
        // error arbitrarily large. Normalize its perturbation by operand norms.
        logit_norm_rel=std::max(logit_norm_rel,std::abs(exact-ref)/std::max(1e-30,std::sqrt(qnorm*knorm)));
      }
      double sum=0;for(double z:scores)sum+=std::exp(z-mx);
      const double exact_lse=mx+std::log(sum),gpu_lse=lse[std::size_t(h)*rows+r];
      const double kerr=std::abs(gpu_lse-exact_lse),e2e=std::abs(gpu_lse-lref[h]);
      lse_abs=std::max(lse_abs,e2e);lse_kernel_abs=std::max(lse_kernel_abs,kerr);
      lse_kernel_rel=std::max(lse_kernel_rel,kerr/std::max(1.,std::abs(exact_lse)));
      logit_rel=std::max(logit_rel,logit_diff/logit_peak);
      // logsumexp is 1-Lipschitz in the maximum absolute logit perturbation.
      check::require(e2e<=logit_diff+kerr+1e-7,"end-to-end LSE exceeds logit perturbation bound");
    }
  }
  std::printf("real reference block=%d rows=%d independently_projected_rows=%zu qkv_rel=%.9g qkv_cells=%zu attn_projection_rel=%.9g mlp_projection_rel=%.9g final_rel=%.9g max_lse_abs=%.9g packed_lse_abs=%.9g packed_lse_rel=%.9g qk_rel=%.9g logit_rel=%.9g logit_norm_rel=%.9g logit_peak_rel=%.9g output_cells=%zu gate_fma=exact\n",
      block,rows,samples.size(),qerr.rel(),qerr.cells,aerr.rel(),merr.rel(),finalerr.rel(),lse_abs,lse_kernel_abs,lse_kernel_rel,qkerr.rel(),logiterr.rel(),logit_norm_rel,logit_rel,finalerr.cells);
  std::fflush(stdout);
  check::require(qerr.rel()<.002&&aerr.rel()<.02&&merr.rel()<.02&&finalerr.rel()<.002&&lse_kernel_rel<1e-5&&
      qkerr.rel()<.002&&logiterr.rel()<.002&&logit_norm_rel<.002,
      "real integrated FP64 oracle mismatch");
}
}

int main(){return check::run("nn_volta_ref2va",[]{
  const auto path=os::env_var("H3_REF2VA_CHECKPOINT");
  if(path.empty())throw check::Skip{"set H3_REF2VA_CHECKPOINT to original Ref2VA H256 INT8 checkpoint"};
  check::require(std::filesystem::is_regular_file(path),"checkpoint path missing");
  int dev=0,major=0,minor=0;CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev));
  if(major!=7||minor!=0)throw check::Skip{"SM70 required"};
  Safetensors f(path);auto stream=gpu::Stream::create();
  std::printf("Ref2VA checkpoint bytes=%llu\n",static_cast<unsigned long long>(std::filesystem::file_size(path)));
  run(f,0,3,stream);
  run(f,49,3,stream);
  run(f,0,4096,stream);
});}
