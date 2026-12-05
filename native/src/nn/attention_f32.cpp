#include "nn/attention_f32.h"

#include "kernels/attn/volta_prepare.h"
#include "core/perf.h"

#include <cmath>
#include <stdexcept>

namespace h3::nn {
namespace {

namespace va=attn::volta;

void validate(const AttentionF32& a,const Ctx& c,Tensor<const float> x,const AttentionF32::Options& o) {
  const auto& p=o.plan;
  if(p.keys!=attn::Keys::all||p.rows.reuse!=attn::Reuse::none||
     (p.rows.active_rows&&p.rows.active_rows!=x.rows)||p.order||p.inverse||p.sparse_rows||
     p.query_permutation||p.key_permutation||p.tile_offsets||p.tile_keys)
    throw std::invalid_argument("FP32 attention: sparse/reuse plan is not supported");
  if(c.tap.active()||x.rows<=0||a.heads<=0||a.heads>65535||a.kv_heads<=0||a.heads%a.kv_heads||
     (a.dim!=64&&a.dim!=72&&a.dim!=128)||x.cols!=a.qkv.in_features()||x.cols<=0||
     a.qkv.out_features()!=(a.heads+2*a.kv_heads)*a.dim||a.out.in_features()!=a.heads*a.dim||a.out.out_features()<=0)
    throw std::invalid_argument("FP32 attention: invalid shape or tap");
  va::validate(va::Prepare{.rows=x.rows,.heads=a.heads,.kv_heads=a.kv_heads,.dim=a.dim,
      .rope_pairs=a.rope_pairs,.eps=a.eps,.valid_queries=o.mask.valid_queries,.valid_keys=o.mask.valid_keys},false);
  va::validate(va::Args{.q={nullptr,a.heads*a.dim,a.dim},.k={nullptr,a.kv_heads*a.dim,a.dim},
      .v={nullptr,a.kv_heads*a.dim,a.dim},.out={nullptr,a.heads*a.dim,a.dim},
      .queries=x.rows,.keys=x.rows,.heads=a.heads,.kv_heads=a.kv_heads,.dim=a.dim,
      .scale=1/std::sqrt(float(a.dim)),.mask=o.mask,.lse=o.lse},false);
  if(!c.is_measuring()&&(!x.data||(a.rope_pairs&&!o.rope)))
    throw std::invalid_argument("FP32 attention: null input or RoPE");
}

void validate_lse(const Ctx& c,Tensor<const float> x,Tensor<float> y,int heads,float* lse) {
  if(c.is_measuring()||!lse)return;
  const auto bytes=std::size_t(x.rows)*heads*sizeof(float);
  if(overlaps(lse,bytes,x.data,x.bytes())||overlaps(lse,bytes,y.data,y.bytes()))
    throw std::invalid_argument("FP32 attention: LSE aliases input or output");
}

Tensor<float> compute(const AttentionF32& a,Ctx& c,Tensor<const float> x,const AttentionF32::Options& o) {
  const int qw=a.heads*a.dim,kw=a.kv_heads*a.dim;
  auto y=c.alloc<float>(x.rows,qw);
  auto scope=c.scope();
  auto q=c.alloc<__half>(x.rows,qw);
  auto k=c.alloc<__half>(x.rows,kw);
  auto v=c.alloc<__half>(x.rows,kw);
  auto peak=c.alloc<float>(1,a.kv_heads);
  {
    auto prep=c.scope();
    auto qkv=c.alloc<float>(x.rows,a.qkv.out_features());
    {
      perf::Range range("linear");
      a.qkv.forward(c,x,qkv);
    }
    if(!c.is_measuring()) {
      perf::Range range("qkv_prepare");
      va::prepare({.qkv=qkv.data,.q=q.data,.k=k.data,.v=v.data,.v_peak=peak.data,.q_norm=a.q_norm,
          .k_norm=a.k_norm,.rope=o.rope,.rows=x.rows,.heads=a.heads,.kv_heads=a.kv_heads,.dim=a.dim,
          .rope_pairs=a.rope_pairs,.eps=a.eps,.valid_queries=o.mask.valid_queries,.valid_keys=o.mask.valid_keys},c.stream);
    }
  }
  if(!c.is_measuring()) {
    perf::Range range("attention");
    va::attend({.q={q.data,qw,a.dim},.k={k.data,kw,a.dim},.v={v.data,kw,a.dim},.out={y.data,qw,a.dim},
        .queries=x.rows,.keys=x.rows,.heads=a.heads,.kv_heads=a.kv_heads,.dim=a.dim,
        .scale=1/std::sqrt(float(a.dim)),.mask=o.mask,.lse=o.lse},c.stream);
    va::restore_values(y.data,peak.data,x.rows,a.heads,a.kv_heads,a.dim,c.stream);
  }
  return y;
}

}

void AttentionF32::forward(Ctx& c,Tensor<const float> x,Tensor<float> y,const Options& o) const {
  validate(*this,c,x,o);
  if(y.rows!=x.rows||y.cols!=out.out_features()||
     (!c.is_measuring()&&(!y.data||overlaps(x.data,x.bytes(),y.data,y.bytes()))))
    throw std::invalid_argument("FP32 attention: invalid output");
  validate_lse(c,x,y,heads,o.lse);
  auto scope=c.scope();
  auto inner=compute(*this,c,x,o);
  perf::Range range("linear");
  out.forward(c,inner,y);
}

void AttentionF32::add_to(Ctx& c,Tensor<const float> x,const GateF32& gate,const Options& o) const {
  validate(*this,c,x,o);
  if(gate.h.cols!=out.out_features()||gate.begin<0||gate.begin>gate.h.rows||x.rows>gate.h.rows-gate.begin||
     gate.count<0||(gate.count&&(!gate.ranges||!gate.scale||gate.stride<gate.h.cols))||(!gate.count&&gate.ranges)||
     (!c.is_measuring()&&!gate.h.data))
    throw std::invalid_argument("FP32 attention: invalid residual");
  validate_lse(c,x,gate.h,heads,o.lse);
  auto scope=c.scope();
  auto inner=compute(*this,c,x,o);
  perf::Range range("linear");
  out.add_to(c,inner,gate);
}

}
