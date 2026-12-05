#pragma once

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

namespace volta_reference {

inline std::vector<double> normalize(std::span<const double> x,const __nv_bfloat16* weight,float eps,
                                     const float* shift=nullptr,const float* scale=nullptr) {
  double ss=0;
  for(double v:x)ss+=v*v;
  const double inv=1/std::sqrt(ss/x.size()+eps);
  std::vector<double> y(x.size());
  for(std::size_t c=0;c<x.size();++c)
    y[c]=x[c]*inv*(weight?float(weight[c]):1.)*(1+(scale?double(scale[c]):0.))+(shift?shift[c]:0.);
  return y;
}

inline void qk(std::span<double> x,const __nv_bfloat16* weight,float eps,const __nv_bfloat16* rope,int pairs) {
  auto y=normalize(x,weight,eps);
  for(int c=0;c<pairs;++c) {
    const double a=y[c],b=y[c+pairs];
    const auto* m=rope+4*c;
    y[c]=float(m[0])*a+float(m[1])*b;y[c+pairs]=float(m[2])*a+float(m[3])*b;
  }
  std::copy(y.begin(),y.end(),x.begin());
}

struct Shape {
  int rows,heads,kv,dim;
  int width() const{return (heads+2*kv)*dim;}
};

template<class Allowed>
std::vector<double> attention_row(const std::vector<double>& qkv,Shape s,int row,float scale,
                                  std::span<double> lse,Allowed allowed) {
  std::vector<double> out(std::size_t(s.heads)*s.dim),score(s.rows);
  for(int h=0;h<s.heads;++h) {
    const int kh=h/(s.heads/s.kv);
    const auto* q=qkv.data()+std::size_t(row)*s.width()+h*s.dim;
    auto* y=out.data()+h*s.dim;
    double mx=-INFINITY,sum=0;
    for(int j=0;j<s.rows;++j) {
      if(!allowed(row,j)){score[j]=-INFINITY;continue;}
      const auto* k=qkv.data()+std::size_t(j)*s.width()+(s.heads+kh)*s.dim;
      double dot=0;for(int c=0;c<s.dim;++c)dot+=q[c]*k[c];
      score[j]=dot*scale;mx=std::max(mx,score[j]);
    }
    for(int j=0;j<s.rows;++j) {
      if(score[j]==-INFINITY)continue;
      const auto* v=qkv.data()+std::size_t(j)*s.width()+(s.heads+s.kv+kh)*s.dim;
      const double w=std::exp(score[j]-mx);sum+=w;
      for(int c=0;c<s.dim;++c)y[c]+=w*v[c];
    }
    if(sum)for(int c=0;c<s.dim;++c)y[c]/=sum;
    if(!lse.empty())lse[h]=sum?mx+std::log(sum):-INFINITY;
  }
  return out;
}

}
