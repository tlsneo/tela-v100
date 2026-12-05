#include "a16_checkpoint_test.h"

#include <nlohmann/json.hpp>
#include <map>
#include <set>

using namespace h3;
using namespace a16_checkpoint_test;

int main() {
  return check::run("nn_a16_qwen_checkpoint",[]{
    const auto path=os::env_var("H3_QWEN_INT4_CHECKPOINT");
    if(path.empty())throw check::Skip{"set H3_QWEN_INT4_CHECKPOINT to original Qwen3-VL 32B packed H256 INT4 checkpoint"};
    check::require(std::filesystem::is_regular_file(path),"Qwen checkpoint path missing");
    Safetensors file(path);
    std::printf("Qwen checkpoint bytes=%llu\n",static_cast<unsigned long long>(std::filesystem::file_size(path)));
    constexpr std::string_view suffix=".comfy_quant";
    struct Layer {std::string stem;int n,k;};
    std::vector<Layer> layers;
    for(const auto& name:file.names()) {
      if(!name.ends_with(suffix))continue;
      const auto& q=file.at(name);
      check::require(q.bytes<=4096,"Qwen quant metadata exceeds limit");
      const auto meta=nlohmann::json::parse(reinterpret_cast<const char*>(q.data),
                                            reinterpret_cast<const char*>(q.data)+q.bytes);
      check::require(meta.at("format")=="convrot_w4a4"&&meta.at("convrot_groupsize")==256,
                     name+": unexpected quantization format");
      const auto stem=name.substr(0,name.size()-suffix.size());
      const auto& w=file.at(stem+".weight");
      check::require(w.dtype==Dtype::i8&&w.shape.size()==2&&w.shape[0]>=16&&w.shape[0]<=std::numeric_limits<int>::max()&&
                     w.shape[1]>0&&w.shape[1]<=std::numeric_limits<int>::max()/2&&w.shape[1]%128==0,
                     stem+": invalid packed shape");
      layers.push_back({stem,int(w.shape[0]),2*int(w.shape[1])});
    }
    check::require(layers.size()==350,"expected all 350 Qwen packed projections");
    std::sort(layers.begin(),layers.end(),[](const Layer& a,const Layer& b){return a.stem<b.stem;});
    auto stream=gpu::Stream::create();
    Error worst{};int count=0;
    constexpr int samples=16;
    std::map<std::string,Layer> first;
    for(const auto& l:layers) {
      const auto e=run(file,l.stem,count,{l.stem.c_str(),l.n,l.k},8,false,stream,true,samples);
      worst.rel=std::max(worst.rel,e.rel);worst.max_row_rel=std::max(worst.max_row_rel,e.max_row_rel);
      worst.max_abs=std::max(worst.max_abs,e.max_abs);++count;
      for(auto suffix:{"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"})
        if(l.stem.ends_with(std::string(".")+suffix))first.try_emplace(suffix,l);
    }
    std::printf("Qwen real projections=%d sample_cells=%d max_layer_rel=%.9g max_row_rel=%.9g max_abs=%.9g PASS\n",
                count,count*8*samples,worst.rel,worst.max_row_rel,worst.max_abs);
    check::require(first.size()==7,"expected seven Qwen projection families");
    for(int m:{1024,4096})for(const auto& [name,l]:first)
      run(file,l.stem,0,{l.stem.c_str(),l.n,l.k},m,true,stream,true,samples);
  });
}
