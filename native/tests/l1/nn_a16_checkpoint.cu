#include "a16_checkpoint_test.h"
#include <string_view>

using namespace h3;
using namespace a16_checkpoint_test;
namespace {
constexpr std::string_view quant_text=R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})";
constexpr Projection projections[]={{"attn.qkv_proj",21504,5376},{"attn.out_proj",5376,7168},
                                    {"mlp.fc1",28672,5376},{"mlp.fc2",5376,14336}};

Error run_ref2va(const Safetensors& file,int block,Projection p,int m,bool bench,cudaStream_t stream) {
  const auto stem="blocks."+std::to_string(block)+"."+p.name;
  const auto& quant=file.at(stem+".comfy_quant");
  check::require(std::string_view(reinterpret_cast<const char*>(quant.data),quant.bytes)==quant_text,
                 "checkpoint H256 metadata");
  return run(file,stem,block,p,m,bench,stream);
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
    const auto e=run_ref2va(file,block,p,8,false,stream);
    worst.rel=std::max(worst.rel,e.rel);worst.max_row_rel=std::max(worst.max_row_rel,e.max_row_rel);
    worst.max_abs=std::max(worst.max_abs,e.max_abs);++count;
  }
  std::printf("real projections=%d sample_cells=%d max_layer_rel=%.9g max_row_rel=%.9g max_abs=%.9g PASS\n",
      count,count*64,worst.rel,worst.max_row_rel,worst.max_abs);
  for(int m:{1024,4096})for(auto p:projections)run_ref2va(file,0,p,m,true,stream);
});}
