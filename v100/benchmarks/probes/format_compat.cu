// Standalone host formatting compatibility probe compiled by nvcc C++20.
// Uses existing local fmt 12.1.0 headers; no namespace std injection.
#define FMT_HEADER_ONLY 1
#include <fmt/format.h>
#include <cstdio>
#include <string>
#include <string_view>
#include <array>
#include <utility>

namespace compat { using fmt::format; }

int main(){
    const std::string_view name="adapter";
    const std::array<std::pair<std::string,std::string>,8> samples{{
        {compat::format("{}:{:.6f}:{}",name,0.75,42),"adapter:0.750000:42"},
        {compat::format("block_{:02d}.bin",3),"block_03.bin"},
        {compat::format("{:.1f} MiB",12.25),"12.2 MiB"},
        {compat::format("{:<9}|{:>11}","PID","VRAM"),"PID      |       VRAM"},
        {compat::format("{:g}",1.25),"1.25"},
        {compat::format("step={}/{} ms={:.2f}",1,6,3.5),"step=1/6 ms=3.50"},
        {compat::format("event={} reason={}",std::string("fallback"),name),"event=fallback reason=adapter"},
        {compat::format("{:x}",255),"ff"},
    }};
    bool ok=true;for(const auto& [a,b]:samples){
        printf("%s %s\n",a==b?"PASS":"FAIL",a.c_str());ok&=a==b;
    }
    printf("fmt version=%d C++=%ld %s\n",FMT_VERSION,long(__cplusplus),ok?"PASS":"FAIL");
    return ok?0:1;
}
