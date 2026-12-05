#include "check.h"
#include "core/format.h"

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

int main() {
  return check::run("core_format", [] {
    using check::require;
    using h3::format;
    const std::string_view name = "adapter";
    require(format("{}:{:.6f}:{}", name, 0.75, 42) == "adapter:0.750000:42", "cache key format");
    require(format("block_{:02d}.bin", 3) == "block_03.bin", "Hessian file name");
    require(format("{:.1f} MiB", 12.25) == "12.2 MiB", "rounding");
    require(format("{:<9}|{:>11}", "PID", "VRAM") == "PID      |       VRAM", "OOM table alignment");
    require(format("{:g}", 1.25) == "1.25", "scale formatting");
    require(format("step={}/{} ms={:.2f}", 1, 6, 3.5) == "step=1/6 ms=3.50", "timing telemetry");
    require(format("event={} reason={}", std::string("fallback"), name) == "event=fallback reason=adapter", "string and view");
    require(format("{:x}", 255) == "ff", "hexadecimal");
    require(format("{}", std::numeric_limits<std::uint64_t>::max()) == "18446744073709551615", "64-bit byte count");
    require(format("{{{}}}", -42) == "{-42}", "literal braces");
  });
}
