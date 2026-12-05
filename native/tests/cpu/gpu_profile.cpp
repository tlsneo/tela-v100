#include "check.h"
#include "gpu/profile.h"

#include <string>

using namespace h3;

int main() {
  return check::run("gpu_profile", [] {
    for (int cc : {0, 60, 70, 72, 75}) {
      const gpu::Facts facts{.cc = cc};
      check::require(gpu::support(facts) == gpu::Support::unsupported, "pre-SM80 inference must be unsupported");
      for (const auto& [format_name, format] : linear::format_names) {
        check::require(!gpu::supported(format, facts), std::string(format_name) + " is not executable yet");
        for (const auto& [path_name, path] : linear::path_names) {
          check::require(!gpu::supported(path, facts), std::string(path_name) + " is not executable yet");
          check::require(!gpu::supported(format, path, facts), "unsupported format/path pair");
        }
      }
      for (const auto& [name, path] : attn::path_names)
        check::require(!gpu::supported(path, facts), std::string(name) + " is not executable yet");

      const std::string expected = "sm_" + std::to_string(cc);
      for (const gpu::Overrides& ov : {gpu::Overrides{},
                                      gpu::Overrides{.weights = linear::Format::bf16},
                                      gpu::Overrides{.weights = linear::Format::nvfp4},
                                      gpu::Overrides{.dense = attn::Path::mma_int8_f16}}) {
        const auto err = check::error_of([&] { (void)gpu::pick(facts, ov); });
        check::require(err.find(expected) != std::string::npos &&
                           err.find("inference is not implemented") != std::string::npos,
                       "reject before selecting a precision: " + err);
      }
    }

    for (int cc : {80, 86, 89, 90, 100, 120, 121}) {
      const gpu::Facts facts{.cc = cc, .has_fp8 = cc >= 89, .has_fp4 = cc == 120 || cc == 121};
      const bool tested = cc == 86 || cc == 89 || facts.has_fp4;
      const auto p = gpu::pick(facts, {});
      check::require(p.support == (tested ? gpu::Support::tested : gpu::Support::untested),
                     "modern support classification preserved");
      check::require(p.precision.weights == linear::Format::int8 && p.precision.linear == linear::Path::base,
                     "modern default linear preserved");
      const auto dense = facts.has_fp8 ? attn::Path::mma_fp8 : attn::Path::mma_int8;
      check::require(p.precision.dense == dense && p.precision.sparse == dense, "modern attention defaults preserved");
      check::require(gpu::supported(linear::Format::int4, linear::Path::base, facts) == (cc < 90),
                     "modern W4A4 constraint preserved");
      check::require(gpu::supported(linear::Format::nvfp4, linear::Path::base, facts) == facts.has_fp4,
                     "modern NVFP4 constraint preserved");
    }
  });
}
