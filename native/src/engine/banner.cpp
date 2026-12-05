#include "engine/banner.h"
#include "core/format.h"

#include "core/os.h"
#include "h3/engine.h"

#include <array>
#include <string_view>

namespace h3::engine {
namespace {

constexpr int label_width = 9;
constexpr int mark_rows = 5;

std::string scale_text(double scale) {
  std::string text = h3::format("{:g}", scale);
  return text.find('.') == std::string::npos ? text + ".0" : text;
}

template <class Item>
std::string join(const std::vector<Item>& items, std::string_view sep, auto&& text) {
  std::string joined;
  for (const Item& item : items) {
    if (!joined.empty()) joined += sep;
    joined += text(item);
  }
  return joined;
}

std::string gb(std::size_t bytes) { return h3::format("{:.1f} GB", double(bytes) / 1e9); }

std::string bayer_row_colour(int row) {
  if ((row & 1) == 0) {
    return h3::format("  {}\xc2\xb7 {}\xe2\x96\x91 {}\xe2\x96\x92 {}\xe2\x96\x93{}\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88{}   ",
                       palette::smoke600, palette::smoke500, palette::smoke400, palette::smoke300, palette::bone100,
                       palette::reset);
  }
  return h3::format("   {}\xe2\x96\x91 {}\xe2\x96\x92 {}\xe2\x96\x93{}\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88{}   ",
                     palette::smoke500, palette::smoke400, palette::smoke300, palette::bone100, palette::reset);
}

std::string_view bayer_row_ascii(int row) {
  return (row & 1) == 0 ? std::string_view("  . : = +###   ") : std::string_view("   : = +####   ");
}

}

bool has_colour(int fd) { return os::is_tty(fd) && os::env_var("NO_COLOR").empty(); }

std::string banner(const Banner& b) {
  const std::string_view sep = b.is_colour ? " \xc2\xb7 " : " | ";
  const bool is_untested = b.profile.support == gpu::Support::untested;
  const std::string gpu =
      h3::format("{} (sm_{}, {}){}{}{}{}", b.gpu, b.profile.facts.cc, gb(b.vram_bytes),
                  is_untested ? " untested: built, expected to work" : "", sep, gpu::name(b.profile.precision),
                  b.power_limit_w ? h3::format("{}{} W", sep, *b.power_limit_w) : "");

  std::string residency_text = b.profile.residency == gpu::Residency::park ? "parked" : "resident";
  if (b.total_blocks > 0) {
    if (b.resident_blocks < b.total_blocks) {
      residency_text = h3::format("streamed ({}/{})", b.resident_blocks, b.total_blocks);
    } else if (b.profile.residency != gpu::Residency::park) {
      residency_text = h3::format("resident ({}/{})", b.resident_blocks, b.total_blocks);
    }
  }
  const std::string weights = h3::format("{}{}{} {}", b.model, sep, gb(b.weights_bytes), residency_text);
  const std::string loras = b.loras.empty() ? "none" : join(b.loras, sep, [](const lora::File& l) {
    return h3::format("{} {} {}", l.path.stem().string(), scale_text(l.strength),
                       l.apply == lora::Apply::fold ? "fold" : "branch");
  });
  const plan::Settings& a = b.attention;
  const std::string attention =
      (a.variant == plan::Variant::spark
           ? h3::format("Spark fidelity{}top-k {:.0f} %{}{} dense steps", sep, a.topk * 100, sep, b.dense_steps)
           : std::string("dense")) +
      (a.ref_cache != plan::RefCache::off
           ? h3::format("{}ref-cache {}", sep, plan::ref_cache_mode_label(a))
           : (a.reuse_blocks > 0 ? h3::format("{}reuse blocks 0-{}", sep, a.reuse_blocks - 1) : ""));
  const std::string memory =
      h3::format("{} of {} in use{}arena {}", gb(b.peak_bytes), gb(b.vram_bytes), sep, gb(b.arena_bytes));

  const std::array<std::pair<std::string_view, std::string>, 5> fields = {{
      {"gpu", gpu},
      {"weights", weights},
      {"LoRAs", loras},
      {"attention", attention},
      {"memory", memory},
  }};

  constexpr std::string_view blank = "               ";
  auto gutter = [&](int row) -> std::string {
    if (row >= mark_rows) return std::string(blank);
    return b.is_colour ? bayer_row_colour(row) : std::string(bayer_row_ascii(row));
  };

  std::string text;
  if (b.is_colour) {
    text += h3::format("{}{}sfumato \xc2\xb7 tela v{}{}  {}ready in {:.1f} s{}\n",
                        gutter(0), palette::bone_bold, H3_VERSION, palette::reset, palette::smoke400, b.ready_s, palette::reset);
  } else {
    text += h3::format("{}sfumato - tela v{}  ready in {:.1f} s\n", gutter(0), H3_VERSION, b.ready_s);
  }

  for (std::size_t i = 0; i < fields.size(); ++i) {
    const std::string g = gutter(int(i + 1));
    const auto& [label, value] = fields[i];
    if (b.is_colour) {
      text += h3::format("{}{}{:<{}}{}  {}{}{}", g, palette::smoke500, label, label_width, palette::reset,
                          palette::bone100, value, palette::reset);
    } else {
      text += h3::format("{}{:<{}}  {}", g, label, label_width, value);
    }
    if (i + 1 < fields.size()) text += "\n";
  }
  return text;
}

std::string render_line(const RenderLine& r) {
  std::string stages = h3::format("DiT {:.1f}", r.dit_s);
  double other = r.total_s - r.dit_s;
  if (r.encode_s) stages += h3::format(" \xc2\xb7 encode {:.1f}", *r.encode_s), other -= *r.encode_s;
  if (r.decode_s) stages += h3::format(" \xc2\xb7 decode {:.1f}", *r.decode_s), other -= *r.decode_s;
  stages += h3::format(" \xc2\xb7 other {:.1f}", other);
  const bool is_still = r.frames == 1 || r.output_s <= 0.0;
  std::string line = is_still
                         ? h3::format("render \xc2\xb7 {} \xc2\xb7 still at {:.2f} MP \xc2\xb7 {:.1f} s ({})",
                                       r.name, r.megapixels, r.total_s, stages)
                         : h3::format("render \xc2\xb7 {} \xc2\xb7 {:.1f} s at {:.2f} MP \xc2\xb7 {:.1f} s ({})",
                                       r.name, r.output_s, r.megapixels, r.total_s, stages);
  if (r.joules) line += h3::format(" \xc2\xb7 {:.1f} kJ", *r.joules / 1000);
  if (!is_still) line += h3::format(" \xc2\xb7 {:.1f} s per output second", r.total_s / r.output_s);
  if (!r.vae.empty()) line += h3::format(" \xc2\xb7 vae {}", r.vae);
  return line;
}

}
