#pragma once

#if defined(H3_USE_FMT)
#include <fmt/format.h>
#else
#include <format>
#endif

namespace h3 {

#if defined(H3_USE_FMT)
using fmt::format;
#else
using std::format;
#endif

}
