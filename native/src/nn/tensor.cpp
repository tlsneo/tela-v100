#include "nn/ctx.h"
#include <stdexcept>
#include <string>

namespace h3::nn::detail {

[[noreturn]] void throw_oob(const char* op, std::int64_t r0, std::int64_t n, int rows) {
  throw std::out_of_range(std::string(op) + ": [" + std::to_string(r0) + ", " +
                          std::to_string(r0 + n) + ") out of bounds for rows=" +
                          std::to_string(rows));
}

[[noreturn]] void throw_bad_view(std::size_t got_bytes, std::size_t want_bytes) {
  throw std::invalid_argument("Tensor::view_as: size mismatch (got " + std::to_string(got_bytes) +
                              " bytes, want " + std::to_string(want_bytes) + " bytes)");
}

[[noreturn]] void throw_bad_slice(const char* msg) { throw std::invalid_argument(msg); }

[[noreturn]] void throw_bad_scope(std::size_t off, std::size_t cur) {
  throw std::logic_error("Ctx::rewind_to: LIFO violation (target=" + std::to_string(off) +
                         " > current=" + std::to_string(cur) + ")");
}

}
