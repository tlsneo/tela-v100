#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>

namespace a16_reference {

inline double sign(int i, int j) {
  int s = 1;
  for (int digit = 0; digit < 4; ++digit) {
    if (((i & 3) + (j & 3)) == 3) s = -s;
    i >>= 2;
    j >>= 2;
  }
  return double(s);
}

inline void rotate(std::span<double> row) {
  if (row.size() % 256 != 0) throw std::invalid_argument("H256 reference: invalid width");
  for (std::size_t offset = 0; offset < row.size(); offset += 256) {
    for (int stride : {1, 4, 16, 64}) {
      for (int group = 0; group < 256; group += 4 * stride) {
        for (int k = 0; k < stride; ++k) {
          std::array<double, 4> in{};
          for (int j = 0; j < 4; ++j) in[j] = row[offset + group + k + j * stride];
          for (int j = 0; j < 4; ++j) {
            double sum = 0;
            for (int z = 0; z < 4; ++z) sum += (j + z == 3 ? -in[z] : in[z]);
            row[offset + group + k + j * stride] = sum;
          }
        }
      }
    }
    for (int j = 0; j < 256; ++j) row[offset + j] /= 16.0;
  }
}

}
