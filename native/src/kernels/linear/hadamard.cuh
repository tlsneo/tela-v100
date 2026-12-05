#pragma once

namespace h3::linear::int4::detail {

__device__ __forceinline__ void hadamard_local8(float (&v)[8]) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
  const float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
  const float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
  v[0] = b0 + b4; v[4] = b0 - b4;
  v[1] = b1 + b5; v[5] = b1 - b5;
  v[2] = b2 + b6; v[6] = b2 - b6;
  v[3] = b3 + b7; v[7] = b3 - b7;
}

template <int GroupSize>
__device__ __forceinline__ unsigned subgroup_mask() {
  const unsigned lane_id = threadIdx.x & 31u;
  if constexpr (GroupSize == 256) return 0xffffffffu;
  else if constexpr (GroupSize == 128) return 0xffffu << (lane_id & 16u);
  else return 0xffu << (lane_id & 24u);
}

template <int GroupSize>
__device__ __forceinline__ constexpr float hadamard_norm() {
  return (GroupSize == 256) ? 0.0625f : ((GroupSize == 128) ? 0.08838834764831845f : 0.125f);
}

template <int GroupSize>
__device__ __forceinline__ void walsh_hadamard_unscaled(float (&v)[8], int lane_in_grp) {
  static_assert(GroupSize == 64 || GroupSize == 128 || GroupSize == 256);

  hadamard_local8(v);
  const unsigned grp_mask = subgroup_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    const bool neg = (lane_in_grp & mask) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = __shfl_xor_sync(grp_mask, v[j], mask);
      v[j] = neg ? (p - v[j]) : (v[j] + p);
    }
  }
}

template <int GroupSize>
__device__ __forceinline__ void walsh_hadamard(float (&v)[8], int lane_in_grp) {
  walsh_hadamard_unscaled<GroupSize>(v, lane_in_grp);
  constexpr float kNorm = hadamard_norm<GroupSize>();
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= kNorm;
}

}
