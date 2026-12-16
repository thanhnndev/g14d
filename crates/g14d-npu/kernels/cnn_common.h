// g14d ops::cnn: pieces shared by the int8 CNN kernels (AIE2P).
// Rows are [C/8][WP][8] int8, WP = width rounded up to 8. Requantisation, per channel:
//   y = sat8((sat16((acc + 2^(PRE-1)) >> PRE) * m + 2^(S-1)) >> S), then max(y, 0) for a ReLU
// A group of 8 channels has one 64-byte tail: bias i32[8] | m i16[8] | 16 bytes unused.
// `post` packs the three per-convolution numbers: PRE | S << 8 | relu << 16.
#pragma once
#include <stdint.h>
#include <aie_api/aie.hpp>

using V64 = aie::vector<int8, 64>;
using A64 = aie::accum<acc32, 64>;

struct Tail {
  aie::vector<int32, 64> b;
  aie::vector<int16, 64> m;
};

struct Post {
  int pre, shift;
  V64 low;
  explicit Post(int32_t p)
      : pre(p & 255), shift(p >> 8 & 255), low(aie::broadcast<int8, 64>(p >> 16 ? 0 : -128)) {}
};

template <typename T> inline __attribute__((always_inline)) aie::vector<T, 64> every_pixel(const T *p) {
  const aie::vector<T, 8> v = aie::load_v<8>(p);
  const aie::vector<T, 16> v2 = aie::concat(v, v);
  const aie::vector<T, 32> v4 = aie::concat(v2, v2);
  return aie::concat(v4, v4);
}

// 8 bytes, repeated.
inline __attribute__((always_inline)) V64 every_pixel(const int8_t *p) {
  return (v64int8)broadcast_s64(*(const v2int32 *)p);
}

inline __attribute__((always_inline)) Tail tail(const int8_t *p) {
  return {every_pixel((const int32_t *)p), every_pixel((const int16_t *)(p + 32))};
}

inline __attribute__((always_inline)) V64 requant(const A64 &acc, const Tail &t, const Post &p) {
  const aie::vector<int16, 64> v = acc.to_vector<int16>(p.pre);
  const A64 r = aie::mul(v, t.m);
  return aie::max(r.to_vector<int8>(p.shift), p.low);
}

// Saturating, round half up; restored on leaving.
struct Modes {
  aie::saturation_mode s = aie::swap_saturation(aie::saturation_mode::saturate);
  aie::rounding_mode r = aie::swap_rounding(aie::rounding_mode::positive_inf);
  ~Modes() {
    aie::set_rounding(r);
    aie::set_saturation(s);
  }
};

// Columns W..WP-1 are padding with unspecified content: make them zero.
template <int W, int WP, int G> inline void zero_right(int8_t *row) {
  if constexpr (W < WP)
    for (int g = 0; g < G; g++)
      for (int p = W; p < WP; p++)
        *(uint64_t *)(row + g * WP * 8 + p * 8) = 0;
}
