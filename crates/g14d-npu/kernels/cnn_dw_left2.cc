// g14d ops::cnn: int8 depthwise KxK convolution (K = 3 or 5, stride S = 1 or 2, L zero columns on the left), one
// output row, one block of CB channels.
//   r0..r4 [CB/8][WP][8] input rows; only rows lo..hi-1 < K are read (the others are padding)
//   prm [CB/8][TV*8][8] weights (tap ky*K+kx, then the padding's value per channel) | tail[CB/8];  out [CB/8][WPO][8]
// Must match ops::cnn::conv bit for bit.
// cnn_dw.cc with stride 2 and two columns to the left as well, and padding that is not zero. That file is part of the build key of designs without
// HardSwish; the two can become one when those are built anew anyway.
#include "cnn_common.h"

namespace {
constexpr int W = CNN_W, WP = CNN_WP, WPO = CNN_WPO, CB = CNN_CB, K = CNN_K, S = CNN_S, L = CNN_L;
constexpr int XB = WP / 8, G = CB / 8;
constexpr int TV = (K * K + 7) / 8; // vectors of 8 taps

// The inputs of 8 output pixels for tap column D = kx - L.
template <int D> inline __attribute__((always_inline)) V64 at(const V64 &p, const V64 &c, const V64 &o, const V64 &n) {
  if constexpr (S == 1) { // c: the block itself
    if constexpr (D < 0)
      return aie::shuffle_up_fill(c, p, -D * 8);
    else if constexpr (D == 0)
      return c;
    else
      return aie::shuffle_down_fill(c, n, D * 8);
  } else { // c, o: the even and odd pixels of two blocks; p, n: the blocks around them
    if constexpr (D == -2)
      return aie::shuffle_up_fill(c, aie::shuffle_up(p, 8), 8);
    else if constexpr (D == -1)
      return aie::shuffle_up_fill(o, p, 8);
    else if constexpr (D == 0)
      return c;
    else if constexpr (D == 1)
      return o;
    else if constexpr (D == 2)
      return aie::shuffle_down_fill(c, n, 8);
    else
      return aie::shuffle_down_fill(o, aie::shuffle_down(n, 8), 8);
  }
}
} // namespace

extern "C" void CNN_SYMBOL(int8_t *r0, int8_t *r1, int8_t *r2, int8_t *r3, int8_t *r4, const int8_t *__restrict prm,
                           int8_t *__restrict out, const int32_t post, const int32_t lo, const int32_t hi) {
#ifdef KERNEL_NOP
  return;
#endif
  Modes modes;
  const Post q(post);
  int8_t *rows[5] = {r0, r1, r2, r3, r4};
  alignas(64) int8_t none[WP * 8]; // a missing row of one group
  for (int g = 0; g < G; g++) {
    const Tail t = tail(prm + G * TV * 64 + g * 64);
    const int8_t *w = prm + g * TV * 64;
    const uint64_t value = ((const uint64_t *)w)[K * K];
    const V64 fill = every_pixel(w + K * K * 8);
    for (int r = lo; r < hi; r++)
      for (int x = W; x < WP; x++)
        ((uint64_t *)rows[r])[g * WP + x] = value;
    if (lo > 0 || hi < K)
      for (int x = 0; x < XB; x++)
        aie::store_v(none + x * 64, fill);
    aie::vector<int32, 16> wv[TV];
#pragma clang loop unroll(full)
    for (int i = 0; i < TV; i++)
      wv[i] = aie::load_v<64>(w + i * 64).template cast_to<int32>();
    A64 seed;
    seed.from_vector(t.b, 0);
    ends<WPO / 8>([&]<bool first, bool last>(int x) __attribute__((always_inline)) {
      A64 acc = seed;
      const int at0 = x * S * 64;
      // With stride 2 and an odd number of input blocks, the last output block has only one.
      constexpr bool two = !last || XB % 2 == 0;
#pragma clang loop unroll(full)
      for (int ky = 0; ky < K; ky++) {
        const int8_t *a = (ky < lo || ky >= hi ? none : rows[ky] + g * WP * 8) + at0;
        const V64 p = first ? fill : aie::load_v<64>(a - 64);
        const V64 n = last ? fill : aie::load_v<64>(a + S * 64);
        V64 c = aie::load_v<64>(a), o = c;
        if constexpr (S == 2) {
          const auto [e, d] = aie::interleave_unzip(c, two ? aie::load_v<64>(a + 64) : fill, 8);
          c = e;
          o = d;
        }
        auto tap = [&]<int KX>() __attribute__((always_inline)) {
          const int i = ky * K + KX;
          acc = aie::mac(acc, at<KX - L>(p, c, o, n), V64((v64int8)broadcast_elem_s64(wv[i / 8], i % 8)));
        };
        tap.template operator()<0>();
        tap.template operator()<1>();
        tap.template operator()<2>();
        if constexpr (K == 5) {
          tap.template operator()<3>();
          tap.template operator()<4>();
        }
      }
      aie::store_v(out + g * WPO * 8 + x * 64, requant(acc, t, q));
    });
  }
}
