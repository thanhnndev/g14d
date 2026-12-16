// g14d ops::cnn: bilinear x2 of int8 rows (half-pixel centres, edges clamped), one output row, CB channels.
//   near, far [CB/8][WP][8]: the input rows with weight 3/4 and 1/4;  out [CB/8][WPO][8]
//   y = (9 near(c) + 3 near(d) + 3 far(c) + far(d) + 8) >> 4, d = c - 1 for even columns, c + 1 for odd ones
// Must match ops::cnn::up2 bit for bit.
#include "cnn_common.h"

namespace {
constexpr int W = CNN_W, WP = CNN_WP, WPO = CNN_WPO, CB = CNN_CB;
constexpr int XB = WP / 8;
} // namespace

extern "C" void CNN_SYMBOL(int8_t *near, int8_t *far, int8_t *__restrict out) {
#ifdef KERNEL_NOP
  return;
#endif
  Modes modes;
  const V64 k9 = aie::broadcast<int8, 64>(9), k3 = aie::broadcast<int8, 64>(3), k1 = aie::broadcast<int8, 64>(1);
  for (int g = 0; g < CB / 8; g++) {
    int8_t *rows[2] = {near + g * WP * 8, far + g * WP * 8};
    // The clamped neighbours: 8 pixels before the row and 8 after it.
    alignas(64) int8_t edge[2][2][64];
    for (int r = 0; r < 2; r++) {
      uint64_t *p = (uint64_t *)rows[r];
      ((uint64_t *)edge[r][0])[7] = p[0];
      ((uint64_t *)edge[r][1])[0] = p[W - 1];
      if constexpr (W < WP)
        p[W] = p[W - 1];
    }
    for (int x = 0; x < XB; x++) {
      V64 c[2], l[2], n[2];
#pragma clang loop unroll(full)
      for (int r = 0; r < 2; r++) {
        const int8_t *a = rows[r] + x * 64;
        c[r] = aie::load_v<64>(a);
        l[r] = aie::shuffle_up_fill(c[r], aie::load_v<64>(x == 0 ? edge[r][0] : a - 64), 8);
        n[r] = aie::shuffle_down_fill(c[r], aie::load_v<64>(x == XB - 1 ? edge[r][1] : a + 64), 8);
      }
      A64 m = aie::mul(c[0], k9);
      m = aie::mac(m, c[1], k3);
      const A64 e = aie::mac(aie::mac(m, l[0], k3), l[1], k1);
      const A64 o = aie::mac(aie::mac(m, n[0], k3), n[1], k1);
      const auto [y0, y1] = aie::interleave_zip(e.to_vector<int8>(4), o.to_vector<int8>(4), 8);
      aie::store_v(out + g * WPO * 8 + x * 128, y0);
      if (x * 2 + 1 < WPO / 8)
        aie::store_v(out + g * WPO * 8 + x * 128 + 64, y1);
    }
  }
}
