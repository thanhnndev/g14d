// g14d ops::cnn: nearest x2 of an int8 row, one output row, CB channels (every input row is used for two of them).
//   in [CB/8][WP][8];  out [CB/8][WPO][8], y(x) = in(x / 2)
// Must match ops::cnn::near2 bit for bit.
#include "cnn_common.h"

namespace {
constexpr int WP = CNN_WP, WPO = CNN_WPO, CB = CNN_CB;
constexpr int XB = WP / 8;
} // namespace

extern "C" void CNN_SYMBOL(const int8_t *__restrict in, int8_t *__restrict out) {
#ifdef KERNEL_NOP
  return;
#endif
  for (int g = 0; g < CB / 8; g++) {
    const int8_t *a = in + g * WP * 8;
    int8_t *o = out + g * WPO * 8;
    constexpr int WHOLE = WPO / 16;
    if constexpr (WHOLE > 0)
      AIE_PREPARE_FOR_PIPELINING
      for (int x = 0; x < WHOLE; x++) {
        const V64 c = aie::load_v<64>(a + x * 64);
        const auto [l, h] = aie::interleave_zip(c, c, 8);
        aie::store_v(o + x * 128, l);
        aie::store_v(o + x * 128 + 64, h);
      }
    if constexpr (WPO % 16) {
      const V64 c = aie::load_v<64>(a + (XB - 1) * 64);
      aie::store_v(o + WHOLE * 128, aie::interleave_zip(c, c, 8).first);
    }
  }
}
