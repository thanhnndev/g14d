// g14d ops::cnn: int8 3x3 convolution (stride 1, pad 1 left and right), one output row, one block of OB channels.
//   r0..r2 [IC/8][WP][8] input rows; only rows lo..hi-1 are read (the others are zero padding)
//   prm [OB/8][3 ky][IC/8][3 kx][8][8] weights (ic, oc) | tail[OB/8];  out [OB/8][WP][8]
// Must match ops::cnn::conv bit for bit.
#include "cnn_common.h"

namespace {
constexpr int W = CNN_W, WP = CNN_WP, IC = CNN_IC, OB = CNN_OB;
constexpr int XB = WP / 8, OG = OB / 8, IG = IC / 8;
constexpr int NO = OG % 4 == 0 ? 4 : OG % 2 == 0 ? 2 : 1;
using MMUL = aie::mmul<8, 8, 8, int8, int8>;
} // namespace

extern "C" void CNN_SYMBOL(int8_t *r0, int8_t *r1, int8_t *r2, const int8_t *__restrict prm, int8_t *__restrict out,
                           const int32_t post, const int32_t lo, const int32_t hi) {
#ifdef KERNEL_NOP
  return;
#endif
  Modes modes;
  const Post q(post);
  int8_t *rows[3] = {r0, r1, r2};
  for (int r = lo; r < hi; r++)
    zero_right<W, WP, IG>(rows[r]);
  const int8_t *tails = prm + IC * OB * 9;
  const V64 zero = aie::zeros<int8, 64>();
  for (int og = 0; og < OG; og += NO) {
    Tail t[NO];
#pragma clang loop unroll(full)
    for (int j = 0; j < NO; j++)
      t[j] = tail(tails + (og + j) * 64);
    for (int x = 0; x < XB; x++) {
      MMUL acc[NO];
#pragma clang loop unroll(full)
      for (int j = 0; j < NO; j++) {
        A64 s;
        s.from_vector(t[j].b, 0);
        acc[j] = s;
      }
      const bool first = x == 0, last = x == XB - 1;
      for (int ky = lo; ky < hi; ky++) {
        const int8_t *a = rows[ky] + x * 64;
        const int8_t *w = prm + (og * 3 + ky) * IG * 192;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_MIN_ITERATION_COUNT(IG)
        for (int ic = 0; ic < IG; ic++) {
          const V64 c = aie::load_v<64>(a);
          const V64 p = first ? zero : aie::load_v<64>(a - 64);
          const V64 n = last ? zero : aie::load_v<64>(a + 64);
          const V64 l = aie::shuffle_up_fill(c, p, 8), r = aie::shuffle_down_fill(c, n, 8);
#pragma clang loop unroll(full)
          for (int j = 0; j < NO; j++) {
            const int8_t *wj = w + j * 3 * IG * 192;
            acc[j].mac(l, aie::load_v<64>(wj));
            acc[j].mac(c, aie::load_v<64>(wj + 64));
            acc[j].mac(r, aie::load_v<64>(wj + 128));
          }
          a += WP * 8;
          w += 192;
        }
      }
#pragma clang loop unroll(full)
      for (int j = 0; j < NO; j++)
        aie::store_v(out + (og + j) * WP * 8 + x * 64, requant(acc[j].to_accum(), t[j], q));
    }
  }
}
