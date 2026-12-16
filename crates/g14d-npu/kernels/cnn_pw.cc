// g14d ops::cnn: int8 1x1 convolution of one row, one block of OB output channels.
//   act [IC/8][WP][8];  out [OB/8][WP][8]
//   prm [OB/8][IC/8][8][8] weights (ic, oc) | tail[OB/8]  (and with RES: i8[8] residual weight + 56 bytes, per group)
//   res [OB/8][WP][8], with RES: acc += res * residual weight (a residual addition before the requantisation)
// Must match ops::cnn::conv bit for bit.
#include "cnn_common.h"

namespace {
constexpr int WP = CNN_WP, IC = CNN_IC, OB = CNN_OB, RES = CNN_RES;
constexpr int XB = WP / 8, OG = OB / 8;
// NX pixel blocks x NO channel groups share loads and keep the multiplier fed.
constexpr int NX = XB % 4 == 0 ? 4 : XB % 2 == 0 ? 2 : 1;
constexpr int NO = OG % (4 / NX) == 0 ? 4 / NX : 1;
using MMUL = aie::mmul<8, 8, 8, int8, int8>;
} // namespace

extern "C" void CNN_SYMBOL(const int8_t *__restrict act, const int8_t *__restrict res, const int8_t *__restrict prm,
                           int8_t *__restrict out, const int32_t post) {
#ifdef KERNEL_NOP
  return;
#endif
  Modes modes;
  const Post q(post);
  const int8_t *tails = prm + IC * OB;
  for (int og = 0; og < OG; og += NO) {
    Tail t[NO];
    A64 seed[NO];
#pragma clang loop unroll(full)
    for (int j = 0; j < NO; j++) {
      t[j] = tail(tails + (og + j) * 64);
      seed[j].from_vector(t[j].b, 0);
    }
    for (int x = 0; x < XB; x += NX) {
      MMUL acc[NX][NO];
#pragma clang loop unroll(full)
      for (int i = 0; i < NX; i++)
#pragma clang loop unroll(full)
        for (int j = 0; j < NO; j++)
          acc[i][j] = seed[j];
      AIE_PREPARE_FOR_PIPELINING
      AIE_LOOP_MIN_ITERATION_COUNT(IC / 8)
      for (int ic = 0; ic < IC / 8; ic++) {
        V64 b[NO];
#pragma clang loop unroll(full)
        for (int j = 0; j < NO; j++)
          b[j] = aie::load_v<64>(prm + ((og + j) * (IC / 8) + ic) * 64);
#pragma clang loop unroll(full)
        for (int i = 0; i < NX; i++) {
          const V64 a = aie::load_v<64>(act + ic * WP * 8 + (x + i) * 64);
#pragma clang loop unroll(full)
          for (int j = 0; j < NO; j++)
            acc[i][j].mac(a, b[j]);
        }
      }
#pragma clang loop unroll(full)
      for (int i = 0; i < NX; i++)
#pragma clang loop unroll(full)
        for (int j = 0; j < NO; j++) {
          A64 a = acc[i][j].to_accum();
          if constexpr (RES)
            a = aie::mac(a, aie::load_v<64>(res + (og + j) * WP * 8 + (x + i) * 64),
                         every_pixel(tails + OG * 64 + (og + j) * 64));
          aie::store_v(out + (og + j) * WP * 8 + (x + i) * 64, requant(a, t[j], q));
        }
    }
  }
}
