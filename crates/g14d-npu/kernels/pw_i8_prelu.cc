// g14d SFace: pointwise (1x1) int8 conv with int32 bias, per-channel requantisation and PReLU, AIE2P.
// One input row per call, one block of PW_OB output channels.
//   act  [IC/8][WP][8]        int8
//   prm  [OB/8][IC/8][8][8]   int8 weights (ic, oc)
//        | per group of 8 channels: bias i32[64] | mp i16[64] | mn i16[64]  (each 8 values repeated 8 times)
//   out  [OB/8][WP][8]        int8
// Per channel: acc = bias + sum(x*w); m = acc >= 0 ? mp : mn; y = sat8((acc*m + 2^(S-1)) >> S).
// Must match crates/g14d-face/src/quant.rs bit for bit.
// Tiles of NX 8-pixel blocks x NO 8-channel groups (NX*NO accumulators, kept in registers by full unrolling) keep
// the MAC unit fed. -DKERNEL_NOP returns at once (to time data movement alone).
#include <stdint.h>
#include <aie_api/aie.hpp>

namespace {
constexpr int WP = PW_WP, IC = PW_IC, OB = PW_OB;
constexpr int XB = WP / 8, OG = OB / 8;
constexpr int NX = XB % 4 == 0 ? 4 : XB % 2 == 0 ? 2 : 1;
constexpr int NO = (4 / NX) <= OG && OG % (4 / NX) == 0 ? 4 / NX : 1;
static_assert(WP % 8 == 0 && IC % 8 == 0 && OB % 8 == 0, "multiples of 8");
using MMUL = aie::mmul<8, 8, 8, int8, int8>;
constexpr int TAIL = 64 * 4 + 64 * 2 * 2;  // bias + mp + mn per group

inline __attribute__((always_inline)) aie::vector<int8, 64> requant(const aie::accum<acc32, 64> &acc,
                                                                     const int8_t *tail, int shift) {
  aie::vector<int32, 64> v = acc.template to_vector<int32>(0);
  aie::vector<int16, 64> mp = aie::load_v<64>((const int16_t *)(tail + 256));
  aie::vector<int16, 64> mn = aie::load_v<64>((const int16_t *)(tail + 384));
  aie::vector<int16, 64> m = aie::select(mn, mp, aie::ge(v, 0));
  aie::accum<acc64, 64> r = aie::mul(v, m);
  return r.template to_vector<int8>(shift);
}
} // namespace

extern "C" void PW_SYMBOL(const int8_t *__restrict act, const int8_t *__restrict prm, int8_t *__restrict out,
                          const int32_t shift) {
  const int8_t *tails = prm + IC * OB;
#ifdef KERNEL_NOP
  return;
#endif
  const aie::saturation_mode saved_sat = aie::swap_saturation(aie::saturation_mode::saturate);
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::positive_inf);

  for (int og = 0; og < OG; og += NO) {
    aie::accum<acc32, 64> seed[NO];
#pragma clang loop unroll(full)
    for (int j = 0; j < NO; j++)
      seed[j].from_vector(aie::load_v<64>((const int32_t *)(tails + (og + j) * TAIL)), 0);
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
        aie::vector<int8, 64> b[NO];
#pragma clang loop unroll(full)
        for (int j = 0; j < NO; j++)
          b[j] = aie::load_v<64>(prm + ((og + j) * (IC / 8) + ic) * 64);
#pragma clang loop unroll(full)
        for (int i = 0; i < NX; i++) {
          aie::vector<int8, 64> a = aie::load_v<64>(act + ic * WP * 8 + (x + i) * 64);
#pragma clang loop unroll(full)
          for (int j = 0; j < NO; j++)
            acc[i][j].mac(a, b[j]);
        }
      }
#pragma clang loop unroll(full)
      for (int i = 0; i < NX; i++)
#pragma clang loop unroll(full)
        for (int j = 0; j < NO; j++)
          aie::store_v(out + (og + j) * WP * 8 + (x + i) * 64, requant(acc[i][j], tails + (og + j) * TAIL, shift));
    }
  }
  aie::set_rounding(saved_rnd);
  aie::set_saturation(saved_sat);
}
