// g14d SFace: depthwise 3x3 int8 conv (stride DW_S, pad 1) with int32 bias, per-channel requantisation and PReLU.
// One output row per call, one block of DW_CB channels.
//   top/mid/bot  [CB/8][WP][8] int8 input rows y-1, y, y+1 (stride 2: 2y-1, 2y, 2y+1); flags bit0: no top row,
//                bit1: no bottom row (that row is zero padding; its pointer is not read). Columns W..WP-1 of the
//                rows are overwritten with zeros (they are the right padding).
//   prm  [CB/8][9][4][8] int8 weights (tap ky*3+kx, 4 copies, channel)
//        | per group of 8 channels: bias i32[32] | mp i16[32] | mn i16[32]  (8 values repeated 4 times)
//   out  [CB/8][WPO][8] int8; columns >= the real output width are left unspecified
// Vectors are 4 pixels x 8 channels; the left/right neighbours come from shuffling the aligned blocks next to them,
// two blocks per step. A missing (padding) row is read from `mid` with zero weights, so the loop has no branches.
// -DKERNEL_NOP returns at once (to time data movement alone).
#include <stdint.h>
#include <aie_api/aie.hpp>

namespace {
constexpr int W = DW_W, WP = DW_WP, WPO = DW_WPO, CB = DW_CB, S = DW_S;
constexpr int XB = WP / 4;  // 4-pixel blocks
constexpr int TAIL = 32 * 4 + 32 * 2 * 2;
static_assert(CB % 8 == 0 && WP % 8 == 0, "groups of 8");
} // namespace

extern "C" void DW_SYMBOL(int8_t *__restrict top, int8_t *__restrict mid, int8_t *__restrict bot,
                          const int8_t *__restrict prm, int8_t *__restrict out, const int32_t shift,
                          const int32_t flags) {
  const int8_t *tails = prm + CB * 36;
  const bool no_top = flags & 1, no_bot = flags & 2;
  // A missing row is read from `mid` with zero weights.
  int8_t *t = no_top ? mid : top;
  int8_t *b = no_bot ? mid : bot;
  const aie::vector<int8, 32> zero = aie::zeros<int8, 32>();
#ifdef KERNEL_NOP
  return;
#endif
  const aie::saturation_mode saved_sat = aie::swap_saturation(aie::saturation_mode::saturate);
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::positive_inf);

  if constexpr (W < WP) {
    int8_t *rows[3] = {t, mid, b};
    for (int r = 0; r < 3; r++)
      for (int g = 0; g < CB / 8; g++)
        for (int p = W; p < WP; p++)
          *(uint64_t *)(rows[r] + g * WP * 8 + p * 8) = 0;
  }

  // weights of a missing row are read as zeros from here
  alignas(32) static const int8_t zw[96] = {};
  static_assert(XB % 2 == 0, "pairs of 4-pixel blocks");
  for (int g = 0; g < CB / 8; g++) {
    const int8_t *wg = prm + g * 288;
    const int8_t *wt = no_top ? zw : wg;            // taps 0..2
    const int8_t *wm = wg + 96;                     // taps 3..5
    const int8_t *wb = no_bot ? zw : wg + 192;      // taps 6..8
    const int8_t *tail = tails + g * TAIL;
    const int8_t *i0 = t + g * WP * 8, *i1 = mid + g * WP * 8, *i2 = b + g * WP * 8;
    int8_t *o = out + g * WPO * 8;

    auto emit = [&](int xb, const aie::accum<acc32, 32> &acc) __attribute__((always_inline)) {
      aie::vector<int32, 32> v = acc.template to_vector<int32>(0);
      aie::vector<int16, 32> mp = aie::load_v<32>((const int16_t *)(tail + 128));
      aie::vector<int16, 32> mn = aie::load_v<32>((const int16_t *)(tail + 192));
      aie::vector<int16, 32> m = aie::select(mn, mp, aie::ge(v, 0));
      aie::accum<acc64, 32> rq = aie::mul(v, m);
      aie::vector<int8, 32> y = rq.template to_vector<int8>(shift);
      if constexpr (S == 1) {
        aie::store_v(o + xb * 32, y);
      } else {
        alignas(32) int8_t tmp[32];
        aie::store_v(tmp, y);
        *(uint64_t *)(o + xb * 16) = *(const uint64_t *)tmp;
        *(uint64_t *)(o + xb * 16 + 8) = *(const uint64_t *)(tmp + 16);
      }
    };
    // Two blocks (a = xb, b = xb + 1) per step; p = block xb - 1, n = block xb + 2.
    auto row = [&](aie::accum<acc32, 32> &aa, aie::accum<acc32, 32> &ab, aie::vector<int8, 32> p,
                   aie::vector<int8, 32> a, aie::vector<int8, 32> bb, aie::vector<int8, 32> n, const int8_t *w)
        __attribute__((always_inline)) {
      const aie::vector<int8, 32> k0 = aie::load_v<32>(w), k1 = aie::load_v<32>(w + 32), k2 = aie::load_v<32>(w + 64);
      aa = aie::mac(aa, aie::shuffle_up_fill(a, p, 8), k0);
      ab = aie::mac(ab, aie::shuffle_up_fill(bb, a, 8), k0);
      aa = aie::mac(aa, a, k1);
      ab = aie::mac(ab, bb, k1);
      aa = aie::mac(aa, aie::shuffle_down_fill(a, bb, 8), k2);
      ab = aie::mac(ab, aie::shuffle_down_fill(bb, n, 8), k2);
    };
    aie::vector<int8, 32> p0 = zero, p1 = zero, p2 = zero;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_MIN_ITERATION_COUNT(XB / 2)
    for (int xb = 0; xb < XB; xb += 2) {
      const bool last = xb + 2 >= XB;
      aie::accum<acc32, 32> aa, ab;
      aa.from_vector(aie::load_v<32>((const int32_t *)tail), 0);
      ab = aa;
      aie::vector<int8, 32> a0 = aie::load_v<32>(i0 + xb * 32), b0 = aie::load_v<32>(i0 + xb * 32 + 32);
      aie::vector<int8, 32> a1 = aie::load_v<32>(i1 + xb * 32), b1 = aie::load_v<32>(i1 + xb * 32 + 32);
      aie::vector<int8, 32> a2 = aie::load_v<32>(i2 + xb * 32), b2 = aie::load_v<32>(i2 + xb * 32 + 32);
      // block xb + 2 does not exist on the last step: it is the zero padding right of the row
      aie::vector<int8, 32> n0 = last ? zero : aie::load_v<32>(i0 + xb * 32 + 64);
      aie::vector<int8, 32> n1 = last ? zero : aie::load_v<32>(i1 + xb * 32 + 64);
      aie::vector<int8, 32> n2 = last ? zero : aie::load_v<32>(i2 + xb * 32 + 64);
      row(aa, ab, p0, a0, b0, n0, wt);
      row(aa, ab, p1, a1, b1, n1, wm);
      row(aa, ab, p2, a2, b2, n2, wb);
      emit(xb, aa);
      emit(xb + 1, ab);
      p0 = b0; p1 = b1; p2 = b2;
    }
  }
  aie::set_rounding(saved_rnd);
  aie::set_saturation(saved_sat);
}
