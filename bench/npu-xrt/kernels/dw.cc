// g14d SFace: depthwise 3x3 int8 conv (stride DW_S, pad 1) with int32 bias, per-channel requantisation and PReLU.
// One output row per call, one block of DW_CB channels.
//   top/mid/bot  [CB/8][WP][8] int8 input rows y-1, y, y+1 (stride 2: 2y-1, 2y, 2y+1); flags bit0: no top row,
//                bit1: no bottom row (that row is zero padding; its pointer is not read)
//   prm  [CB/8][9][4][8] int8 weights (tap ky*3+kx, 4 copies, channel) | bias i32[CB] | mp i16[CB] | mn i16[CB]
//   out  [CB/8][WPO][8] int8; columns >= the real output width are left unspecified
// Real input width DW_W; WP, WPO are the padded widths (multiples of 8).
#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" void DW_SYMBOL(const int8_t *__restrict top, const int8_t *__restrict mid, const int8_t *__restrict bot,
                          const int8_t *__restrict prm, int8_t *__restrict out, const int32_t shift,
                          const int32_t flags) {
  constexpr int W = DW_W, WP = DW_WP, WPO = DW_WPO, CB = DW_CB, S = DW_S;
  constexpr int XB = (W + 3) / 4;          // 4-pixel blocks over the stride-1 row
  constexpr int PADW = (XB * 4 + 2 + 4);   // zero-padded row copy, in pixels
  static_assert(CB % 8 == 0, "channels in groups of 8");
  alignas(64) static int8_t pad[3][PADW * 8];
  alignas(64) static int8_t full[XB * 4 * 8];
  const int32_t *bias = (const int32_t *)(prm + CB * 36);
  const int16_t *mp = (const int16_t *)(prm + CB * 36 + CB * 4);
  const int16_t *mn = mp + CB;
  const int8_t *rows[3] = {top, mid, bot};
  const bool have[3] = {!(flags & 1), true, !(flags & 2)};

  const aie::saturation_mode saved_sat = aie::swap_saturation(aie::saturation_mode::saturate);
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::positive_inf);

  for (int g = 0; g < CB / 8; g++) {
    // pixel p of the row sits at pad[..][(p + 1) * 8]; pixels -1 and >= W are zero
    for (int r = 0; r < 3; r++) {
      int8_t *d = pad[r];
      for (int i = 0; i < PADW * 8; i += 32)
        aie::store_v(d + i, aie::zeros<int8, 32>());
      if (have[r]) {
        const int8_t *s = rows[r] + g * WP * 8;
        for (int p = 0; p < W; p++)
          *(uint64_t *)(d + (p + 1) * 8) = *(const uint64_t *)(s + p * 8);
      }
    }
    aie::vector<int8, 32> w[9];
    for (int t = 0; t < 9; t++)
      w[t] = aie::load_v<32>(prm + g * 288 + t * 32);
    aie::vector<int32, 32> b32;
    aie::vector<int16, 32> mp32, mn32;
    for (int p = 0; p < 4; p++) {
      b32.insert(p, aie::load_v<8>(bias + g * 8));
      mp32.insert(p, aie::load_v<8>(mp + g * 8));
      mn32.insert(p, aie::load_v<8>(mn + g * 8));
    }
    for (int xb = 0; xb < XB; xb++) {
      aie::accum<acc32, 32> acc;
      acc.from_vector(b32, 0);
      for (int ky = 0; ky < 3; ky++)
        for (int kx = 0; kx < 3; kx++)
          acc = aie::mac(acc, aie::load_unaligned_v<32>(pad[ky] + (xb * 4 + kx) * 8, 8), w[ky * 3 + kx]);
      aie::vector<int32, 32> v = acc.template to_vector<int32>(0);
      aie::vector<int16, 32> m = aie::select(mn32, mp32, aie::ge(v, 0));
      aie::accum<acc64, 32> r = aie::mul(v, m);
      aie::vector<int8, 32> y = r.template to_vector<int8>(shift);
      if constexpr (S == 1)
        aie::store_unaligned_v(out + g * WPO * 8 + xb * 32, y, 8);
      else
        aie::store_v(full + xb * 32, y);
    }
    if constexpr (S == 2)
      for (int xo = 0; xo < (W + 1) / 2; xo++)
        *(uint64_t *)(out + g * WPO * 8 + xo * 8) = *(const uint64_t *)(full + xo * 16);
  }
  aie::set_rounding(saved_rnd);
  aie::set_saturation(saved_sat);
}
