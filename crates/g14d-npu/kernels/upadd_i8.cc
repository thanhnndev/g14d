// g14d: y = sat8((up2(low)*ma + high*mb + 2^(S-1)) >> S), int8, AIE2P (YuNet's FPN: nearest 2x upsample + add).
// One output row per call, one block of UA_CB channels.
//   low   [CB/8][WPL][8] int8, row y/2 of the half-resolution input
//   high  [CB/8][WP][8]  int8, row y
//   out   [CB/8][WP][8]  int8; columns >= the real width are unspecified
// Must match crates/g14d-face/src/qyunet.rs (upadd_i8) bit for bit.
#include <stdint.h>
#include <aie_api/aie.hpp>

namespace {
constexpr int WPL = UA_WPL, WP = UA_WP, CB = UA_CB;
static_assert(WP % 8 == 0 && WPL * 2 >= WP && CB % 8 == 0, "shapes");
} // namespace

extern "C" void UA_SYMBOL(const int8_t *__restrict low, const int8_t *__restrict high, int8_t *__restrict out,
                          const int32_t ma, const int32_t mb, const int32_t shift) {
#ifdef KERNEL_NOP
  return;
#endif
  const aie::saturation_mode saved_sat = aie::swap_saturation(aie::saturation_mode::saturate);
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::positive_inf);
  const aie::vector<int16, 32> va = aie::broadcast<int16, 32>((int16_t)ma);
  const aie::vector<int16, 32> vb = aie::broadcast<int16, 32>((int16_t)mb);
  for (int g = 0; g < CB / 8; g++) {
    const int8_t *l = low + g * WPL * 8, *h = high + g * WP * 8;
    int8_t *o = out + g * WP * 8;
    for (int k = 0; k < WP / 8; k++) {
      // 4 low pixels -> 8 high pixels: each 8-channel pixel twice
      aie::vector<int8, 32> lv = aie::load_v<32>(l + k * 32);
      auto [u0, u1] = aie::interleave_zip(lv, lv, 8);
      aie::vector<int8, 64> hv = aie::load_v<64>(h + k * 64);
      aie::accum<acc32, 32> a0 = aie::mul(aie::unpack(u0), va);
      aie::accum<acc32, 32> a1 = aie::mul(aie::unpack(u1), va);
      a0 = aie::mac(a0, aie::unpack(hv.extract<32>(0)), vb);
      a1 = aie::mac(a1, aie::unpack(hv.extract<32>(1)), vb);
      aie::store_v(o + k * 64, aie::concat(a0.to_vector<int8>(shift), a1.to_vector<int8>(shift)));
    }
  }
  aie::set_rounding(saved_rnd);
  aie::set_saturation(saved_sat);
}
