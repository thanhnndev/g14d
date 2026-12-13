// g14d SFace: pointwise (1x1) int8 conv with int32 bias, per-channel requantisation and PReLU, AIE2P.
// One input row per call, one block of PW_OB output channels.
//   act  [IC/8][WP][8]        int8
//   prm  [OB/8][IC/8][8][8]   int8 weights (ic, oc) | bias i32[OB] | mp i16[OB] | mn i16[OB]
//   out  [OB/8][WP][8]        int8
// Per channel: acc = bias + sum(x*w); m = acc >= 0 ? mp : mn; y = sat8((acc*m + 2^(S-1)) >> S).
// Must match crates/g14d-face/src/quant.rs bit for bit.
#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" void PW_SYMBOL(const int8_t *__restrict act, const int8_t *__restrict prm, int8_t *__restrict out,
                          const int32_t shift) {
  constexpr int WP = PW_WP, IC = PW_IC, OB = PW_OB;
  static_assert(WP % 8 == 0 && IC % 8 == 0 && OB % 8 == 0, "multiples of 8");
  using MMUL = aie::mmul<8, 8, 8, int8, int8>;
  const int32_t *bias = (const int32_t *)(prm + IC * OB);
  const int16_t *mp = (const int16_t *)(prm + IC * OB + OB * 4);
  const int16_t *mn = mp + OB;

  const aie::saturation_mode saved_sat = aie::swap_saturation(aie::saturation_mode::saturate);
  const aie::rounding_mode saved_rnd = aie::swap_rounding(aie::rounding_mode::positive_inf);

  for (int ob = 0; ob < OB / 8; ob++) {
    const int8_t *w = prm + ob * (IC / 8) * 64;
    aie::vector<int32, 64> b64;
    aie::vector<int16, 64> mp64, mn64;
    for (int p = 0; p < 8; p++) {
      b64.insert(p, aie::load_v<8>(bias + ob * 8));
      mp64.insert(p, aie::load_v<8>(mp + ob * 8));
      mn64.insert(p, aie::load_v<8>(mn + ob * 8));
    }
    aie::accum<acc32, 64> seed;
    seed.from_vector(b64, 0);
    for (int x = 0; x < WP / 8; x++) {
      MMUL acc = seed;
      for (int ic = 0; ic < IC / 8; ic++)
        acc.mac(aie::load_v<64>(act + ic * WP * 8 + x * 64), aie::load_v<64>(w + ic * 64));
      aie::vector<int32, 64> v = acc.template to_vector<int32>(0);
      aie::vector<int16, 64> m = aie::select(mn64, mp64, aie::ge(v, 0));
      aie::accum<acc64, 64> r = aie::mul(v, m);
      aie::store_v(out + ob * WP * 8 + x * 64, r.template to_vector<int8>(shift));
    }
  }
  aie::set_rounding(saved_rnd);
  aie::set_saturation(saved_sat);
}
