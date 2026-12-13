// g14d: 2x2 max-pool, stride 2, int8, AIE2P. One output row per call, one block of MP_CB channels.
//   r0, r1  [CB/8][WPI][8] int8 input rows 2y, 2y+1
//   out     [CB/8][WPO][8] int8; columns >= the real output width are left unspecified
// Max-pool commutes with the monotonic requantisation, so it is exact on the int8 values.
#include <stdint.h>
#include <aie_api/aie.hpp>

namespace {
constexpr int WPI = MP_WPI, WPO = MP_WPO, CB = MP_CB;
// 8 input pixels (64 bytes) -> 4 output pixels (32 bytes) per step
constexpr int STEPS = (WPI / 8) < (WPO / 4) ? (WPI / 8) : (WPO / 4);
static_assert(WPI % 8 == 0 && WPO % 4 == 0 && CB % 8 == 0, "groups of 8");
} // namespace

extern "C" void MP_SYMBOL(const int8_t *__restrict r0, const int8_t *__restrict r1, int8_t *__restrict out) {
#ifdef KERNEL_NOP
  return;
#endif
  for (int g = 0; g < CB / 8; g++) {
    const int8_t *a = r0 + g * WPI * 8, *b = r1 + g * WPI * 8;
    int8_t *o = out + g * WPO * 8;
    AIE_PREPARE_FOR_PIPELINING
    for (int k = 0; k < STEPS; k++) {
      aie::vector<int8, 64> m = aie::max(aie::load_v<64>(a + k * 64), aie::load_v<64>(b + k * 64));
      // pixels 0,2,4,6 and 1,3,5,7 (8 channels each)
      aie::vector<int8, 32> even = aie::filter_even(m, 8), odd = aie::filter_odd(m, 8);
      aie::store_v(o + k * 32, aie::max(even, odd));
    }
  }
}
