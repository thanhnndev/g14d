// GRU gate update for 16 hidden units at every position (g14d_npu::ops::gru_gates), after position-wise projections
// gi = Wi x + bi and gh = Wh h + bh of those units' rows, laid out [W][48] as r(16) | z(16) | n(16):
//   r = sig(gi_r + gh_r), z = sig(gi_z + gh_z), n = tanh(gi_n + r gh_n), h' = (h - n) z + n
// hs: state bf16 [W][64] (read), hn: new state bf16 [W][64] (units u0 .. u0+15 written). commit = 1 copies hn to hs
// (call it with the last group). Run a batch of per-position GRU cells (DPDFNet2's inter-frame GRU) group by group.
#include "ops_common.h"
using namespace g14d;

extern "C" {
void g14d_gates_begin(uint8_t *a, int32_t gi, int32_t gh, int32_t hs, int32_t hn, int32_t u0, int32_t w, int32_t commit) {
  rnd();
#ifdef SKIP_GATES
  return;
#endif
  const float *GI = at<float>(a, gi), *GH = at<float>(a, gh);
  bfloat16 *HS = at<bfloat16>(a, hs), *HN = at<bfloat16>(a, hn);
  for (int p = 0; p < w; p++) {
    const float *i = GI + 48 * p, *h = GH + 48 * p;
    V r = sig16f(vadd(ld(i), ld(h)));
    V z = sig16f(vadd(ld(i + 16), ld(h + 16)));
    V n = tanh16f(vadd(ld(i + 32), vmulf(r, ld(h + 32))));
    V ho = tof(aie::load_v<16>(HS + 64 * p + u0));
    aie::store_v(HN + 64 * p + u0, tobf(vadd(vmulf(vsub(ho, n), z), n)));
  }
  if (commit)
    for (int j = 0; j < 64 * w; j += 32) aie::store_v(HS + j, aie::load_v<32>(HN + j));
}
void g14d_gates_chunk(uint8_t *, bfloat16 *, int32_t) {}
}
