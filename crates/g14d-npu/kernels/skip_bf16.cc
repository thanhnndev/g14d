// Skip path (g14d_npu::ops::conv::Skip): y[p][c] += relu(s[c] e[p][c] + b[c]) over n positions of 64 channels; y f32,
// e bf16. Stream: s | b (128 f32, one chunk). f32-exact (s e via the 3-way split).
#include "ops_common.h"
using namespace g14d;

struct Ctx {
  int32_t e, y, n, pad[13];
};

extern "C" {
void g14d_skip_begin(uint8_t *a, int32_t ctx, int32_t e, int32_t y, int32_t n) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  c->e = e, c->y = y, c->n = n;
}
void g14d_skip_chunk(uint8_t *a, bfloat16 *wt, int32_t ctx) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  const float *sb = (const float *)wt;
  const bfloat16 *E = at<bfloat16>(a, c->e);
  float *Y = at<float>(a, c->y);
  for (int p = 0; p < c->n; p++)
    for (int q = 0; q < 64; q += 16) {
      V v = aie::max(vadd(vmul(ld(sb + q), tof(aie::load_v<16>(E + 64 * p + q))), ld(sb + 64 + q)), vs(0.0f));
      stv(Y + 64 * p + q, vadd(ld(Y + 64 * p + q), v));
    }
}
}
