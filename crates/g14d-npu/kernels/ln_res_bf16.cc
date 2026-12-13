// LayerNorm over 64 channels plus residual, at every position (g14d_npu::ops::ln_res):
//   y[p] = bf16(x[p] + (o[p] - mean) / sqrt(var + 1e-5) * gamma + beta)
// o f32 [W][64]; x, y bf16 [W][64] (y may be x). Stream: gamma | beta (128 f32 = 256 slots). f32-accurate math.
#include "ops_common.h"
using namespace g14d;

struct Ctx {
  int32_t o, x, y, w, nb, pad[11];
  float gb[128];
};

extern "C" {
void g14d_lnres_begin(uint8_t *a, int32_t ctx, int32_t o, int32_t x, int32_t y, int32_t w) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  c->o = o, c->x = x, c->y = y, c->w = w, c->nb = 0;
}

static void run(uint8_t *a, Ctx *c) {
  const float *O = at<float>(a, c->o);
  const bfloat16 *X = at<bfloat16>(a, c->x);
  bfloat16 *Y = at<bfloat16>(a, c->y);
  for (int p = 0; p < c->w; p++) {
    const float *op = O + 64 * p;
    V s = vs(0);
    for (int j = 0; j < 64; j += 16) s = vadd(s, ld(op + j));
    V mean = vmul(vs(aie::reduce_add(s)), vs(1.0f / 64));
    V q = vs(0);
    for (int j = 0; j < 64; j += 16) {
      V d = vsub(ld(op + j), mean);
      q = vadd(q, vmul(d, d));
    }
    V var = vadd(vmul(vs(aie::reduce_add(q)), vs(1.0f / 64)), vs(1e-5f));
    union { float f; uint32_t u; } y0 = {var[0]};
    y0.u = 0x5f3759df - (y0.u >> 1);
    V r = vs(y0.f);
    for (int it = 0; it < 4; it++) r = vmul(r, vsub(vs(1.5f), vmul(vmul(vs(0.5f), var), vmul(r, r))));
    for (int j = 0; j < 64; j += 16) {
      V v = vadd(vmul(vmul(vsub(ld(op + j), mean), r), ld(c->gb + j)), ld(c->gb + 64 + j));
      aie::store_v(Y + 64 * p + j, tobf(vadd(tof(aie::load_v<16>(X + 64 * p + j)), v)));
    }
  }
}

void g14d_lnres_chunk(uint8_t *a, bfloat16 *wt, int32_t ctx) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  if (c->nb == 128) return;
  for (int i = 0; i < 128; i += 16) stv(c->gb + i, ld((const float *)wt + i));
  c->nb = 128;
  run(a, c);
}
}
