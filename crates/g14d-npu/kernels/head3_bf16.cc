// One-output 3-tap conv over 64 channels + sigmoid (g14d_npu::ops::conv::Head3), e.g. DPDFNet2's ERB mask:
//   y[o] = sig(b + sum_c sum_t w[t][c] x[o + t - 1][c])     (x outside [0, W) is zero), global indices as in dw3.
// x bf16 rows x_p0 .. x_p0 + x_n - 1; y f32 [y_n], y_n a multiple of 16. Stream: w bf16 [3][64], then b as one f32
// (one chunk). Sigmoid f32-accurate.
#include "ops_common.h"
using namespace g14d;

struct Ctx {
  int32_t x, x_p0, x_n, y, y_p0, y_n, w_in, pad[9];
};

extern "C" {
void g14d_head3_begin(uint8_t *a, int32_t ctx, int32_t x, int32_t x_p0, int32_t x_n, int32_t y, int32_t y_p0,
                      int32_t y_n, int32_t w_in) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  c->x = x, c->x_p0 = x_p0, c->x_n = x_n, c->y = y, c->y_p0 = y_p0, c->y_n = y_n, c->w_in = w_in;
}

void g14d_head3_chunk(uint8_t *a, bfloat16 *wt, int32_t ctx) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  const bfloat16 *X = at<bfloat16>(a, c->x);
  float *Y = at<float>(a, c->y);
  const float b = ((const float *)(wt + 192))[0];
  for (int r = 0; r < c->y_n; r++) {
    const int o = c->y_p0 + r;
    aie::accum<accfloat, 16> acc = aie::zeros<accfloat, 16>();
    for (int t = 0; t < 3; t++) {
      const int i = o + t - 1;
      if (i < 0 || i >= c->w_in) continue;
      for (int q = 0; q < 64; q += 16)
        acc = aie::mac(acc, aie::load_v<16>(X + 64 * (i - c->x_p0) + q), aie::load_v<16>(wt + 64 * t + q));
    }
    Y[r] = aie::reduce_add(acc.to_vector<float>()) + b;
  }
  for (int r = 0; r < c->y_n; r += 16) stv(Y + r, sig16f(ld(Y + r)));
}
}
