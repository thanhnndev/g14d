// Depthwise 3-tap conv along positions over 64 channels (g14d_npu::ops::conv::Dw3), with global position indices so
// it runs on strips of a longer sequence:
//   y[o][c] = sum_t w[o % k][t][c] * x[(o / k) * s + t - 1][c]     (x outside [0, W) is zero)
// k = 1, stride s: a strided conv (s = 1, 2, 3); k > 1, s = 1: k sub-pixel phases (output o from input o / k).
// x holds input rows x_p0 .. x_p0 + x_n - 1 (bf16 [x_n][64]); y gets output rows y_p0 .. y_p0 + y_n - 1 (bf16, or f32
// when f32 = 1); output rows outside the sequence are zero. gap > 0: input rows from gap on sit one 64-byte FIFO
// header further on (x is a memtile join of two halves). Stream: w as bf16 [k][3][64] (one chunk). Products are exact (bf16 x bf16), summed in f32.
#include "ops_common.h"
using namespace g14d;

struct Ctx {
  int32_t x, x_p0, x_n, y, y_p0, y_n, w_in, s, k, f32, gap, pad[5];
};

extern "C" {
void g14d_dw3_begin(uint8_t *a, int32_t ctx, int32_t x, int32_t x_p0, int32_t x_n, int32_t y, int32_t y_p0,
                    int32_t y_n, int32_t w_in, int32_t s, int32_t k, int32_t f32, int32_t gap) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  c->x = x, c->x_p0 = x_p0, c->x_n = x_n, c->y = y, c->y_p0 = y_p0, c->y_n = y_n, c->w_in = w_in, c->s = s, c->k = k;
  c->f32 = f32, c->gap = gap;
}

void g14d_dw3_chunk(uint8_t *a, bfloat16 *wt, int32_t ctx) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  const bfloat16 *X = at<bfloat16>(a, c->x);
  const int out_len = c->k > 1 ? c->w_in * c->k : (c->w_in - 1) / c->s + 1;
  for (int r = 0; r < c->y_n; r++) {
    const int o = c->y_p0 + r;
    if (o < 0 || o >= out_len) { // a strip's padding rows: zero
      for (int q = 0; q < 64; q += 16)
        if (c->f32) stv(at<float>(a, c->y) + 64 * r + q, vs(0.0f));
        else aie::store_v(at<bfloat16>(a, c->y) + 64 * r + q, aie::zeros<bfloat16, 16>());
      continue;
    }
    const int j = o % c->k, p = (o / c->k) * c->s;
    const bfloat16 *w = wt + j * 192;
    for (int q = 0; q < 64; q += 16) {
      aie::accum<accfloat, 16> acc = aie::zeros<accfloat, 16>();
      for (int t = 0; t < 3; t++) {
        const int i = p + t - 1;
        if (i < 0 || i >= c->w_in) continue;
        const bfloat16 *xr = X + 64 * (i - c->x_p0) + (c->gap && i >= c->gap ? 32 : 0);
        acc = aie::mac(acc, aie::load_v<16>(xr + q), aie::load_v<16>(w + 64 * t + q));
      }
      if (c->f32) aie::store_v(at<float>(a, c->y) + 64 * r + q, acc.to_vector<float>());
      else aie::store_v(at<bfloat16>(a, c->y) + 64 * r + q, acc.to_vector<bfloat16>());
    }
  }
}
}
