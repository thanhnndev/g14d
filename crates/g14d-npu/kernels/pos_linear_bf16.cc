// Position-wise linear (g14d_npu::ops::pos_linear): for every position p < W,
//   y[p][0..GO) = b + sum_k x[p][k] W[k][0..GO)   (k over x0's K0 channels, then x1's K1 channels)
// x0 [W][K0], x1 [W][K1] bf16 (x1 optional, -1); y f32 [W][GO], GO a multiple of 16 and <= 64; optional ReLU.
// Weights streamed input-major (each input channel's GO outputs), so every product is a broadcast MAC over outputs.
// Stream: bias (GO f32 = 2 GO slots), then W [K0 + K1][GO], zero-padded to whole chunks.
#include "ops_common.h"
using namespace g14d;

struct Ctx {
  int32_t x0, k0, x1, k1, y, w, go, relu, nb, k, q, done;
  int32_t pad[4];
  float bias[64];
};

extern "C" {

void g14d_posl_begin(uint8_t *a, int32_t ctx, int32_t x0, int32_t k0, int32_t x1, int32_t k1, int32_t y, int32_t w,
                     int32_t go, int32_t relu) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  c->x0 = x0, c->k0 = k0, c->x1 = x1, c->k1 = k1, c->y = y, c->w = w, c->go = go, c->relu = relu;
  c->nb = c->k = c->q = c->done = 0;
}

void g14d_posl_chunk(uint8_t *a, bfloat16 *wt, int32_t ctx) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  if (c->done) return;
  float *Y = at<float>(a, c->y);
  const int go = c->go, W = c->w, K = c->k0 + c->k1;
  for (int u = 0; u < G14D_CH / 16; u++) {
    const bfloat16 *unit = wt + 16 * u;
    if (c->nb < go) { // bias: 8 f32 per unit
      for (int i = 0; i < 8; i++) c->bias[c->nb + i] = ((const float *)unit)[i];
      c->nb += 8;
      if (c->nb == go)
        for (int p = 0; p < W; p++)
          for (int q = 0; q < go; q += 16) stv(Y + p * go + q, ld(c->bias + q));
      continue;
    }
    const int k = c->k, q = 16 * c->q;
    const bfloat16 *X = k < c->k0 ? at<bfloat16>(a, c->x0) + k : at<bfloat16>(a, c->x1) + (k - c->k0);
    const int xs = k < c->k0 ? c->k0 : c->k1;
    aie::vector<bfloat16, 16> wv = aie::load_v<16>(unit);
    for (int p = 0; p < W; p++) {
      aie::accum<accfloat, 16> acc;
      acc.from_vector(ld(Y + p * go + q));
      acc = aie::mac(acc, aie::broadcast<bfloat16, 16>(X[p * xs]), wv);
      stv(Y + p * go + q, acc.to_vector<float>());
    }
    if (++c->q == go / 16) {
      c->q = 0;
      if (++c->k == K) {
        if (c->relu)
          for (int j = 0; j < W * go; j += 16) stv(Y + j, aie::max(ld(Y + j), vs(0.0f)));
        c->done = 1;
        return;
      }
    }
  }
}
}
