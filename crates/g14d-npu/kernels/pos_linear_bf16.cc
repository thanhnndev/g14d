// Position-wise linear (g14d_npu::ops::dprnn::PosLinear): for every position p < W,
//   y[p][0..GO) = b + sum_k x[p][k] W[k][0..GO)   (k over x0's K0 channels, then x1's K1 channels)
// x0 [W][K0], x1 [W][K1] bf16 (x1 optional, -1); y f32 [W][GO]. W a multiple of 4, GO of 8, K0 and K1 of 8.
// Accumulate mode: no bias chunk, y += X W.
// A matrix product on the native 4x8x8 bf16 mmul (f32 accumulation): Y[4 positions][8 outputs] += X[4][8] W[8][8].
// Stream: one chunk with the bias (GO f32), then weight tiles [K/8][GO/8][8][8] (row-major tiles), KB whole k-blocks
// (GO/8 tiles each) per chunk, each chunk zero-padded.
#include "ops_common.h"
using namespace g14d;

struct Ctx {
  int32_t x0, k0, x1, k1, y, w, go, relu, bias, k, pad[6];
};

using MM = aie::mmul<4, 8, 8, bfloat16, bfloat16>;

static inline aie::vector<bfloat16, 32> rows4(const bfloat16 *x, int xs) {
  return aie::concat(aie::load_v<8>(x), aie::load_v<8>(x + xs), aie::load_v<8>(x + 2 * xs), aie::load_v<8>(x + 3 * xs));
}

extern "C" {

void g14d_posl_begin(uint8_t *a, int32_t ctx, int32_t x0, int32_t k0, int32_t x1, int32_t k1, int32_t y, int32_t w,
                     int32_t go, int32_t relu) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  // relu bit 0: ReLU at the end; bit 1: accumulate into y (no bias chunk)
  c->x0 = x0, c->k0 = k0, c->x1 = x1, c->k1 = k1, c->y = y, c->w = w, c->go = go, c->relu = relu & 1;
  c->bias = (relu >> 1) & 1, c->k = 0;
}

void g14d_posl_chunk(uint8_t *a, bfloat16 *wt, int32_t ctx) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  float *Y = at<float>(a, c->y);
  const int go = c->go, W = c->w, K = c->k0 + c->k1, NB = go / 8;
  if (!c->bias) {
    const float *b = (const float *)wt;
    for (int p = 0; p < W; p++)
      for (int q = 0; q < go; q += 8) aie::store_v(Y + p * go + q, aie::load_v<8>(b + q));
    c->bias = 1;
    return;
  }
  if (c->k >= K) return;
#ifdef SKIP_POSL
  c->k = K;
  return;
#endif
  const int kbpc = (G14D_CH / 64) / NB;
  int R = (K - c->k) / 8;
  if (R > kbpc) R = kbpc;
  // the chunk's k-blocks: their x columns
  const bfloat16 *X[8];
  int xs[8];
  for (int b = 0; b < R; b++) {
    const int k = c->k + 8 * b;
    const bool first = k < c->k0;
    X[b] = first ? at<bfloat16>(a, c->x0) + k : at<bfloat16>(a, c->x1) + (k - c->k0);
    xs[b] = first ? c->k0 : c->k1;
  }
  for (int p = 0; p < W; p += 4) {
    float *yp = Y + p * go;
    for (int nb = 0; nb < NB; nb++) {
      float *yc = yp + 8 * nb;
      aie::accum<accfloat, 32> acc;
      acc.from_vector(aie::concat(aie::load_v<8>(yc), aie::load_v<8>(yc + go), aie::load_v<8>(yc + 2 * go), aie::load_v<8>(yc + 3 * go)));
      MM m(acc);
      for (int b = 0; b < R; b++) m.mac(rows4(X[b] + p * xs[b], xs[b]), aie::load_v<64>(wt + 64 * (b * NB + nb)));
      aie::vector<float, 32> v = m.to_accum().template to_vector<float>();
      aie::store_v(yc, v.extract<8>(0));
      aie::store_v(yc + go, v.extract<8>(1));
      aie::store_v(yc + 2 * go, v.extract<8>(2));
      aie::store_v(yc + 3 * go, v.extract<8>(3));
    }
  }
  c->k += 8 * R;
  if (c->k == K && c->relu)
    for (int j = 0; j < W * go; j += 16) stv(Y + j, aie::max(ld(Y + j), vs(0.0f)));
}
}
