// Grouped linear, weights streamed every step (g14d_npu::ops::linear): y[g*GO + o] = b + sum_i x[g*GI + i] W[g][i][o],
// optional ReLU. Weight layout as stored by ONNX MatMul ([G][GI][GO], input-major), so each input element scales one
// GO-long weight row (GO multiple of 16; pad 60 -> 64 on the Rust side). Sizes at run time.
//
// Stream: biases G*GO f32 (two bf16 slots each) first, then the weights, zero-padded to whole chunks.
// x: bf16 in the arena; y: f32 accumulator; yb: bf16 copy of the output (after ReLU), or -1.
#include "ops_common.h"
using namespace g14d;

struct Ctx {
  int32_t G, gi, go, relu, x, y, yb, nb, g, i, p, done, pad[4];
};

extern "C" {

void g14d_lin_begin(uint8_t *a, int32_t ctx, int32_t x, int32_t y, int32_t yb, int32_t G, int32_t gi, int32_t go,
                    int32_t relu) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  c->G = G, c->gi = gi, c->go = go, c->relu = relu, c->x = x, c->y = y, c->yb = yb;
  c->nb = c->g = c->i = c->p = c->done = 0;
}

static void finish(uint8_t *a, Ctx *c) {
  float *y = at<float>(a, c->y);
  const int n = c->G * c->go;
  if (c->relu)
    for (int j = 0; j < n; j += 16) stv(y + j, aie::max(ld(y + j), vs(0.0f)));
  if (c->yb >= 0) {
    bfloat16 *B = at<bfloat16>(a, c->yb);
    for (int j = 0; j < n; j += 16) aie::store_v(B + j, tobf(ld(y + j)));
  }
  c->done = 1;
}

void g14d_lin_chunk(uint8_t *a, bfloat16 *w, int32_t ctx) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  if (c->done) return;
  float *y = at<float>(a, c->y);
  const bfloat16 *x = at<bfloat16>(a, c->x);
  const int nbias = c->G * c->go;
  int u = 0; // 16-element units of this chunk
  if (c->nb < nbias) {
    const float *src = (const float *)w;
    int n = nbias - c->nb;
    if (n > G14D_CH / 2) n = G14D_CH / 2;
    for (int j = 0; j < n; j += 16) stv(y + c->nb + j, ld(src + j));
    c->nb += n;
    u = n / 8;
  }
  const int pu = c->go / 16;
  int g = c->g, i = c->i, p = c->p;
  float *yg = y + g * c->go;
  bfloat16 xv = x[g * c->gi + i];
  for (; u < G14D_CH / 16 && g < c->G; u++) {
    aie::accum<accfloat, 16> acc;
    acc.from_vector(ld(yg + 16 * p));
    acc = aie::mac(acc, aie::broadcast<bfloat16, 16>(xv), aie::load_v<16>(w + 16 * u));
    stv(yg + 16 * p, acc.to_vector<float>());
    if (++p == pu) {
      p = 0;
      if (++i == c->gi) {
        i = 0;
        ++g;
        yg += c->go;
      }
      if (g < c->G) xv = x[g * c->gi + i];
    }
  }
  c->g = g, c->i = i, c->p = p;
  if (g == c->G) finish(a, c);
}
}
