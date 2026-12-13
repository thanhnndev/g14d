// GRU cell, weights streamed every step (g14d_npu::ops::gru). Sizes at run time; state h (f32) in the arena.
//
// Stream: Wi rows (3H x IN), Wh rows (3H x H), in the framework's gate-row order, then bi, bh as 6H f32 (two bf16
// slots each), zero-padded to whole chunks. MACs bf16 x bf16 -> f32 (x and h rounded to bf16); gates, h in f32.
// order 0: PyTorch r,z,n; 1: ONNX z,r,h with linear_before_reset. IN, H multiples of 64.
#include "ops_common.h"
using namespace g14d;

struct Ctx {
  int32_t n_in, h, order, phase, row, col, nb, hs, hb, work, z, pad[5];
  float part[64];
};

extern "C" {

// x: bf16[IN]; hs: f32[H] state; hb: bf16[H] copy of the new h, or -1; work: f32[12H]; z: bf16[IN + H].
void g14d_gru_begin(uint8_t *a, int32_t ctx, int32_t x, int32_t hs, int32_t hb, int32_t work, int32_t z,
                    int32_t n_in, int32_t h, int32_t order) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  c->n_in = n_in, c->h = h, c->order = order, c->phase = c->row = c->col = c->nb = 0;
  c->hs = hs, c->hb = hb, c->work = work, c->z = z;
  float *H = at<float>(a, hs);
  if (reset(a))
    for (int j = 0; j < h; j += 16) stv(H + j, vs(0.0f));
  bfloat16 *Z = at<bfloat16>(a, z), *X = at<bfloat16>(a, x);
  for (int j = 0; j < n_in; j += 32) aie::store_v(Z + j, aie::load_v<32>(X + j));
  for (int j = 0; j < h; j += 16) aie::store_v(Z + n_in + j, tobf(ld(H + j)));
  for (int j = 0; j < 64; j += 16) stv(c->part + j, vs(0.0f));
}

static void finish(uint8_t *a, Ctx *c) {
  const int h = c->h;
  float *gi = at<float>(a, c->work), *gh = gi + 3 * h, *bias = gi + 6 * h, *H = at<float>(a, c->hs);
  for (int j = 0; j < 3 * h; j += 16) {
    stv(gi + j, vadd(ld(gi + j), ld(bias + j)));
    stv(gh + j, vadd(ld(gh + j), ld(bias + 3 * h + j)));
  }
  const int R = c->order == 0 ? 0 : h, Z = c->order == 0 ? h : 0;
  for (int j = 0; j < h; j += 16) {
    V r = sig16(vadd(ld(gi + R + j), ld(gh + R + j)));
    V z = sig16(vadd(ld(gi + Z + j), ld(gh + Z + j)));
    V n = tanh16(vadd(ld(gi + 2 * h + j), vmul(r, ld(gh + 2 * h + j))));
    stv(H + j, vadd(vmul(vsub(ld(H + j), n), z), n));
  }
  if (c->hb >= 0) {
    bfloat16 *B = at<bfloat16>(a, c->hb);
    for (int j = 0; j < h; j += 16) aie::store_v(B + j, tobf(ld(H + j)));
  }
}

void g14d_gru_chunk(uint8_t *a, bfloat16 *w, int32_t ctx) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  const int h = c->h;
  float *gi = at<float>(a, c->work);
  const bfloat16 *Z = at<bfloat16>(a, c->z);
  aie::accum<accfloat, 64> acc;
  acc.from_vector(aie::load_v<64>(c->part));
  int seg = 0;
  while (seg < G14D_CH / 64 && c->phase < 3) {
    if (c->phase == 2) { // biases, raw f32
      const float *src = (const float *)(w + 64 * seg);
      int room = 32 * (G14D_CH / 64 - seg), n = 6 * h - c->nb;
      if (n > room) n = room;
      for (int i = 0; i < n; i += 16) stv(gi + 6 * h + c->nb + i, ld(src + i));
      c->nb += n;
      seg += n / 32;
      if (c->nb == 6 * h) {
        finish(a, c);
        c->phase = 3;
      }
      continue;
    }
    const int k = c->phase == 0 ? c->n_in : h;
    const bfloat16 *z = c->phase == 0 ? Z : Z + c->n_in;
    float *g = gi + (c->phase == 0 ? 0 : 3 * h);
    int n = (k - c->col) / 64;
    if (n > G14D_CH / 64 - seg) n = G14D_CH / 64 - seg;
    const bfloat16 *wp = w + 64 * seg;
    for (int i = 0; i < n; i++) acc = aie::mac(acc, aie::load_v<64>(wp + 64 * i), aie::load_v<64>(z + c->col + 64 * i));
    seg += n;
    c->col += 64 * n;
    if (c->col == k) {
      g[c->row] = aie::reduce_add(acc.to_vector<float>());
      acc = aie::zeros<accfloat, 64>();
      c->col = 0;
      if (++c->row == 3 * h) {
        c->row = 0;
        c->phase++;
      }
    }
  }
  aie::store_v(c->part, acc.to_vector<float>());
}
}
