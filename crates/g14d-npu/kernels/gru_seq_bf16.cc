// One direction of a GRU run over a sequence of W positions within one dispatch (g14d_npu::ops::gru_seq), e.g. one
// half of DPDFNet2's intra-frame bidirectional GRU. Input and hidden size 64. h starts at 0 every dispatch.
//
// The recurrent matrix R (192 x 64 bf16, kept column-major) stays in the arena for the whole sequence: gh = R h is 64
// broadcast MACs over the 192 gate rows per step. The input matrix W is streamed once per tile of T positions (T a
// multiple of 4) as 8x8 tiles, and the tile's input projections gx = X W^T + bi (T x 192 f32) are a matrix product on
// the native 4x8x8 bf16 mmul; the tile's inputs are packed into 4x8 blocks (xa, T x 64 bf16) first. Stream: R^T, then
// bi | bh (384 f32 = 768 slots), then per tile W as [24 column blocks][8 k-blocks][8][8].
// order 0: PyTorch r,z,n; 1: ONNX z,r,h (linear_before_reset).
// x: bf16 [W][64]; y: bf16 [W][64], written at the position's index (reverse = 1 walks W-1 .. 0).
#include "ops_common.h"
using namespace g14d;

struct Ctx {
  int32_t x, y, r, gx, bias, w, t, rev, order, row, tile, phase; // gx: T x 192 f32, then xa: T x 64 bf16
  uint32_t prof[4];
  float h[64];
  float gh[192];
};

extern "C" {

void g14d_gseq_begin(uint8_t *a, int32_t ctx, int32_t x, int32_t y, int32_t r, int32_t gx, int32_t bias, int32_t w,
                     int32_t t, int32_t rev, int32_t order) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  c->x = x, c->y = y, c->r = r, c->gx = gx, c->bias = bias, c->w = w, c->t = t, c->rev = rev, c->order = order;
  c->row = c->tile = c->phase = 0;
  c->prof[0] = c->prof[1] = c->prof[2] = c->prof[3] = 0;
  for (int j = 0; j < 64; j += 16) stv(c->h + j, vs(0.0f));
}

static inline int pos(Ctx *c, int s) { return c->rev ? c->w - 1 - s : s; }

static void steps(uint8_t *a, Ctx *c) {
  const bfloat16 *R = at<bfloat16>(a, c->r);
  const float *bh = at<float>(a, c->bias) + 192;
  float *gx = at<float>(a, c->gx);
  bfloat16 *Y = at<bfloat16>(a, c->y);
  const int R0 = c->order == 0 ? 0 : 64, Z0 = c->order == 0 ? 64 : 0;
  int s0 = c->tile * c->t, s1 = s0 + c->t;
  if (s1 > c->w) s1 = c->w;
  alignas(64) bfloat16 hb[64];
  for (int s = s0; s < s1; s++) {
#ifdef PROFILE
    uint64_t t0 = aie::tile::current().cycles();
#endif
    for (int j = 0; j < 64; j += 16) aie::store_v(hb + j, tobf(ld(c->h + j)));
    // gh = R h with R stored column-major ([64][192]): 64 broadcast MACs over the 192 gate rows, no reductions
    aie::accum<accfloat, 64> g0 = aie::zeros<accfloat, 64>(), g1 = g0, g2 = g0;
    for (int k = 0; k < 64; k++) {
      aie::vector<bfloat16, 64> hk = aie::broadcast<bfloat16, 64>(hb[k]);
      const bfloat16 *col = R + 192 * k;
      g0 = aie::mac(g0, hk, aie::load_v<64>(col));
      g1 = aie::mac(g1, hk, aie::load_v<64>(col + 64));
      g2 = aie::mac(g2, hk, aie::load_v<64>(col + 128));
    }
    aie::store_v(c->gh, g0.to_vector<float>());
    aie::store_v(c->gh + 64, g1.to_vector<float>());
    aie::store_v(c->gh + 128, g2.to_vector<float>());
#ifdef PROFILE
    uint64_t t1 = aie::tile::current().cycles();
    c->prof[1] += (uint32_t)(t1 - t0);
#endif
    const float *g = gx + (s - s0) * 192;
    for (int j = 0; j < 64; j += 16) {
      V r = sig16f(vadd(ld(g + R0 + j), vadd(ld(c->gh + R0 + j), ld(bh + R0 + j))));
      V z = sig16f(vadd(ld(g + Z0 + j), vadd(ld(c->gh + Z0 + j), ld(bh + Z0 + j))));
      V n = tanh16f(vadd(ld(g + 128 + j), vmulf(r, vadd(ld(c->gh + 128 + j), ld(bh + 128 + j)))));
      stv(c->h + j, vadd(vmulf(vsub(ld(c->h + j), n), z), n));
    }
#ifdef PROFILE
    c->prof[2] += (uint32_t)(aie::tile::current().cycles() - t1);
#endif
    bfloat16 *yp = Y + 64 * pos(c, s);
    for (int j = 0; j < 64; j += 16) aie::store_v(yp + j, tobf(ld(c->h + j)));
  }
}

void g14d_gseq_chunk(uint8_t *a, bfloat16 *w, int32_t ctx) {
  rnd();
  Ctx *c = at<Ctx>(a, ctx);
  const int ntiles = (c->w + c->t - 1) / c->t;
  for (int u = 0; u < G14D_CH / 64 && c->tile < ntiles; u++) {
    const bfloat16 *unit = w + 64 * u;
    if (c->phase == 0) { // R^T, 192 units of 64: stored as is (column-major R)
      aie::store_v(at<bfloat16>(a, c->r) + 64 * c->row, aie::load_v<64>(unit));
      if (++c->row == 192) c->row = 0, c->phase = 1;
    } else if (c->phase == 1) { // biases: 12 units of 64 slots = 384 f32
      float *b = at<float>(a, c->bias) + 32 * c->row;
      for (int i = 0; i < 32; i += 16) stv(b + i, ld((const float *)unit + i));
      if (++c->row == 12) {
        c->row = 0, c->phase = 2;
        return; // the rest of this chunk is padding: W starts on a chunk
      }
    } else { // W for this tile: one 8x8 tile per unit, 8 units (k-blocks) per column block nb = row
      float *gx = at<float>(a, c->gx);
      bfloat16 *xa = (bfloat16 *)(gx + 192 * c->t);
      const int s0 = c->tile * c->t, T = c->t;
      if (c->row == 0) // pack the tile's inputs: xa[pb][kb] = X[4 positions][8 inputs], row-major
        for (int pb = 0; pb < T / 4; pb++)
          for (int kb = 0; kb < 8; kb++)
            for (int i = 0; i < 4; i++) {
              int s = s0 + 4 * pb + i;
              aie::vector<bfloat16, 8> v = s < c->w ? aie::load_v<8>(at<bfloat16>(a, c->x) + 64 * pos(c, s) + 8 * kb)
                                                    : aie::zeros<bfloat16, 8>();
              aie::store_v(xa + 32 * (8 * pb + kb) + 8 * i, v);
            }
      const int nb = c->row;
      const float *bi = at<float>(a, c->bias) + 8 * nb;
      aie::vector<float, 8> b8 = aie::load_v<8>(bi);
      for (int pb = 0; pb < T / 4; pb++) {
        aie::accum<accfloat, 32> acc;
        acc.from_vector(aie::concat(b8, b8, b8, b8));
        aie::mmul<4, 8, 8, bfloat16, bfloat16> m(acc);
        for (int kb = 0; kb < 8; kb++) m.mac(aie::load_v<32>(xa + 32 * (8 * pb + kb)), aie::load_v<64>(unit + 64 * kb));
        aie::vector<float, 32> v = m.to_accum().to_vector<float>();
        float *g = gx + 4 * pb * 192 + 8 * nb;
        for (int i = 0; i < 4; i++) aie::store_v(g + 192 * i, v.extract<8>(i));
      }
      u += 7; // this column block took 8 units
      if (++c->row == 24) {
        c->row = 0;
        steps(a, c);
        c->tile++;
      }
    }
  }
}
}
