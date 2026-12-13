// GRU cell on one AIE2P core with its weights streamed from DDR every step (g14d_npu::ops::GruStream).
// For cells too big for core memory (DPDFNet2's 256-wide embedding / decoder GRUs: 786 KB of bf16 per cell).
//
// Per dispatch: SYM_begin(in) takes [flags, 15 x pad, x (IN f32)]; flags bit 0 resets h to 0. Then the weight stream,
// CH bf16 per chunk, SYM_chunk each: Wi rows (3H x IN, gate-row order of the source framework), Wh rows (3H x H),
// then the biases bi, bh as 6H f32 (12H bf16 slots), zero-padded to whole chunks. SYM_end(out) writes h (H f32).
// h stays in core memory between dispatches.
//
// MACs are bf16 x bf16 -> f32 (x and h rounded to bf16 for the products); the gate math and h are f32.
// Defines: GRU_SYM, GRU_IN, GRU_H (multiples of 64), GRU_ORDER (0: PyTorch r,z,n; 1: ONNX z,r,h with
// linear_before_reset), GRU_CH (chunk, multiple of 64).
#include "f32_exact.h"

using namespace g14d;

#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define FN(n) CAT(GRU_SYM, n)

constexpr int IN = GRU_IN, H = GRU_H, CH = GRU_CH;
static_assert(IN % 64 == 0 && H % 64 == 0 && CH % 64 == 0, "sizes");

alignas(64) static float h[H];
alignas(64) static float gi[3 * H];
alignas(64) static float gh[3 * H];
alignas(64) static float bias[6 * H];
alignas(64) static bfloat16 zx[IN];
alignas(64) static bfloat16 zh[H];
static int phase, row, col, nb;
static aie::accum<accfloat, 64> acc;

static void finish() {
  for (int j = 0; j < 3 * H; j += 16) {
    stv(gi + j, vadd(ld(gi + j), ld(bias + j)));
    stv(gh + j, vadd(ld(gh + j), ld(bias + 3 * H + j)));
  }
  const int R = GRU_ORDER == 0 ? 0 : H, Z = GRU_ORDER == 0 ? H : 0;
  for (int j = 0; j < H; j += 16) {
    V r = sig16(vadd(ld(gi + R + j), ld(gh + R + j)));
    V z = sig16(vadd(ld(gi + Z + j), ld(gh + Z + j)));
    V n = tanh16(vadd(ld(gi + 2 * H + j), vmul(r, ld(gh + 2 * H + j))));
    stv(h + j, vadd(vmul(vsub(ld(h + j), n), z), n));
  }
}

extern "C" {

void FN(_begin)(float *in) {
  ::aie::set_rounding(aie::rounding_mode::conv_even); // f32 -> bf16 to nearest even, as the reference models
  union { float f; uint32_t u; } fl = {in[0]};
  if (fl.u & 1)
    for (int j = 0; j < H; j += 16) stv(h + j, vs(0.0f));
  for (int j = 0; j < IN; j += 16) aie::store_v(zx + j, tobf(ld(in + 16 + j)));
  for (int j = 0; j < H; j += 16) aie::store_v(zh + j, tobf(ld(h + j)));
  phase = row = col = nb = 0;
  acc = aie::zeros<accfloat, 64>();
}

void FN(_chunk)(bfloat16 *w) {
  int seg = 0;
  while (seg < CH / 64) {
    if (phase == 2) { // biases, raw f32 bits
      const float *src = (const float *)(w + 64 * seg);
      int n = (6 * H - nb) < 32 * (CH / 64 - seg) ? (6 * H - nb) : 32 * (CH / 64 - seg);
      for (int i = 0; i < n; i += 16) stv(bias + nb + i, ld(src + i));
      nb += n;
      seg += n / 32;
      if (nb == 6 * H) {
        finish();
        phase = 3;
      }
      continue;
    }
    if (phase == 3) return; // padding
    const int k = phase == 0 ? IN : H;
    const bfloat16 *z = phase == 0 ? zx : zh;
    float *g = phase == 0 ? gi : gh;
    int n = (k - col) / 64;
    if (n > CH / 64 - seg) n = CH / 64 - seg;
    const bfloat16 *wp = w + 64 * seg;
    for (int i = 0; i < n; i++) acc = aie::mac(acc, aie::load_v<64>(wp + 64 * i), aie::load_v<64>(z + col + 64 * i));
    seg += n;
    col += 64 * n;
    if (col == k) {
      g[row] = aie::reduce_add(acc.to_vector<float>());
      acc = aie::zeros<accfloat, 64>();
      col = 0;
      if (++row == 3 * H) {
        row = 0;
        phase++;
      }
    }
  }
}

void FN(_end)(float *out) {
  for (int j = 0; j < H; j += 16) stv(out + j, ld(h + j));
}
}
