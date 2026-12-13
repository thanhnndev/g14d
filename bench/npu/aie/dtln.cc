// Whole DTLN hop on one AIE2P core (Strix NPU). Built by `g14d-bench-npu build-dtln` with Peano clang;
// no Python in the build or at run time.
//
// Per dispatch the core gets: io_in (f32: |X| 257, Re X 257, Im X 257 at 0/272/544, then the 8 LSTM state
// vectors h1 c1 h2 c2 h3 c3 h4 c4 at 816 + 128*i), then the weight stream (bf16, CH-element chunks, layer
// after layer, row major, each layer padded to whole chunks), and returns io_out (f32: output frame 512,
// then the 8 state vectors). Layout of each layer's input vector z is fixed by the builder (see dtln.rs).
#include <aie_api/aie.hpp>
#include <stdint.h>

#define CH 2048
#define NIN (816 + 1024)
#define NOUT (512 + 1024)

using V = aie::vector<float, 16>;
using BV = aie::vector<bfloat16, 16>;

struct Layer {
  int k, m;
};
// K (multiple of 64) and padded row count; M*K is a multiple of CH.
static const Layer L[8] = {{448, 512}, {320, 512}, {192, 288}, {576, 256},
                           {448, 512}, {320, 512}, {192, 256}, {256, 512}};

alignas(64) static bfloat16 z[576];
alignas(64) static float g[512];
alignas(64) static float xin[816];  // |X|, Re, Im, each padded to 272 with zeros
alignas(64) static float st[1024];  // h1 c1 h2 c2 h3 c3 h4 c4
alignas(64) static float enc[256];
alignas(64) static float tmp[288];
static int layer, row, col;
static aie::accum<accfloat, 64> acc;

static inline V ld(const float *p) { return aie::load_v<16>(p); }
static inline void stv(float *p, V v) { aie::store_v(p, v); }
// f32 x f32 -> f32. AIE2P has no f32 vector multiplier (aie::mul on float vectors rounds through bf16, and the
// LSTM cell state drifts with it), so split each operand exactly into three bf16 terms and sum the six products
// that reach f32 precision.
static inline void split3(V x, BV &x0, BV &x1, BV &x2) {
  const BV one = aie::broadcast<bfloat16, 16>((bfloat16)1.0f);
  aie::accum<accfloat, 16> r(x);
  x0 = r.to_vector<bfloat16>();
  r = aie::msc(r, x0, one);
  x1 = r.to_vector<bfloat16>();
  r = aie::msc(r, x1, one);
  x2 = r.to_vector<bfloat16>();
}
__attribute__((noinline)) static V vmul(V a, V b) {
  BV a0, a1, a2, b0, b1, b2;
  split3(a, a0, a1, a2);
  split3(b, b0, b1, b2);
  aie::accum<accfloat, 16> r = aie::mul(a2, b0);
  r = aie::mac(r, a1, b1);
  r = aie::mac(r, a0, b2);
  r = aie::mac(r, a1, b0);
  r = aie::mac(r, a0, b1);
  r = aie::mac(r, a0, b0);
  return r.to_vector<float>();
}
// Adds go through the fp32 accumulator.
static inline V vadd(V a, V b) {
  aie::accum<accfloat, 16> r(a);
  return aie::add(r, b).to_vector<float>();
}
static inline V vsub(V a, V b) {
  aie::accum<accfloat, 16> r(a);
  return aie::sub(r, b).to_vector<float>();
}
static inline V vs(float s) { return aie::broadcast<float, 16>(s); }
static inline BV tobf(V v) {
  aie::accum<accfloat, 16> a;
  a.from_vector(v);
  return a.to_vector<bfloat16>();
}
static inline V tof(BV v) {
  aie::accum<accfloat, 16> a;
  a.from_vector(v, 0);
  return a.to_vector<float>();
}
// tanh to f32 accuracy: Eigen's rational approximation (the one TensorFlow itself uses), clamped to
// +-7.9053; the 1/q comes from the core's inverse (bf16 seed) and two Newton steps. The bf16-output vtanh
// is not enough: a forget gate off by ~1e-3 near 1 changes the LSTM's memory and the output drifts.
__attribute__((noinline)) static V tanh16(V x) {
  x = aie::max(aie::min(x, vs(7.90531110763549805f)), vs(-7.90531110763549805f));
  V x2 = vmul(x, x);
  V p = vs(-2.76076847742355e-16f);
  p = vadd(vmul(p, x2), vs(2.00018790482477e-13f));
  p = vadd(vmul(p, x2), vs(-8.60467152213735e-11f));
  p = vadd(vmul(p, x2), vs(5.12229709037114e-08f));
  p = vadd(vmul(p, x2), vs(1.48572235717979e-05f));
  p = vadd(vmul(p, x2), vs(6.37261928875436e-04f));
  p = vadd(vmul(p, x2), vs(4.89352455891786e-03f));
  p = vmul(p, x);
  V q = vs(1.19825839466702e-06f);
  q = vadd(vmul(q, x2), vs(1.18534705686654e-04f));
  q = vadd(vmul(q, x2), vs(2.26843463243900e-03f));
  q = vadd(vmul(q, x2), vs(4.89352518554385e-03f));
  V r = tof(aie::inv(tobf(q)));
  r = vmul(r, vsub(vs(2.0f), vmul(q, r)));
  r = vmul(r, vsub(vs(2.0f), vmul(q, r)));
  return vmul(p, r);
}
__attribute__((noinline)) static V sig16(V x) { return vadd(vs(0.5f), vmul(vs(0.5f), tanh16(vmul(vs(0.5f), x)))); }

static inline void put(int off, const float *src, int n16) {
  for (int i = 0; i < n16; i++)
    aie::store_v(z + off + 16 * i, tobf(ld(src + 16 * i)));
}
static inline void one(int at) { z[at] = (bfloat16)1.0f; }

// Gate rows in order i, f, g, o (128 each).
__attribute__((noinline)) static void lstm(float *h, float *c) {
  for (int j = 0; j < 128; j += 16) {
    V i = sig16(ld(g + j)), f = sig16(ld(g + 128 + j)), gg = tanh16(ld(g + 256 + j)),
      o = sig16(ld(g + 384 + j));
    V cn = vadd(vmul(f, ld(c + j)), vmul(i, gg));
    stv(c + j, cn);
    stv(h + j, vmul(o, tanh16(cn)));
  }
}

__attribute__((noinline)) static void setup(int l) {
  switch (l) {
  case 0: put(0, xin, 17); put(272, st + 0, 8); one(400); break;          // |X| | h1 | 1
  case 1: put(0, st + 0, 8); put(128, st + 256, 8); one(256); break;      // h1 | h2 | 1
  case 2: put(0, st + 256, 8); one(128); break;                           // h2 | 1
  case 4: put(0, tmp, 16); put(256, st + 512, 8); one(384); break;        // ln | h3 | 1
  case 5: put(0, st + 512, 8); put(128, st + 768, 8); one(256); break;    // h3 | h4 | 1
  case 6: put(0, st + 768, 8); one(128); break;                           // h4 | 1
  default: break; // 3 and 7 are written by the previous layer's post step
  }
}

__attribute__((noinline)) static void post(int l) {
  switch (l) {
  case 0: lstm(st + 0, st + 128); break;
  case 1: lstm(st + 256, st + 384); break;
  case 2: // mask; z for conv1 (folded with the inverse DFT) = [mask*Re | mask*Im]
    for (int j = 0; j < 272; j += 16) {
      V m = sig16(ld(g + j));
      aie::store_v(z + j, tobf(vmul(m, ld(xin + 272 + j))));
      aie::store_v(z + 272 + j, tobf(vmul(m, ld(xin + 544 + j))));
    }
    break;
  case 3: { // encoder output and its layer norm (gamma, beta folded into layer 4)
    V s = vs(0);
    for (int j = 0; j < 256; j += 16) {
      stv(enc + j, ld(g + j));
      s = vadd(s, ld(g + j));
    }
    // Scalar float has no hardware on the core (it would call soft-float); stay in vectors.
    V mean = vmul(vs(aie::reduce_add(s)), vs(1.0f / 256));
    V q = vs(0);
    for (int j = 0; j < 256; j += 16) {
      V d = vsub(ld(g + j), mean);
      q = vadd(q, vmul(d, d));
    }
    V var = vadd(vmul(vs(aie::reduce_add(q)), vs(1.0f / 256)), vs(1e-7f));
    // 1/sqrt(var): bit-trick seed + Newton steps, all lanes equal
    union { float f; uint32_t u; } y = {var[0]};
    y.u = 0x5f3759df - (y.u >> 1);
    V r = vs(y.f);
    for (int it = 0; it < 4; it++)
      r = vmul(r, vsub(vs(1.5f), vmul(vmul(vs(0.5f), var), vmul(r, r))));
    for (int j = 0; j < 256; j += 16)
      stv(tmp + j, vmul(vsub(ld(g + j), mean), r));
    break;
  }
  case 4: lstm(st + 512, st + 640); break;
  case 5: lstm(st + 768, st + 896); break;
  case 6:
    for (int j = 0; j < 256; j += 16)
      aie::store_v(z + j, tobf(vmul(sig16(ld(g + j)), ld(enc + j))));
    break;
  default: break;
  }
}

extern "C" {

void dtln_begin(float *in) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  for (int i = 0; i < 816; i++) xin[i] = in[i];
  for (int i = 0; i < 1024; i++) st[i] = in[816 + i];
  for (int i = 0; i < 576; i++) z[i] = (bfloat16)0.0f;
  layer = row = col = 0;
  acc = aie::zeros<accfloat, 64>();
  setup(0);
}

void dtln_chunk(bfloat16 *w) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  int seg = 0;
  while (seg < CH / 64) {
    const int k = L[layer].k;
    int n = (k - col) / 64;
    if (n > CH / 64 - seg) n = CH / 64 - seg;
    const bfloat16 *wp = w + 64 * seg;
    const bfloat16 *zp = z + col;
    for (int i = 0; i < n; i++)
      acc = aie::mac(acc, aie::load_v<64>(wp + 64 * i), aie::load_v<64>(zp + 64 * i));
    seg += n;
    col += 64 * n;
    if (col == k) {
      g[row] = aie::reduce_add(acc.to_vector<float>());
      acc = aie::zeros<accfloat, 64>();
      col = 0;
      if (++row == L[layer].m) {
        post(layer);
        row = 0;
        if (++layer < 8) setup(layer);
      }
    }
  }
}

void dtln_end(float *out) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  for (int i = 0; i < 512; i++) out[i] = g[i];
  for (int i = 0; i < 1024; i++) out[512 + i] = st[i];
}
}
