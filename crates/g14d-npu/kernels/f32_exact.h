// f32-accurate vector helpers for AIE2P (Strix NPU), shared by the g14d_npu::ops kernels. Moved from the DTLN design.
//
// AIE2P has no f32 vector multiplier: aie::mul on float vectors rounds its operands to bf16. Where f32 matters (GRU /
// LSTM state, gate math, norms) multiply through an exact three-way bf16 split; adds go through the f32 accumulator.
// The bf16-output vtanh is not accurate enough for gates, so tanh is Eigen's rational approximation.
#pragma once
#include <aie_api/aie.hpp>
#include <stdint.h>

namespace g14d {
using V = aie::vector<float, 16>;
using BV = aie::vector<bfloat16, 16>;

static inline V ld(const float *p) { return aie::load_v<16>(p); }
static inline void stv(float *p, V v) { aie::store_v(p, v); }
static inline V vs(float s) { return aie::broadcast<float, 16>(s); }

static inline void split3(V x, BV &x0, BV &x1, BV &x2) {
  const BV one = aie::broadcast<bfloat16, 16>((bfloat16)1.0f);
  aie::accum<accfloat, 16> r(x);
  x0 = r.to_vector<bfloat16>();
  r = aie::msc(r, x0, one);
  x1 = r.to_vector<bfloat16>();
  r = aie::msc(r, x1, one);
  x2 = r.to_vector<bfloat16>();
}
// f32 x f32 -> f32 (the six significant cross products of the splits).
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
// f32 x f32 with operands split in two bf16 terms (16 significant bits each, relative error ~1e-5): half the work
// of vmul; enough for gate activations, not for long accumulations.
static inline void split2(V x, BV &x0, BV &x1) {
  const BV one = aie::broadcast<bfloat16, 16>((bfloat16)1.0f);
  aie::accum<accfloat, 16> r(x);
  x0 = r.to_vector<bfloat16>();
  r = aie::msc(r, x0, one);
  x1 = r.to_vector<bfloat16>();
}
static inline V vmulf(V a, V b) {
  BV a0, a1, b0, b1;
  split2(a, a0, a1);
  split2(b, b0, b1);
  aie::accum<accfloat, 16> r = aie::mul(a1, b0);
  r = aie::mac(r, a0, b1);
  r = aie::mac(r, a0, b0);
  return r.to_vector<float>();
}
static inline V vadd(V a, V b) {
  aie::accum<accfloat, 16> r(a);
  return aie::add(r, b).to_vector<float>();
}
static inline V vsub(V a, V b) {
  aie::accum<accfloat, 16> r(a);
  return aie::sub(r, b).to_vector<float>();
}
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
// tanh, f32-accurate: Eigen's rational approximation clamped to +-7.9053; 1/q from the core's bf16 inverse and two
// Newton steps.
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
// tanh / sigmoid to ~1e-5 relative: same approximation with the two-term multiply. Multiplying by 0.5 is exact.
#ifdef G14D_NATIVE_TANH
// The core's tanh unit (f32 in, bf16 out: ~3 significant digits)
static inline V tanh16f(V x) { return tof(aie::tanh<bfloat16>(x)); }
#else
__attribute__((noinline)) static V tanh16f(V x) {
  x = aie::max(aie::min(x, vs(7.90531110763549805f)), vs(-7.90531110763549805f));
  V x2 = vmulf(x, x);
  V p = vs(-2.76076847742355e-16f);
  p = vadd(vmulf(p, x2), vs(2.00018790482477e-13f));
  p = vadd(vmulf(p, x2), vs(-8.60467152213735e-11f));
  p = vadd(vmulf(p, x2), vs(5.12229709037114e-08f));
  p = vadd(vmulf(p, x2), vs(1.48572235717979e-05f));
  p = vadd(vmulf(p, x2), vs(6.37261928875436e-04f));
  p = vadd(vmulf(p, x2), vs(4.89352455891786e-03f));
  p = vmulf(p, x);
  V q = vs(1.19825839466702e-06f);
  q = vadd(vmulf(q, x2), vs(1.18534705686654e-04f));
  q = vadd(vmulf(q, x2), vs(2.26843463243900e-03f));
  q = vadd(vmulf(q, x2), vs(4.89352518554385e-03f));
  V r = tof(aie::inv(tobf(q)));
  r = vmulf(r, vsub(vs(2.0f), vmulf(q, r)));
  r = vmulf(r, vsub(vs(2.0f), vmulf(q, r)));
  return vmulf(p, r);
}
#endif
__attribute__((noinline)) static V sig16f(V x) { return vadd(vs(0.5f), vmulf(vs(0.5f), tanh16f(vmulf(vs(0.5f), x)))); }
} // namespace g14d
