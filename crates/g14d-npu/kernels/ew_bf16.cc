// Element-wise ops in the arena (g14d_npu::ops::worker): op 0: x0 + x1; 1: tanh(x0); 2: relu(x0). Inputs f32;
// output f32 at y and/or bf16 at yb (-1 = none). n multiple of 16.
#include "ops_common.h"
using namespace g14d;

extern "C" {
void g14d_ew_begin(uint8_t *a, int32_t op, int32_t x0, int32_t x1, int32_t y, int32_t yb, int32_t n) {
  rnd();
  const float *A = at<float>(a, x0), *B = at<float>(a, x1 < 0 ? x0 : x1);
  for (int j = 0; j < n; j += 16) {
    V v = ld(A + j);
    if (op == 0) v = vadd(v, ld(B + j));
    else if (op == 1) v = tanh16(v);
    else v = aie::max(v, vs(0.0f));
    if (y >= 0) stv(at<float>(a, y) + j, v);
    if (yb >= 0) aie::store_v(at<bfloat16>(a, yb) + j, tobf(v));
  }
}
void g14d_ew_chunk(uint8_t *, bfloat16 *, int32_t) {}
}
