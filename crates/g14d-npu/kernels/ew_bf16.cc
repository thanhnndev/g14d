// Element-wise ops in the arena (g14d_npu::ops::worker): op 0: x0 + x1; 1: tanh(x0); 2: relu(x0). Inputs f32;
// output f32 at y and/or bf16 at yb (-1 = none). n multiple of 16.
// op 5: x0 unchanged (f32 -> bf16 conversion through yb).
// op 3: copy n bytes x0 -> y; op 4: zero n bytes at y if the control header's reset bit is set (n multiple of 64).
#include "ops_common.h"
using namespace g14d;

extern "C" {
void g14d_ew_begin(uint8_t *a, int32_t op, int32_t x0, int32_t x1, int32_t y, int32_t yb, int32_t n) {
  rnd();
  if (op == 3 || op == 4) {
    uint8_t *D = at<uint8_t>(a, y);
    if (op == 4 && !reset(a)) return;
    for (int j = 0; j < n; j += 64)
      aie::store_v(D + j, op == 3 ? aie::load_v<64>(at<uint8_t>(a, x0) + j) : aie::zeros<uint8_t, 64>());
    return;
  }
  const float *A = at<float>(a, x0), *B = at<float>(a, x1 < 0 ? x0 : x1);
  for (int j = 0; j < n; j += 16) {
    V v = ld(A + j);
    if (op == 0) v = vadd(v, ld(B + j));
    else if (op == 1) v = tanh16(v);
    else if (op == 2) v = aie::max(v, vs(0.0f));
    if (y >= 0) stv(at<float>(a, y) + j, v);
    if (yb >= 0) aie::store_v(at<bfloat16>(a, yb) + j, tobf(v));
  }
}
void g14d_ew_chunk(uint8_t *, bfloat16 *, int32_t) {}
}
