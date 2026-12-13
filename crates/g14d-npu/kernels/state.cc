// Per-dispatch state of a worker (g14d_npu::ops::worker): a FIFO element bound to arena slot 15, filled at the start
// of a dispatch from the head of the worker's weight stream and released to host memory at the end. Core memory does
// not survive another hardware context's dispatch (the driver time-shares all columns), so nothing may persist there.
#include "ops_common.h"

extern "C" {
// Copy one weight chunk (4096 bytes) to byte `off` of the state payload.
void g14d_state_in(uint8_t *a, uint8_t *w, int32_t off) {
  uint8_t *s = (uint8_t *)(uintptr_t)((uint32_t *)(a + 64))[15] + 64 + off;
  for (int j = 0; j < 2 * G14D_CH; j += 64) aie::store_v(s + j, aie::load_v<64>(w + j));
}
}
