// Copy between a FIFO element and the arena (g14d_npu::ops::worker). A FIFO element is a 64-byte control header
// followed by the payload; `in` copies the header to arena[0..64) and the payload to arena[off..off+n); `out` writes
// the header and arena[off..off+n) back into an element. n is a multiple of 64. Compiled once per FIFO type with
// IO_SYM (the MLIR declarations carry the element size) and IO_N (element bytes).
#include "ops_common.h"
using namespace g14d;
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)

extern "C" {
void CAT(IO_SYM, _in)(uint8_t *a, uint8_t *buf, int32_t off, int32_t n) {
  aie::store_v(a, aie::load_v<64>(buf));
  for (int j = 0; j < n; j += 64) aie::store_v(a + off + j, aie::load_v<64>(buf + 64 + j));
}
// Bind an acquired element to arena slot `slot`; mode 1: consumer (copy its header to the arena), 2: producer
// (write the arena's header into it now; ops then write the payload in place).
void CAT(IO_SYM, _bind)(uint8_t *a, uint8_t *buf, int32_t slot, int32_t mode) {
  ((uint32_t *)(a + 64))[slot] = (uint32_t)(uintptr_t)buf;
  if (mode == 1) aie::store_v(a, aie::load_v<64>(buf));
  else aie::store_v(buf, aie::load_v<64>(a));
}
void CAT(IO_SYM, _out)(uint8_t *a, uint8_t *buf, int32_t off, int32_t n) {
  aie::store_v(buf, aie::load_v<64>(a));
  for (int j = 0; j < n; j += 64) aie::store_v(buf + 64 + j, aie::load_v<64>(a + off + j));
}
}
