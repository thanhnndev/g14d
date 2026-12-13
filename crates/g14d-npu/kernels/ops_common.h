// Common ABI of the g14d_npu::ops kernels. Every op works in its core's arena (one `aie.buffer` of bytes, the same
// type on every core of a design) at byte offsets passed as i32 call arguments, so one compiled kernel serves every
// size and instance (program memory is 16 KB per core). Streamed weights arrive in canonical chunks of CH bf16.
// Arena bytes 0..63 hold the control header copied from the worker's input: word 0 bit 0 = reset state.
#pragma once
#include "f32_exact.h"

#define G14D_CH 2048

namespace g14d {
template <class T> static inline T *at(uint8_t *a, int32_t off) { return (T *)(a + off); }
static inline bool reset(uint8_t *a) { return *(uint32_t *)a & 1; }
static inline void rnd() { ::aie::set_rounding(aie::rounding_mode::conv_even); }
} // namespace g14d
