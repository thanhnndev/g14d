// Minimal host for mlir-aie designs (xclbin + instruction stream), callable from Rust via extern "C".
// Follows mlir-aie programming_examples/basic/matrix_multiplication/test.cpp: run args are
// (opcode=3, instr bo, instr size, data bo 0, data bo 1, ...). mlir-aie 1.5.0's own runtime passes the instruction
// size in BYTES (aie/utils/hostruntime/xrtruntime/hostruntime.py); the older test.cpp passed the word count, which
// with this version runs only a quarter of the stream (output mostly zeros)., data bos at kernel.group_id(3 + i).
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

struct Aie {
  xrt::device dev;
  xrt::hw_context ctx;
  xrt::kernel k;
  xrt::bo instr;
  size_t instr_bytes = 0;
  std::vector<xrt::bo> bos;
  bool full_elf = false;
};

extern "C" Aie* aie_open(const char* xclbin, const char* insts, const char* kname) {
  try {
    std::ifstream f(insts, std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (raw.empty() || raw.size() % 4) { fprintf(stderr, "aie_open: bad insts file\n"); return nullptr; }
    auto a = new Aie();
    a->dev = xrt::device(0);
    auto xb = xrt::xclbin(std::string(xclbin));
    a->dev.register_xclbin(xb);
    a->ctx = xrt::hw_context(a->dev, xb.get_uuid());
    a->k = xrt::kernel(a->ctx, kname);
    a->instr_bytes = raw.size();
    a->instr = xrt::bo(a->dev, raw.size(), XCL_BO_FLAGS_CACHEABLE, a->k.group_id(1));
    std::memcpy(a->instr.map<void*>(), raw.data(), raw.size());
    a->instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    return a;
  } catch (const std::exception& e) { fprintf(stderr, "aie_open: %s\n", e.what()); return nullptr; }
}

// Allocate data buffer i (in argument order) and return its host mapping.
extern "C" void* aie_buffer(Aie* a, int i, size_t size) {
  try {
    if ((int)a->bos.size() != i) { fprintf(stderr, "aie_buffer: allocate in order\n"); return nullptr; }
    a->bos.emplace_back(a->dev, size, XRT_BO_FLAGS_HOST_ONLY, 0);  // mlir-aie 1.5.0 host uses group 0
    void* p = a->bos.back().map<void*>();
    std::memset(p, 0, size);
    // Flush the zeroed host copy now: otherwise dirty cache lines of an output buffer that is never synced to the
    // device can be written back over what the NPU wrote, and the first run reads garbage (seen with conv2d).
    a->bos.back().sync(XCL_BO_SYNC_BO_TO_DEVICE);
    return p;
  } catch (const std::exception& e) { fprintf(stderr, "aie_buffer: %s\n", e.what()); return nullptr; }
}

// Sync buffers whose bit is set in `to_dev`, run, wait, sync buffers in `from_dev` back.
extern "C" int aie_run(Aie* a, unsigned to_dev, unsigned from_dev) {
  try {
    for (size_t i = 0; i < a->bos.size(); i++)
      if (to_dev & (1u << i)) a->bos[i].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    xrt::run r(a->k);
    if (a->full_elf) {
      for (size_t i = 0; i < a->bos.size(); i++) r.set_arg(i, a->bos[i]);
    } else {
      r.set_arg(0, 3u);
      r.set_arg(1, a->instr);
      r.set_arg(2, (unsigned)a->instr_bytes);
      for (size_t i = 0; i < a->bos.size(); i++) r.set_arg(3 + i, a->bos[i]);
    }
    r.start();
    r.wait2();  // throws on timeout / error
    if (r.state() != ERT_CMD_STATE_COMPLETED) { fprintf(stderr, "aie_run: state %d\n", (int)r.state()); return -2; }
    for (size_t i = 0; i < a->bos.size(); i++)
      if (from_dev & (1u << i)) a->bos[i].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    return 0;
  } catch (const std::exception& e) { fprintf(stderr, "aie_run: %s\n", e.what()); return -1; }
}

// Full ELF (aiecc --get-full-elf): configuration + control code in one file, context made from the ELF itself, data
// buffers bound positionally from argument 0, no instruction buffer. kname is "<device>:<sequence>".
extern "C" Aie* aie_open_elf(const char* elf, const char* kname) {
  try {
    auto a = new Aie();
    a->dev = xrt::device(0);
    a->ctx = xrt::hw_context(a->dev, xrt::elf(std::string(elf)));
    a->k = xrt::ext::kernel(a->ctx, kname);
    a->full_elf = true;
    return a;
  } catch (const std::exception& e) { fprintf(stderr, "aie_open_elf: %s\n", e.what()); return nullptr; }
}

extern "C" void aie_close(Aie* a) { delete a; }
