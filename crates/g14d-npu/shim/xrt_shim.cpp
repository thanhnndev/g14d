// The one C ABI over the XRT C++ API for g14d (XRT has no C API for hw_context / elf / ext::kernel).
// Merges the two research hosts (bench/npu/shim/xrt_shim.cpp from mic, bench/npu-xrt/aiert.cpp from face).
//
// Three ways to open a design:
//   - xclbin + control ELF (XRT recipe flow, e.g. AMD's validate.xclbin + nop.elf): g14_npu_open_xclbin_elf
//   - xclbin + instruction stream (mlir-aie --get-xclbin --get-npu-insts): g14_npu_open_xclbin, the instruction
//     stream is a buffer argument at run time
//   - full ELF (aiecc --get-full-elf: configuration + control code in one file): g14_npu_open_full_elf
//
// Two lessons from the research hosts are built in here, so no caller can forget them:
//   - every buffer is zeroed and synced to the device right after allocation; otherwise dirty host cache lines of an
//     output buffer can be written back over what the NPU wrote (first run reads garbage);
//   - the instruction-stream size argument is in BYTES for mlir-aie 1.5.0 (words runs a quarter of the stream); the
//     Rust side passes bytes.
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/experimental/xrt_xclbin.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>

namespace {
thread_local std::string g_err;
template <class F> auto guard(F f, decltype(f()) fail) -> decltype(f()) {
    try { return f(); } catch (const std::exception& e) { g_err = e.what(); } catch (...) { g_err = "unknown C++ exception"; }
    return fail;
}
}  // namespace

extern "C" {

struct g14_npu {
    xrt::device dev;
    xrt::hw_context ctx;
    xrt::kernel kernel;
};
struct g14_bo { xrt::bo bo; };
struct g14_run { xrt::run run; };

const char* g14_npu_last_error() { return g_err.c_str(); }

g14_npu* g14_npu_open_xclbin_elf(const char* xclbin, const char* elf, const char* kernel) {
    return guard([&]() -> g14_npu* {
        xrt::device dev{0};
        xrt::xclbin xb{std::string{xclbin}};
        auto uuid = dev.register_xclbin(xb);
        xrt::hw_context ctx{dev, uuid};
        xrt::elf e{std::string{elf}};
        xrt::module mod{e};
        xrt::ext::kernel k{ctx, mod, std::string{kernel}};
        return new g14_npu{dev, ctx, k};
    }, nullptr);
}

g14_npu* g14_npu_open_xclbin(const char* xclbin, const char* kernel) {
    return guard([&]() -> g14_npu* {
        xrt::device dev{0};
        xrt::xclbin xb{std::string{xclbin}};
        dev.register_xclbin(xb);
        xrt::hw_context ctx{dev, xb.get_uuid()};
        xrt::kernel k{ctx, std::string{kernel}};
        return new g14_npu{dev, ctx, k};
    }, nullptr);
}

// kernel is "<device>:<runtime_sequence>", e.g. "main:run".
g14_npu* g14_npu_open_full_elf(const char* elf, const char* kernel) {
    return guard([&]() -> g14_npu* {
        xrt::device dev{0};
        xrt::hw_context ctx{dev, xrt::elf{std::string{elf}}};
        xrt::ext::kernel k{ctx, std::string{kernel}};
        return new g14_npu{dev, ctx, k};
    }, nullptr);
}

void g14_npu_close(g14_npu* h) { delete h; }

// kind: 0 = data buffer (host-only, memory group 0: mlir-aie xclbin and full-ELF flows)
//       1 = instruction stream (cacheable, group of kernel argument 1: mlir-aie xclbin flow)
//       2 = xrt::ext::bo (XRT recipe flow)
g14_bo* g14_bo_new(g14_npu* h, size_t size, int kind) {
    return guard([&]() -> g14_bo* {
        g14_bo* b = nullptr;
        switch (kind) {
            case 0: b = new g14_bo{xrt::bo{h->dev, size, XRT_BO_FLAGS_HOST_ONLY, 0}}; break;
            case 1: b = new g14_bo{xrt::bo{h->dev, size, XCL_BO_FLAGS_CACHEABLE, h->kernel.group_id(1)}}; break;
            case 2: b = new g14_bo{xrt::ext::bo{h->dev, size}}; break;
            default: throw std::runtime_error("g14_bo_new: bad kind");
        }
        std::memset(b->bo.map(), 0, size);
        b->bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return b;
    }, nullptr);
}
void* g14_bo_map(g14_bo* b) { return guard([&]() -> void* { return b->bo.map(); }, nullptr); }
int g14_bo_sync(g14_bo* b, int to_device) {
    return guard([&]() -> int {
        b->bo.sync(to_device ? XCL_BO_SYNC_BO_TO_DEVICE : XCL_BO_SYNC_BO_FROM_DEVICE);
        return 0;
    }, -1);
}
void g14_bo_free(g14_bo* b) { delete b; }

g14_run* g14_run_new(g14_npu* h) {
    return guard([&]() -> g14_run* { return new g14_run{xrt::run{h->kernel}}; }, nullptr);
}
int g14_run_set_u32(g14_run* r, int idx, uint32_t v) {
    return guard([&]() -> int { r->run.set_arg(idx, v); return 0; }, -1);
}
int g14_run_set_u64(g14_run* r, int idx, uint64_t v) {
    return guard([&]() -> int { r->run.set_arg(idx, v); return 0; }, -1);
}
int g14_run_set_bo(g14_run* r, int idx, g14_bo* b) {
    return guard([&]() -> int { r->run.set_arg(idx, b->bo); return 0; }, -1);
}
// start + wait; returns the ert_cmd_state (4 = completed, 0 = timed out) or -1 on exception.
int g14_run_exec(g14_run* r, unsigned timeout_ms) {
    return guard([&]() -> int {
        r->run.start();
        return static_cast<int>(r->run.wait(std::chrono::milliseconds{timeout_ms}));
    }, -1);
}
void g14_run_free(g14_run* r) { delete r; }

}
