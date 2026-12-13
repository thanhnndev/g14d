// Minimal C ABI over the public XRT C++ API, for driving the XDNA2 NPU from Rust.
// Flow (same as XRT's own recipe runner): device -> register xclbin -> hw_context ->
// xrt::elf (control code) -> xrt::module -> xrt::ext::kernel -> xrt::run with xrt::ext::bo args.
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/experimental/xrt_xclbin.h>

#include <cstdint>
#include <cstring>
#include <exception>
#include <string>

namespace {
thread_local std::string g_err;
template <class F> auto guard(F f, decltype(f()) fail) -> decltype(f()) {
    try { return f(); } catch (const std::exception& e) { g_err = e.what(); } catch (...) { g_err = "unknown"; }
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

g14_npu* g14_npu_open(const char* xclbin, const char* elf, const char* kernel) {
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
// IRON / mlir-aie flow: xclbin with a kernel such as "MLIR_AIE"; the instruction sequence is
// passed at run time as a buffer (arg 1) with its length in words (arg 2). Untested here until an
// IRON-built xclbin exists on this machine.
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
void g14_npu_close(g14_npu* h) { delete h; }

// Buffer bound to a kernel argument's memory group (IRON flow). cacheable=1 for instructions.
g14_bo* g14_bo_new_group(g14_npu* h, size_t size, int arg_idx, int cacheable) {
    return guard([&]() -> g14_bo* {
        auto flags = cacheable ? XCL_BO_FLAGS_CACHEABLE : XRT_BO_FLAGS_HOST_ONLY;
        return new g14_bo{xrt::bo{h->dev, size, flags, h->kernel.group_id(arg_idx)}};
    }, nullptr);
}

g14_bo* g14_bo_new(g14_npu* h, size_t size) {
    return guard([&]() -> g14_bo* { return new g14_bo{xrt::ext::bo{h->dev, size}}; }, nullptr);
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
// start + wait; returns the ert_cmd_state (4 = completed) or -1 on exception.
int g14_run_exec(g14_run* r, unsigned timeout_ms) {
    return guard([&]() -> int {
        r->run.start();
        return static_cast<int>(r->run.wait(std::chrono::milliseconds{timeout_ms}));
    }, -1);
}
void g14_run_free(g14_run* r) { delete r; }

}
