#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/xrt_bo.h>
#include <cstdio>
#include <memory>
#include <vector>
struct Npu { xrt::device dev; xrt::hw_context ctx; xrt::kernel k; std::vector<xrt::bo> bos; };
extern "C" Npu* npu_open(const char* xclbin, const char* elf, const char* kname) {
  try {
    auto n = new Npu();
    n->dev = xrt::device(0);
    auto xb = xrt::xclbin(std::string(xclbin));
    n->dev.register_xclbin(xb);
    n->ctx = xrt::hw_context(n->dev, xb.get_uuid());
    xrt::module mod{xrt::elf{std::string(elf)}};
    n->k = xrt::ext::kernel(n->ctx, mod, kname);
    for (int i=0;i<5;i++) n->bos.emplace_back(xrt::ext::bo(n->ctx, 20));
    return n;
  } catch (const std::exception& e) { fprintf(stderr, "npu_open: %s\n", e.what()); return nullptr; }
}
extern "C" int npu_run(Npu* n) {
  try {
    xrt::run r(n->k);
    r.set_arg(0, 3);
    for (int i=0;i<5;i++) r.set_arg(3+i, n->bos[i]);
    r.start(); r.wait2();
    return 0;
  } catch (const std::exception& e) { fprintf(stderr, "npu_run: %s\n", e.what()); return -1; }
}
extern "C" void npu_close(Npu* n) { delete n; }
