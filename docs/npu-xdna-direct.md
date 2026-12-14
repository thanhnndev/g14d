# NPU without XRT: talking to amdxdna directly

Status: crate `crates/g14d-xdna` works on the GA403WM: **bit-exact against XRT on the three DPDFNet2 designs of
the mic**, same dispatch latency, less CPU per paced dispatch, one thread instead of two, and 2.5 MB instead of
6.5 MB RSS before the NPU is opened. The XRT host in `g14d-npu` stays the default until the main chat switches it.

## Why

- The mic's PipeWire filter-chain process is ~35 MB RSS idle against ~10 MB for the speaker chain. The ~25 MB is
  `libxrt_core`, `libxrt_coreutil`, `libxrt_driver_xdna` and their C++/boost dependencies, mapped as soon as the
  LADSPA plugin is loaded, even if the NPU is never opened.
- XRT starts a thread per hardware queue (`hwq::process_pending_queue`, sleeping on a condition variable) and keeps
  a device object, an xclbin registry, a kernel/arg metadata model and a buffer cache per process.
- Building needs the system XRT and the out-of-tree `xrt-plugin-amdxdna` (a 1.7 GB build directory).

Everything g14d needs from XRT is: create a hardware context for one xclbin, allocate a few buffers, put one ERT
command packet in a command buffer, submit it, wait. That is ~10 ioctls on `/dev/accel/accel0`.

## Sources used (all local)

- uapi: `/usr/src/linux-cachyos/include/uapi/drm/amdxdna_accel.h` (the running 7.3 kernel's own copy).
  `/usr/include/drm/amdxdna_accel.h` is from `linux-api-headers` 7.1 and is **older**: 7.3 added
  `DRM_AMDXDNA_WAIT_CMD` (= 9), which is why `GET_ARRAY` is 10 in both. We only use ioctls 0–7, unchanged.
- Kernel-side structs of the loaded module, from its BTF: `bpftool btf dump file /sys/kernel/btf/amdxdna format c`
  (`struct amdxdna_cmd { u32 header; u32 data[]; }`, `amdxdna_cmd_start_npu`, `amdxdna_cmd_chain`).
- The XRT shim: `packaging/xrt-plugin-amdxdna/src/xdna-driver/src/shim/` (`host/platform_host.cpp` = every ioctl
  XRT issues, `kmq/hwctx.cpp` = context + CU config, `kmq/pcidev.cpp` = device heap, `buffer.cpp` = BO types and
  mmap, `hwq.cpp` = submit/wait), XRT core `xrt/src/runtime_src/core/common/api/xrt_kernel.cpp` (the command
  packet), and the out-of-tree driver `src/driver/amdxdna/` (how the firmware message is built from the packet).
  The in-tree module is not the out-of-tree source; where they could differ we follow what XRT sends.

## The ioctls

| Step | ioctl | Notes |
|---|---|---|
| open | `open("/dev/accel/accel0", O_RDWR \| O_CLOEXEC)` | mode 0666 on this machine; no root |
| device info | `DRM_IOCTL_AMDXDNA_GET_INFO` (`QUERY_AIE_METADATA`) | core row count → `num_tiles` |
| device heap | `CREATE_BO` type `DEV_HEAP` (64 MiB), `GET_BO_INFO`, `mmap` | once per open fd, size must be a multiple of 64 MiB; must be mmapped before any `DEV` BO |
| PDI buffer | `CREATE_BO` type `DEV` (carved from the heap) | `CONFIG_HWCTX` refuses any other type |
| hardware context | `CREATE_HWCTX` (`max_opc`, `num_tiles`, zero QoS) | returns `handle` + `syncobj_handle` |
| CU config | `CONFIG_HWCTX` `DRM_AMDXDNA_HWCTX_CONFIG_CU` with `{pdi_bo, func}` per CU | firmware loads the PDI |
| data buffers | `CREATE_BO` type `SHARE`, `GET_BO_INFO` (→ `map_offset`, `xdna_addr`), `mmap` | what XRT makes for `XRT_BO_FLAGS_HOST_ONLY`. On 7.3 `xdna_addr` is `AMDXDNA_INVALID_ADDR`: the NPU reaches SHARE BOs through the process address space (SVA/PASID), so the address in the packet is **the host mapping** (XRT's `buffer::paddr()` does the same) |
| instruction buffer | `CREATE_BO` type `DEV` | what XRT makes for `XCL_BO_FLAGS_CACHEABLE` in kernel group 1 |
| command buffer | `CREATE_BO` type `CMD`, `mmap` | the driver reads the packet from it and writes the state back |
| cache sync | `SYNC_BO` (to / from device, offset, size) | the NPU is not cache coherent |
| submit | `EXEC_CMD` type `SUBMIT_EXEC_BUF`, one cmd handle, every argument BO handle | returns `seq` |
| wait | `DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT` on the context syncobj, point = `seq`, `WAIT_FOR_SUBMIT`, absolute `CLOCK_MONOTONIC` timeout | `ETIME` = timeout. (`WAIT_CMD` exists in 7.3 but XRT prefers the syncobj when the context has one) |
| close | `GEM_CLOSE` per BO, `SYNCOBJ_DESTROY`, `DESTROY_HWCTX`, `close(fd)` | dropping the fd also releases everything |

## The command packet (xclbin + instruction stream flow)

XRT sends opcode `ERT_START_CU` for a kernel of type `dpu` without an ELF module (`xrt_kernel.cpp`:
`initialize_command_header`), not `ERT_START_NPU`. The command buffer holds:

```
word 0  header: state NEW(1) | extra_cu_masks 0 <<10 | count <<12 | opcode ERT_START_CU(0) <<23 | type ERT_CU(3) <<28
word 1  cu_mask = 1 << cu_index        (CU 0: the only CU in an mlir-aie xclbin)
word 2… register map, laid out by the kernel's <arg offset=…> in EMBEDDED_METADATA
```

`count` = number of CU masks + register-map words, and the register map is as long as the last argument's
`offset + size`. For mlir-aie's `MLIR_AIE` kernel the map is packed (not 8-aligned):

| arg | offset | size | value |
|---|---|---|---|
| opcode | 0x00 | 8 | 3 |
| instr | 0x08 | 8 | `xdna_addr` of the instruction BO |
| ninstr | 0x10 | 4 | instruction stream size **in bytes** (mlir-aie 1.5.0) |
| bo0…bo4 | 0x14, 0x1C, 0x24, 0x2C, 0x34 | 8 each | address of each data BO: its host mapping (0 if unused) |

The driver copies the payload after the CU masks into the firmware message (`MSG_OP_EXECUTE_BUFFER_CF` /
the NPU command slot). The arg BO handles in `EXEC_CMD.args` only make the driver hold and pin the BOs for the
duration of the job.

When the job is done the driver writes the ERT state into the header's low 4 bits (`COMPLETED` = 4, `ERROR` = 5,
`ABORT` = 6, `TIMEOUT` = 8) and signals the syncobj at point `seq`.

## The xclbin

Only what the shim's `xclbin_parser` reads:

- `AIE_PARTITION` (section kind 32): `operations_per_cycle` → `max_opc`, `info.column_width` → columns,
  and the PDI images; the PDI of a CU is the one whose CDO group lists the kernel's `dpu_kernel_id`.
- `EMBEDDED_METADATA` (kind 2): the kernel XML: name, `dpu_kernel_id`, `functional` (→ `cu_func`) and every
  `<arg>`'s offset and size (the register map above).
- `IP_LAYOUT` (kind 8): the CU order (`MLIR_AIE:MLIRAIE` is CU 0).

`num_tiles` = columns × core rows (4 on Strix), as XRT computes it. Nothing else of the xclbin is needed (no UUID
registration, memory topology, connectivity: the instruction buffer is a `DEV` BO and data buffers are `SHARE`).

## What we drop from XRT

- The xclbin registry, UUIDs, `xrt::device` / `hw_context` objects, kernel argument metadata at run time (the
  register map is built once per design and patched in place), the run object model.
- The pending-queue thread per hardware queue (we submit from the caller's thread; one in-flight command per
  design is all g14d uses).
- C++ exceptions, the INI config reader, trace points, BO dumps, the buffer cache, `xrt::ext::bo` and the ELF
  module loader.
- Build-time dependencies: no C++ compiler, no XRT headers, no `xrt-plugin-amdxdna` build.

## What we do not cover yet

- **Full-ELF designs** (`aiecc --get-full-elf`, used by face and `g14d_npu::ops::chain`): XRT parses the ELF,
  configures the context from its PDIs, and *patches* buffer addresses into the control code (`.rela` entries)
  before sending `ERT_START_NPU`. That is a larger job. The cheaper path is to package those designs as xclbin +
  instruction stream too (same MLIR, `aiecc --xclbin --npu-insts`), which this crate already runs. To be checked
  with face (`g14d-face` is owned by another session right now).
- The XRT recipe flow (`validate.xclbin` + `nop.elf`), used only by the `npu-dispatch` example.
- Command chains (`ERT_CMD_CHAIN`, up to 64 commands in one submission): possible later for DPDFNet2's 3 dispatches
  per hop; the packet format is in the BTF (`struct amdxdna_cmd_chain`).

## Lifetime and background cost

- Nothing is opened until the first `Device::open` / `Design::load`. The crate links only `libc` (already in the
  lockfile); a process that never touches the NPU pays only the Rust code it links.
- Every handle is RAII: `Bo`, `HwCtx` and `Device` close their GEM handle / context / fd on drop, in that order
  (a `Design` owns its buffers before its context before its device).
- The 64 MiB device heap is per open fd and is required by the driver (multiple of 64 MiB, `DEV` BOs live in it).
  XRT maps it `MAP_LOCKED`; we map it without. It makes no difference: the driver maps every page of the heap at
  `mmap`, so **an open NPU costs ~66 MB RSS (RssShmem) with either host**. The real saving is therefore to keep the
  NPU closed while it is not used (mic not captured, no face request), which the lazy open makes cheap: open +
  buffers + first dispatch takes ~50 ms (165 ms the very first time after boot).

## Risks

- **Driver ABI between kernels.** The uapi has already changed once in our window (7.1 → 7.3 added `WAIT_CMD`).
  The ioctls we use (0–7, `GEM_CLOSE`, `SYNCOBJ_*`) are stable upstream ABI; the *command packet* format is not
  uapi (it is shared by XRT and the driver), so a driver change there would break XRT too. Mitigation: the crate
  checks ioctl struct sizes at compile time and the ioctl numbers in a unit test against the 7.3 header, refuses a
  driver whose `DRM_IOCTL_VERSION` name does not start with `amdxdna` (7.3 says `amdxdna_accel_driver`), and the
  hardware test (`cargo test -p g14d-xdna -- --ignored`) and `examples/parity` should be run on every kernel update.
- **A wrong address is not reported.** With a bad buffer address (our first try passed `AMDXDNA_INVALID_ADDR`) the
  command still ends `COMPLETED` and the output is simply not written. The hardware test checks the output buffer
  was written; parity against XRT is the real check.
- **Firmware behaviour XRT hides.** XRT retries `DEV` BO allocation by growing the heap on `EAGAIN`; we allocate a
  64 MiB heap and fail clearly if it is full (g14d designs use a few hundred KiB of `DEV` memory).
- **Concurrent use.** Mic and face each open their own fd and context, as with XRT.
- The out-of-tree driver source is newer than the in-tree 7.3 module; code paths read there may not match. The
  parity test on the machine is the check, not the source reading.

## Results (GA403WM, kernel 7.3.8-1-cachyos, on AC, 2026-12-14)

Conditions: the live mic filter-chain was idle (no `/dev/accel` fd open), so nothing else used the NPU. Designs:
the three installed DPDFNet2 designs of the mic (`~/.local/share/g14d/npu/designs/*`, xclbin + `insts.bin`).

### Parity

```
cargo run --release -p g14d-xdna --features xrt-parity --example parity -- <3 design dirs> --runs 50
5a4af8332f9ebce0: buffers [21952, 352256, 121792] × 50 runs: 0 of 24800000 bytes differ
0ea98af106f48002: buffers [11392, 1900800, 11392] × 50 runs: 0 of 96179200 bytes differ
4dd3f2d1b4eb3feb: buffers [180224, 5112000, 12352] × 50 runs: 0 of 265228800 bytes differ
parity: bit-exact on 3 design(s)
```

Every buffer gets the same deterministic small values in both hosts, refilled with a new seed each run; every
buffer is read back after every dispatch and compared byte for byte (386 MB compared). Each host is also
deterministic against itself. `4dd3…` keeps state between dispatches (two runs on one load differ), so the same
sequence from a fresh load is what is compared.

### Latency and CPU

`examples/bench`, separate processes; the xdna binary is built **without** `xrt-parity`, so it does not link
libxrt at all. Each dispatch syncs the inputs to the device and the output back, as the mic does. Two repetitions
each, alternating hosts; back to back 3000 dispatches, paced 1000 dispatches with 8 ms sleeps (the mic's hop).
CPU = user + system time of the process per dispatch.

| design | mode | xdna p50 / p99 / max µs | XRT p50 / p99 / max µs | CPU µs/dispatch xdna | XRT |
|---|---|---|---|---|---|
| 5a4a… (3 col) | back to back | 644–660 / 701–706 / 827–939 | 641–656 / 707–743 / 926–1624 | 11.1–11.2 | 10.8–16.4 |
| 5a4a… | paced 8 ms | 690–696 / 786–787 / 923–1130 | 688–693 / 787–835 / 1010–1323 | 28.8–30.8 | 32.2–34.2 |
| 0ea9… (7 col) | back to back | 1536–1544 / 1630–1650 / 1710–2372 | 1548–1575 / 1625–1769 / 1803–2438 | 28.5–30.8 | 30.8–37.7 |
| 0ea9… | paced 8 ms | 1576–1594 / 1684–1981 / 2253–2351 | 1601–1616 / 2184–2475 / 2996–4779 | 45.7–47.1 | 55.4–60.0 |
| 4dd3… (7 col) | back to back | 2117–2146 / 2242–2283 / 2632–2969 | 2123–2140 / 2489–3523 / 5882–6593 | 72.3–76.8 | 85.3–124.1 |
| 4dd3… | paced 8 ms | 2172 / 2474–2961 / 3372–3704 | 2177–2213 / 2943–3154 / 4189–5830 | 93.5–107.2 | 107.9–161.0 |

Median latency is the same (the NPU's compute dominates). The direct host has the same or lower p99 and a lower
max in every row, and uses up to ~25 % less CPU per dispatch on the big designs. Both make exactly 1 voluntary
context switch per back-to-back dispatch (the syncobj wait).

### Memory and threads

| | xdna | XRT |
|---|---|---|
| RSS before the NPU is opened (binary linked, nothing opened) | **2.5 MB** (file 2.0 MB) | 6.5 MB (file 5.7 MB; `libxrt_coreutil` only, `libxrt_core` + `libxrt_driver_xdna` come at device open) |
| RSS with a design open | 70.2 MB (shmem 67.7 MB) | 77.5 MB (shmem 67.7 MB) |
| threads with a design open | **1** | 2 (XRT's pending-queue thread) |
| RSS after the design is dropped | 2.6 MB | — |

For scale: the live mic filter-chain (`pipewire -c filter-chain.conf`), idle with the NPU closed, maps
`libxrt_core`, `libxrt_coreutil` and `libxrt_driver_xdna`; it showed 11 MB RSS with another 35 MB of it swapped
out (`SwapPss`). Moving it to g14d-xdna removes those libraries from the process.

### Not done yet

- Full-ELF designs (face, `ops::chain`), the recipe flow, command chains (see above).
- Battery power numbers.
- Switching `g14d-npu`'s host (step 4): waits until main has the mic/NPU-sharing and face-template merges.
