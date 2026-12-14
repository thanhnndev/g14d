# NPU without XRT: talking to amdxdna directly

Status: design + first crate (`crates/g14d-xdna`). The XRT host in `g14d-npu` stays the default until parity and
the numbers below are reviewed.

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
| data buffers | `CREATE_BO` type `SHARE`, `GET_BO_INFO` (→ `map_offset`, `xdna_addr`), `mmap` | what XRT makes for `XRT_BO_FLAGS_HOST_ONLY` |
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
| bo0…bo4 | 0x14, 0x1C, 0x24, 0x2C, 0x34 | 8 each | `xdna_addr` of each data BO (0 if unused) |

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
  XRT maps it `MAP_LOCKED`; we map it without `MAP_LOCKED`. The driver may still pin the pages; see the numbers.

## Risks

- **Driver ABI between kernels.** The uapi has already changed once in our window (7.1 → 7.3 added `WAIT_CMD`).
  The ioctls we use (0–7, `GEM_CLOSE`, `SYNCOBJ_*`) are stable upstream ABI; the *command packet* format is not
  uapi (it is shared by XRT and the driver), so a driver change there would break XRT too. Mitigation: the crate
  checks ioctl struct sizes at compile time against the 7.3 header and refuses a driver whose `DRM_IOCTL_VERSION`
  name is not `amdxdna`; parity tests run on every kernel update (`cargo test -p g14d-xdna -- --ignored`).
- **Firmware behaviour XRT hides.** XRT retries `DEV` BO allocation by growing the heap on `EAGAIN`; we allocate a
  64 MiB heap and fail clearly if it is full (g14d designs use a few hundred KiB of `DEV` memory).
- **Concurrent use.** Mic and face each open their own fd and context, as with XRT.
- The out-of-tree driver source is newer than the in-tree 7.3 module; code paths read there may not match. The
  parity test on the machine is the check, not the source reading.

## Results

See the end of this file (filled in from `cargo run -p g14d-xdna --example parity` on the GA403WM).
