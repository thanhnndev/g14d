# NPU without XRT: talking to amdxdna directly

Status: crate `crates/g14d-xdna` runs every g14d design on the GA403WM, **bit-exact against XRT**: the three
DPDFNet2 designs of the mic (xclbin + instruction stream) and the eight full-ELF designs of face and `ops::chain`.
Same dispatch latency, the same or less CPU, fewer threads, less memory. `g14d_npu::host` uses it (feature
`xdna`, now what mic and face build with); the XRT host stays as a fallback (feature `xrt`, `G14D_NPU_HOST=xrt`).
The mic's PipeWire process idles at 10 MB with it, against 36–68 MB with XRT (see the results).

## Why

- The mic's PipeWire filter-chain process is ~35 MB RSS idle against ~10 MB for the speaker chain. Measured
  (results below): ~4.5 MB of it is the XRT libraries and `libstdc++` that stay mapped after first use, the rest
  is memory glibc keeps after the worker and XRT's threads free it.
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
  register map is built once per design and patched in place), the run object model, the ELF section-buffer
  machinery (we keep one patched copy of the control code per design).
- The pending-queue thread per hardware queue (we submit from the caller's thread; one in-flight command per
  design is all g14d uses).
- C++ exceptions, the INI config reader, trace points, BO dumps, the buffer cache, `xrt::ext::bo`, ELFIO,
  preemption save/restore buffers (none of our ELFs has them). Control packets were added on 2026-12-16 to measure
  them for DPDFNet2; no shipped design uses them.
- Build-time dependencies: no C++ compiler, no XRT headers, no `xrt-plugin-amdxdna` build.

## Full-ELF designs (face, `ops::chain`)

`aiecc --get-full-elf` writes an AIE2P ELF32 (OS/ABI 69, ABI version 0x21 → "group ELF", major 2). Repackaging
these as xclbin + insts is not possible for the chain designs: each layer is its own `aie.device`, and the control
code reloads the array between layers with `load_pdi` ops that point at `.pdi.N` sections. So `elf.rs` reads the ELF
the way XRT's `elf_aie_gen2` does (`xrt_elf.cpp`, `elf_patcher.cpp`, `xrt_module.cpp` `module_run_aie_gen2`):

| piece | where |
|---|---|
| kernel `main:run` | the `.group` section whose signature symbol is the sub-kernel object `run`; that symbol's `st_shndx` is the index of the kernel function symbol `_Z4mainPcPcPcPc` (demangled up to `(`) |
| control code | the group's `.ctrltext*` member sections, concatenated |
| PDIs | `.pdi.N` sections, keyed by name (several sections of one name are concatenated) |
| patches | `.rela.dyn` (`Elf32_Rela`) into the group's control code; the dynamic symbol's name is the argument index (`"0"`, `"2"`) or the PDI name, its `st_shndx` the patched `.ctrltext` section |
| partition | first note of `.note.xrt.configuration`: number of columns |

Only two relocation types occur in our ELFs, and only those are accepted:

- `5` = `shim_dma_48`: a shim DMA buffer descriptor at `offset`; `base = ((bd[2] & 0xFFFF) << 32 | bd[1]) +
  buffer address + addend + 0x8000_0000`, then `bd[1] = base & !3`, `bd[2] = bd[2] & 0xFFFF_0000 | base >> 32`;
- `8` = `address_64`: the device address of a PDI buffer, two words little end first.

Running one: `CREATE_HWCTX` with `num_tiles = partition columns × core rows` and `max_opc = 0`, **no**
`CONFIG_CU` (the control code loads the PDIs itself); each PDI and the control code in a `DEV` buffer (XRT: use
`pdi` / `instruction`, `XRT_BO_FLAGS_CACHEABLE`); on the first dispatch after a buffer change the pristine control
code is copied, patched and synced. The packet is `ERT_START_NPU_PREEMPT_ELF` (opcode 22, chosen by XRT when the
ELF has PDI sections): header with count 13, CU mask 1, `ert_npu_preempt_data` (instruction buffer address, save
and restore buffers 0, instruction size, sizes 0, 0 properties), then argument 0's address. The driver's
`aie2_cmdlist_fill_npu_elf` takes only the instruction buffer from it and sends `EXEC_NPU_TYPE_ELF`.

## What we do not cover yet

- The XRT recipe flow (`validate.xclbin` + `nop.elf`), used only by the `npu-dispatch` example; `host::Design::
  xclbin_elf` needs the `xrt` feature.
- ELF features none of our designs use: preemption save/restore, scratch pads, relocation types
  other than 5 and 8, more than one sub-kernel per kernel (rejected with a clear error).
- Command chains (`ERT_CMD_CHAIN`, up to 64 commands in one submission): not needed for DPDFNet2, one dispatch per hop since
  2026-12-16; the packet format is in the BTF (`struct amdxdna_cmd_chain`).

## The switch in g14d-npu

`g14d_npu::host::Design` has the API `xrt::Design` had (`xclbin_insts`, `full_elf`, `add_buffer`, `buffer`,
`buffer_mut`, `dispatch`, `Error(pub String)`). Feature `xdna` uses g14d-xdna; feature `xrt` is the XRT shim, kept as
the fallback. With both built in, `xdna` is used unless `G14D_NPU_HOST=xrt` is in the environment at load time.

| crate | feature | host |
|---|---|---|
| g14d-denoise | `npu` | xdna |
| g14d-denoise | `npu-xrt` | xdna, XRT with `G14D_NPU_HOST=xrt` |
| g14d-mic | `npu` (default) / `npu-xrt` | as g14d-denoise |
| g14d-face | `npu` | xdna |
| g14d-face | `xrt` (= `npu` + XRT; the PKGBUILD's flag) | xdna, XRT with `G14D_NPU_HOST=xrt` |

`libg14d_mic.so` and `g14d-faced` built with `npu` need only `libc`, `libm`, `libgcc_s`: no `libxrt_coreutil`, no
`libstdc++`. g14d-xdna cannot depend on g14d-npu any more (cycle), so the parity and bench examples live in g14d-npu:
`xdna-parity` (needs both features) and `xdna-bench`.

## Lifetime and background cost

- Nothing is opened until the first `Design` load. All designs of a process share one device (`Device::shared`:
  one fd, one heap), as XRT does; it closes when the last design drops. With a device per design, face's four
  designs held four heaps (280 MB RSS, against 84 MB shared).
- Who closes: the mic worker (`g14d-denoise/src/rt.rs`) drops its NPU session 3 s after the last hop (`NPU_IDLE`);
  `g14d-faced` loads the recognizer for an attempt and drops it right after (`warm_minutes` = 0 by default) or
  after `warm_minutes`. Both drop every `Design`, so the device closes.
- The crate links only `libc` (already in the lockfile); a process that never touches the NPU pays only the Rust
  code it links.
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
  hardware test (`cargo test -p g14d-xdna -- --ignored`) and the `xdna-parity` example should be run on every kernel update.
- **A wrong address is not reported.** With a bad buffer address (our first try passed `AMDXDNA_INVALID_ADDR`) the
  command still ends `COMPLETED` and the output is simply not written. The hardware test checks the output buffer
  was written; parity against XRT is the real check.
- **Firmware behaviour XRT hides.** XRT retries `DEV` BO allocation by growing the heap on `EAGAIN`; we allocate a
  64 MiB heap and fail clearly if it is full (g14d designs use a few hundred KiB of `DEV` memory).
- **Concurrent use.** Mic and face are separate processes: each has its own fd and contexts, as with XRT. Within
  a process the designs share one fd and heap; 64 MiB holds all our `DEV` buffers (face's four designs together
  use a few MiB of PDIs and control code).
- The out-of-tree driver source is newer than the in-tree 7.3 module; code paths read there may not match. The
  parity test on the machine is the check, not the source reading.

## Results (GA403WM, kernel 7.3.8-1-cachyos, on AC, 2026-12-14)

Conditions: the live mic filter-chain was idle (no `/dev/accel` fd open), so nothing else used the NPU. Designs:
the three installed DPDFNet2 designs of the mic (`~/.local/share/g14d/npu/designs/*`, xclbin + `insts.bin`).

### Parity

```
cargo run --release -p g14d-npu --features xdna,xrt --example xdna-parity -- <3 design dirs> --runs 50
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

`xdna-bench`, separate processes; the xdna binary is built **without** `xrt`, so it does not link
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

### Full-ELF designs

```
cargo run --release -p g14d-npu --features xdna,xrt --example xdna-parity -- <dirs> --runs 20
yunet (full ELF): buffers [286720, 148800, 25088, 3042816] × 20 runs: 0 of 70068480 bytes differ
sface/0 (full ELF): buffers [200704, 15232, 200704, 1605632] × 20 runs: 0 of 40445440 bytes differ
sface/1 (full ELF): buffers [200704, 422912, 114688, 802816] × 20 runs: 0 of 30822400 bytes differ
sface/2 (full ELF): buffers [114688, 3422208, 57344, 229376] × 20 runs: 0 of 76472320 bytes differ
08b271bb245a1fd1 (full ELF): ... 0 of 70068480 bytes differ
8d32c8b32181ab5f (full ELF): ... 0 of 40445440 bytes differ
19b0f738b1f8d5a0 (full ELF): ... 0 of 30822400 bytes differ
4e4bf7717c5d2b41 (full ELF): ... 0 of 76472320 bytes differ
parity: bit-exact on 8 design(s)
```

The face designs get their real `params.bin` in buffer 1; everything else gets fresh small values every run.
After the switch to `Device::shared` all 11 installed designs (3 xclbin, 8 ELF) were run again, 10 runs each:
bit-exact.

`xdna-bench`, 1000 back-to-back dispatches, 2 repetitions, NPU free:

| design | xdna p50 / p99 µs | XRT p50 / p99 µs | CPU µs/dispatch xdna | XRT |
|---|---|---|---|---|
| yunet | 608–621 / 669–689 | 604–629 / 664–694 | 38.2–39.6 | 37.0–38.7 |
| sface/0 | 1144–1161 / 1192–1235 | 1155–1162 / 1243–1253 | 27.5–29.0 | 30.1–34.6 |
| sface/1 | 1853–1855 / 1925–1932 | 1842–1858 / 1929–1940 | 31.3–32.2 | 28.9–34.4 |
| sface/2 | 1946–1959 / 2042–2069 | 1947–1948 / 2050–2051 | 57.7–58.1 | 55.9–56.9 |

The same within noise. Memory: 2.6 vs 6.6 MB before open, 72.2 vs 79.6 MB with yunet open. Face's four designs
open at once in one process: 83.9 MB RSS and 1 thread (xdna) against 87.4 MB and 5 threads (XRT); 6.71 vs 6.65 ms
for one frame through all four.

### The mic PipeWire process

The complaint: the mic filter-chain sat at 35 MB RSS idle, the speaker chain at 10 MB. Breakdown of the live
process (`/proc/<pid>/smaps`, NPU closed, 6 s after a capture): one 19.4 MB anonymous mapping (a glibc thread
arena: memory freed by the worker and XRT's threads, kept by malloc), the XRT libraries that stay mapped after
the device closes (`libxrt_coreutil` 2.7 MB, `libxrt_core` 1.1 MB, `libxrt_driver_xdna` 0.6 MB), `libstdc++`
2.0 MB, and the plugin itself 0.8 MB. Never used, the process is 12 MB.

Measured with a private filter-chain (same config as g14d's, node `g14d.mictest`, priority 0, captured from the
hardware mic with `pw-record` for 8–12 s, then 6 s idle so the worker closes the NPU), the installed plugin (XRT)
against the new build (xdna), 2 and 5 cycles each:

| stage | xdna RSS | XRT RSS |
|---|---|---|
| started, never used | **8.3–8.5 MB**, 2 threads | 11.8–12.2 MB, 2 threads |
| capturing (NPU open) | 110–116 MB, 4 threads | 117–141 MB, 7 threads |
| 6 s after each stop (NPU closed), cycles 1…5 | **10.1, 10.1, 19.7, 18.7, 40.9 MB** | 35.9, 47.9, 44.3, 42.2, 42.0 MB |
| second run, cycles 1, 2 | 11.3, 21.4 MB | 36.1, 68.1 MB |

The 73 MB of `/dev/accel/accel0` while capturing is the same with both hosts (the 64 MiB heap plus data buffers)
and goes away when the worker closes the NPU. With xdna the idle floor is the speaker chain's (10 MB): no XRT
libraries, no XRT threads. What still varies after a stop is anonymous memory the worker freed and glibc kept
(2.7 to 34 MB of `Anonymous` across cycles; it was 22 to 54 MB with XRT). That is ours, in `g14d-denoise/src/rt.rs`
(owned by the mic branch, so not changed here): `release()` closes the NPU but keeps the loaded `Dpdfnet` (~14 MB
live while loaded, `Dpdfnet::load` takes 9 ms) and never trims. Proposed fix: on the idle release drop the model
too (`model = None`) and call `libc::malloc_trim(0)`; standalone, that takes the freed 5.5 MB of anonymous memory
back to 0.6 MB. The next hop reloads it (9 ms plus the ~50 ms NPU open), while the first hops pass through as
they do today.

### Not done yet

- The recipe flow, command chains, the ELF features listed above.
- Battery power numbers.
- Packaging no longer depends on XRT (face builds with `npu`, its service no longer raises `LimitMEMLOCK`: the
  direct host runs with a 64 KiB memlock limit). The mic designs are now full ELFs as well (next section), so not
  even `xclbinutil` is needed.

### The mic designs as full ELF

`ops::worker::Design::build` now writes `design.elf` (kernel `main:run`) instead of `final.xclbin` + `insts.bin`;
aiecc and Peano only. A plain worker device in a full ELF does not run: its control code has no PDI load (no
`address_64` relocation; `.pdi.1` is there but nothing loads it) and the dispatch times out, with XRT too. So
`Design::elf_mlir` wraps the worker device as the one stage of a `mlir::Chain` (`@w` / `@s`, run by `@main:run` with
`aiex.configure`), which puts the `load_pdi` in the control code, as for face. The build key is still the FNV of the
worker MLIR, unchanged, so a new build lands in the same cache directory as the old xclbin one.

Cache: `cached_build` returns `design.elf` when present. Without a toolchain (the plugin at run time) it still loads
a legacy `final.xclbin` + `insts.bin` of the same key, so the mic keeps its NPU after an upgrade; the next
`g14d-mic-setup` builds the ELF and deletes the two xclbin files.

Checks (2026-12-14):
- `AIE_XCLBINUTIL=/nonexistent/xclbinutil g14d-mic-setup <model> <fresh dir>`: the 3 designs built in 142 s, same
  keys as the installed ones (5a4a…, 0ea9…, 4dd3…), one hop on the NPU ok.
- `mic-elf-parity` (g14d-npu example, both on g14d-xdna), 50 dispatches each with fresh inputs every run, every
  buffer read back: 0 of 24.8 / 96.2 / 265.2 MB differ. 4dd3… carries state between dispatches and stays bit-exact,
  so reloading the PDI each dispatch does not touch it.
- `g14d-denoise` `tests/rt.rs` on the ELF cache: 0 late hops, Threaded output = offline NPU model (inf dB), NPU vs
  f32 21.0 dB (the same as with the xclbin cache), released after 3 s idle and reopened in 11 ms.
- `xdna-bench`, 3000 back-to-back / 1000 paced (8 ms) dispatches, two clean repetitions (the machine was noisy: CPU
  per dispatch varied up to 2× between runs of the same binary):

| design | mode | xclbin p50 / p99 µs | ELF p50 / p99 µs | CPU µs/dispatch xclbin | ELF |
|---|---|---|---|---|---|
| 5a4a… | back to back | 673–676 / 716–953 | 640–656 / 690–692 | 11.4–28.8 | 11.1–13.4 |
| 5a4a… | paced | 692–724 / 833–1101 | 684–701 / 748–831 | 39.2–56.4 | 30.5–44.3 |
| 0ea9… | back to back | 1553–1573 / 1657–1735 | 1551–1579 / 2336–2464 | 32.1–35.8 | 39.7–65.3 |
| 0ea9… | paced | 1610–1704 / 2132–6862 | 1582–1628 / 1859–4018 | 88.4–118.3 | 57.7–79.4 |
| 4dd3… | back to back | 2132–2168 / 2299–3154 | 2114–2149 / 2399–2617 | 84.7–114.7 | 76.2–89.6 |
| 4dd3… | paced | 2183–2184 / 2598–2646 | 2167–2200 / 2419–3018 | 98.9–108.3 | 101.5–129.0 |

  Same p50 (the ELF a few µs lower in 5 of 6 rows); the tails move both ways within the noise. RSS with the design
  open: 68.7 / 70.3 / 73.5 MB (xclbin) against 68.9 / 70.4 / 73.7 MB (ELF).
