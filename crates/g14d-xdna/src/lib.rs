//! A small host for the AMD XDNA NPU that talks to the in-kernel `amdxdna` driver directly: DRM accel ioctls on
//! `/dev/accel/accel0`, no libxrt, no C++. See `docs/npu-xdna-direct.md`.
//!
//! - [`Device`]: the open fd, the per-fd 64 MiB device heap, device facts.
//! - [`Bo`]: a buffer object with a host mapping (SHARE for data, DEV inside the heap, CMD for command packets).
//! - [`HwCtx`]: a hardware context configured with one PDI (one CU).
//! - [`Design`]: an mlir-aie xclbin + instruction stream, with its data buffers; the same calls as
//!   `g14d_npu::xrt::Design` (`xclbin_insts`, `add_buffer`, `buffer`, `buffer_mut`, `dispatch`).
//!
//! Nothing is opened until a `Device` or `Design` is made; everything is released on drop.
use std::fmt;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;
use std::sync::Arc;

pub mod elf;
pub mod sys;
pub mod xclbin;

pub use elf::FullElf;
pub use xclbin::Xclbin;

/// Error from the driver (ioctl name + errno) or from this crate.
#[derive(Debug, Clone)]
pub struct Error(pub String);
impl Error {
    pub fn msg(s: impl Into<String>) -> Error {
        Error(s.into())
    }
    fn os(what: &str, e: io::Error) -> Error {
        Error(format!("{what}: {e}"))
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

pub const DEVICE_PATH: &str = "/dev/accel/accel0";
/// The driver wants the device heap in multiples of this (`dev_mem_size` on AIE2).
pub const HEAP_SIZE: usize = 64 << 20;
const PAGE: usize = 4096;

/// ERT command states the driver writes into the header's low 4 bits.
pub mod ert {
    pub const NEW: u32 = 1;
    pub const COMPLETED: u32 = 4;
    pub const ERROR: u32 = 5;
    pub const ABORT: u32 = 6;
    pub const TIMEOUT: u32 = 8;
    pub const START_CU: u32 = 0;
    pub const START_NPU_PREEMPT_ELF: u32 = 22;
    /// `ert_cmd_type::ERT_CU`.
    pub const TYPE_CU: u32 = 3;
    pub fn state_name(s: u32) -> &'static str {
        match s {
            1 => "new",
            2 => "queued",
            3 => "running",
            4 => "completed",
            5 => "error",
            6 => "abort",
            7 => "submitted",
            8 => "timeout",
            9 => "no response",
            _ => "unknown",
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Device

struct Heap {
    handle: u32,
    ptr: *mut u8,
    xdna_addr: u64,
}

struct DevInner {
    file: File,
    heap: Option<Heap>,
    core_rows: u32,
}
// The fd and the heap mapping are plain kernel objects; ioctls on one fd may come from any thread.
unsafe impl Send for DevInner {}
unsafe impl Sync for DevInner {}

impl Drop for DevInner {
    fn drop(&mut self) {
        if let Some(h) = self.heap.take() {
            unsafe { libc::munmap(h.ptr.cast(), HEAP_SIZE) };
            gem_close(self.file.as_raw_fd(), h.handle);
        }
        // the fd closes with `file`
    }
}

fn gem_close(fd: RawFd, handle: u32) {
    let mut a = sys::drm_gem_close { handle, pad: 0 };
    let _ = unsafe { sys::ioctl(fd, sys::DRM_IOCTL_GEM_CLOSE, &mut a) };
}

/// An open NPU (shared by its buffers and contexts; the fd closes when the last one drops).
#[derive(Clone)]
pub struct Device(Arc<DevInner>);

/// The device every [`Design`] of the process shares while one is alive (as XRT shares its device): one fd and one
/// 64 MiB heap, however many designs are loaded.
static SHARED: std::sync::Mutex<std::sync::Weak<DevInner>> =
    std::sync::Mutex::new(std::sync::Weak::new());

impl Device {
    /// The process-wide device, with its heap: the one already open if any design or buffer still holds it, else a
    /// fresh [`Device::open`]. It closes (heap unmapped, fd closed) when the last holder drops.
    pub fn shared() -> Result<Device> {
        let mut g = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = g.upgrade() {
            return Ok(Device(d));
        }
        let mut d = Device::open()?;
        d.ensure_heap()?;
        *g = Arc::downgrade(&d.0);
        Ok(d)
    }

    /// Open [`DEVICE_PATH`], check the driver is amdxdna (`amdxdna_accel_driver` on 7.3), read the AIE geometry. The device heap is made on the first
    /// DEV buffer.
    pub fn open() -> Result<Device> {
        Device::open_path(Path::new(DEVICE_PATH))
    }

    pub fn open_path(path: &Path) -> Result<Device> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| Error::os(&path.display().to_string(), e))?;
        let fd = file.as_raw_fd();

        let mut name = [0u8; 32];
        let mut v = sys::drm_version {
            name_len: name.len(),
            name: name.as_mut_ptr() as u64,
            ..Default::default()
        };
        unsafe { sys::ioctl(fd, sys::DRM_IOCTL_VERSION, &mut v) }
            .map_err(|e| Error::os("DRM_IOCTL_VERSION", e))?;
        let n = &name[..v.name_len.min(name.len())];
        if !n.starts_with(b"amdxdna") {
            return Err(Error::msg(format!(
                "{}: driver is {:?}, not amdxdna",
                path.display(),
                String::from_utf8_lossy(n)
            )));
        }

        let mut md = sys::amdxdna_drm_query_aie_metadata::default();
        let mut gi = sys::amdxdna_drm_get_info {
            param: sys::DRM_AMDXDNA_QUERY_AIE_METADATA,
            buffer_size: size_of_val(&md) as u32,
            buffer: &mut md as *mut _ as u64,
        };
        unsafe { sys::ioctl(fd, sys::DRM_IOCTL_AMDXDNA_GET_INFO, &mut gi) }
            .map_err(|e| Error::os("AMDXDNA_GET_INFO(AIE_METADATA)", e))?;

        Ok(Device(Arc::new(DevInner {
            file,
            heap: None,
            core_rows: md.core.row_count as u32,
        })))
    }

    fn fd(&self) -> RawFd {
        self.0.file.as_raw_fd()
    }

    /// Rows of compute tiles per column (4 on Strix).
    pub fn core_rows(&self) -> u32 {
        self.0.core_rows
    }

    /// The device heap must exist (and be mapped) before any DEV buffer. Made once; needs `&mut` access to the
    /// only handle, so a `Design` calls this before it shares the device.
    fn ensure_heap(&mut self) -> Result<()> {
        if self.0.heap.is_some() {
            return Ok(());
        }
        let fd = self.fd();
        let (handle, map_offset, xdna_addr) = create_bo(fd, HEAP_SIZE, sys::AMDXDNA_BO_DEV_HEAP)?;
        // XRT maps the heap at a 64 MiB-aligned address (and MAP_LOCKED); we keep the alignment, not the lock.
        let ptr = match map_aligned(fd, map_offset, HEAP_SIZE, HEAP_SIZE) {
            Ok(p) => p,
            Err(e) => {
                gem_close(fd, handle);
                return Err(e);
            }
        };
        let inner = Arc::get_mut(&mut self.0)
            .ok_or_else(|| Error::msg("device heap: the device is already shared"))?;
        inner.heap = Some(Heap {
            handle,
            ptr,
            xdna_addr,
        });
        Ok(())
    }

    /// Per-process buffer memory the driver accounts to `pid` (total, internal, heap use), in bytes.
    pub fn bo_usage(&self, pid: i32) -> Result<sys::amdxdna_drm_bo_usage> {
        let mut u = sys::amdxdna_drm_bo_usage {
            pid: pid as i64,
            ..Default::default()
        };
        let mut a = sys::amdxdna_drm_get_array {
            param: sys::DRM_AMDXDNA_BO_USAGE,
            element_size: size_of_val(&u) as u32,
            num_element: 1,
            pad: 0,
            buffer: &mut u as *mut _ as u64,
        };
        unsafe { sys::ioctl(self.fd(), sys::DRM_IOCTL_AMDXDNA_GET_ARRAY, &mut a) }
            .map_err(|e| Error::os("AMDXDNA_GET_ARRAY(BO_USAGE)", e))?;
        Ok(u)
    }
}

/// CREATE_BO + GET_BO_INFO → (handle, map_offset, xdna_addr).
fn create_bo(fd: RawFd, size: usize, ty: u32) -> Result<(u32, u64, u64)> {
    let mut c = sys::amdxdna_drm_create_bo {
        size: size as u64,
        type_: ty,
        ..Default::default()
    };
    unsafe { sys::ioctl(fd, sys::DRM_IOCTL_AMDXDNA_CREATE_BO, &mut c) }
        .map_err(|e| Error::os(&format!("AMDXDNA_CREATE_BO(type {ty}, {size} bytes)"), e))?;
    let mut i = sys::amdxdna_drm_get_bo_info {
        handle: c.handle,
        ..Default::default()
    };
    if let Err(e) = unsafe { sys::ioctl(fd, sys::DRM_IOCTL_AMDXDNA_GET_BO_INFO, &mut i) } {
        gem_close(fd, c.handle);
        return Err(Error::os("AMDXDNA_GET_BO_INFO", e));
    }
    Ok((c.handle, i.map_offset, i.xdna_addr))
}

fn map(fd: RawFd, offset: u64, len: usize) -> Result<*mut u8> {
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            offset as libc::off_t,
        )
    };
    if p == libc::MAP_FAILED {
        return Err(Error::os("mmap", io::Error::last_os_error()));
    }
    Ok(p.cast())
}

/// Map `len` bytes of the BO at `offset` at an address aligned to `align` (reserve, then MAP_FIXED over it).
fn map_aligned(fd: RawFd, offset: u64, len: usize, align: usize) -> Result<*mut u8> {
    let total = len + align;
    let r = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            total,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    if r == libc::MAP_FAILED {
        return Err(Error::os("mmap (reserve)", io::Error::last_os_error()));
    }
    let base = r as usize;
    let at = (base + align - 1) & !(align - 1);
    unsafe {
        if at > base {
            libc::munmap(r, at - base);
        }
        let tail = base + total - (at + len);
        if tail > 0 {
            libc::munmap((at + len) as *mut libc::c_void, tail);
        }
    }
    let p = unsafe {
        libc::mmap(
            at as *mut libc::c_void,
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            fd,
            offset as libc::off_t,
        )
    };
    if p == libc::MAP_FAILED {
        let e = io::Error::last_os_error();
        unsafe { libc::munmap(at as *mut libc::c_void, len) };
        return Err(Error::os("mmap (device heap)", e));
    }
    Ok(p.cast())
}

// ---------------------------------------------------------------------------------------------------------------
// Buffers

/// What a buffer is for; decides the BO type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoKind {
    /// Data buffer (`AMDXDNA_BO_SHARE`; XRT's `XRT_BO_FLAGS_HOST_ONLY`).
    Data,
    /// Inside the device heap (`AMDXDNA_BO_DEV`; XRT's `XCL_BO_FLAGS_CACHEABLE`): PDI and instruction stream.
    Dev,
    /// Command packet (`AMDXDNA_BO_CMD`).
    Cmd,
}

/// A buffer object with a host mapping. Zeroed (and, unless a command buffer, synced to the device) at allocation.
pub struct Bo {
    dev: Device,
    handle: u32,
    ptr: *mut u8,
    len: usize,
    map_len: usize, // 0 for DEV (inside the heap mapping)
    xdna_addr: u64,
}
unsafe impl Send for Bo {}

impl Bo {
    pub fn new(dev: &Device, len: usize, kind: BoKind) -> Result<Bo> {
        if len == 0 {
            return Err(Error::msg("zero-sized buffer"));
        }
        let fd = dev.fd();
        let ty = match kind {
            BoKind::Data => sys::AMDXDNA_BO_SHARE,
            BoKind::Dev => sys::AMDXDNA_BO_DEV,
            BoKind::Cmd => sys::AMDXDNA_BO_CMD,
        };
        let (handle, map_offset, xdna_addr) = create_bo(fd, len, ty)?;
        let (ptr, map_len) = if kind == BoKind::Dev {
            let heap = dev.0.heap.as_ref().ok_or_else(|| {
                gem_close(fd, handle);
                Error::msg("DEV buffer before the device heap")
            })?;
            let off = xdna_addr.wrapping_sub(heap.xdna_addr) as usize;
            if off + len > HEAP_SIZE {
                gem_close(fd, handle);
                return Err(Error::msg(format!(
                    "DEV buffer at {xdna_addr:#x} outside the heap at {:#x}",
                    heap.xdna_addr
                )));
            }
            (unsafe { heap.ptr.add(off) }, 0)
        } else {
            let ml = len.div_ceil(PAGE) * PAGE;
            match map(fd, map_offset, ml) {
                Ok(p) => (p, ml),
                Err(e) => {
                    gem_close(fd, handle);
                    return Err(e);
                }
            }
        };
        // XRT's buffer::paddr(): a BO without a device address (SHARE on 7.3) is reached by the NPU through the
        // process address space (SVA), so its address in a command packet is the host mapping.
        let xdna_addr = if xdna_addr == sys::AMDXDNA_INVALID_ADDR {
            ptr as u64
        } else {
            xdna_addr
        };
        let b = Bo {
            dev: dev.clone(),
            handle,
            ptr,
            len,
            map_len,
            xdna_addr,
        };
        unsafe { std::ptr::write_bytes(b.ptr, 0, len) };
        if kind != BoKind::Cmd {
            b.sync_to_device()?;
        }
        Ok(b)
    }

    pub fn handle(&self) -> u32 {
        self.handle
    }
    /// Device address, as written into command packets.
    pub fn xdna_addr(&self) -> u64 {
        self.xdna_addr
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    fn sync(&self, dir: u32, r: Range<usize>) -> Result<()> {
        assert!(r.start <= r.end && r.end <= self.len);
        let mut a = sys::amdxdna_drm_sync_bo {
            handle: self.handle,
            direction: dir,
            offset: r.start as u64,
            size: r.len() as u64,
        };
        unsafe { sys::ioctl(self.dev.fd(), sys::DRM_IOCTL_AMDXDNA_SYNC_BO, &mut a) }
            .map_err(|e| Error::os("AMDXDNA_SYNC_BO", e))
    }
    pub fn sync_to_device(&self) -> Result<()> {
        self.sync(sys::SYNC_DIRECT_TO_DEVICE, 0..self.len)
    }
    pub fn sync_from_device(&self) -> Result<()> {
        self.sync(sys::SYNC_DIRECT_FROM_DEVICE, 0..self.len)
    }
    /// Only bytes `r` (64-byte aligned ends, so no cache line is shared with bytes the other side writes).
    pub fn sync_range_to_device(&self, r: Range<usize>) -> Result<()> {
        self.sync(sys::SYNC_DIRECT_TO_DEVICE, r)
    }
    pub fn sync_range_from_device(&self, r: Range<usize>) -> Result<()> {
        self.sync(sys::SYNC_DIRECT_FROM_DEVICE, r)
    }
}

impl Drop for Bo {
    fn drop(&mut self) {
        if self.map_len != 0 {
            unsafe { libc::munmap(self.ptr.cast(), self.map_len) };
        }
        gem_close(self.dev.fd(), self.handle);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Hardware context

/// A hardware context with one CU configured from a PDI. Destroyed (with its syncobj) on drop.
pub struct HwCtx {
    dev: Device,
    handle: u32,
    syncobj: u32,
    _pdi: Option<Bo>,
}
unsafe impl Send for HwCtx {}

impl HwCtx {
    /// `CREATE_HWCTX` for `columns` × core rows tiles, then `CONFIG_HWCTX(CONFIG_CU)` with `pdi` in a DEV buffer.
    pub fn new(dev: &Device, pdi: &[u8], cu_func: u8, columns: u32, max_opc: u32) -> Result<HwCtx> {
        let mut pdi_bo = Bo::new(dev, pdi.len(), BoKind::Dev)?;
        pdi_bo.as_mut_slice().copy_from_slice(pdi);
        pdi_bo.sync_to_device()?;
        let mut ctx = HwCtx::partition(dev, columns, max_opc)?;
        ctx._pdi = Some(pdi_bo);
        let pdi_handle = ctx._pdi.as_ref().unwrap().handle;

        // struct amdxdna_hwctx_param_config_cu { u16 num_cus; u16 pad[3]; amdxdna_cu_config cu_configs[]; }
        let mut buf = [0u8; 8 + 8];
        buf[0..2].copy_from_slice(&1u16.to_le_bytes());
        buf[8..12].copy_from_slice(&pdi_handle.to_le_bytes());
        buf[12] = cu_func;
        let mut cfg = sys::amdxdna_drm_config_hwctx {
            handle: ctx.handle,
            param_type: sys::DRM_AMDXDNA_HWCTX_CONFIG_CU,
            param_val: buf.as_ptr() as u64,
            param_val_size: buf.len() as u32,
            pad: 0,
        };
        unsafe { sys::ioctl(dev.fd(), sys::DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &mut cfg) }
            .map_err(|e| Error::os("AMDXDNA_CONFIG_HWCTX(CONFIG_CU)", e))?;
        Ok(ctx)
    }

    /// `CREATE_HWCTX` for a partition of `columns` columns and no CU (what XRT does for a full ELF: the control
    /// code loads its PDIs itself).
    pub fn partition(dev: &Device, columns: u32, max_opc: u32) -> Result<HwCtx> {
        HwCtx::with_priority(dev, columns, max_opc, 0) // XRT sends a zeroed QoS for a default hw_context
    }

    /// [`HwCtx::partition`] with an `AMDXDNA_QOS_*_PRIORITY`.
    pub fn with_priority(dev: &Device, columns: u32, max_opc: u32, priority: u32) -> Result<HwCtx> {
        let qos = sys::amdxdna_qos_info {
            priority,
            ..Default::default()
        };
        let mut c = sys::amdxdna_drm_create_hwctx {
            qos_p: &qos as *const _ as u64,
            max_opc,
            num_tiles: columns * dev.core_rows(),
            ..Default::default()
        };
        unsafe { sys::ioctl(dev.fd(), sys::DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &mut c) }
            .map_err(|e| Error::os("AMDXDNA_CREATE_HWCTX", e))?;
        Ok(HwCtx {
            dev: dev.clone(),
            handle: c.handle,
            syncobj: c.syncobj_handle,
            _pdi: None,
        })
    }

    pub fn handle(&self) -> u32 {
        self.handle
    }

    /// Submit one command buffer; `args` are the handles of every BO the command uses (held by the driver for
    /// the job). Returns the sequence number to wait on.
    pub fn submit(&self, cmd: &Bo, args: &[u32]) -> Result<u64> {
        let mut e = sys::amdxdna_drm_exec_cmd {
            hwctx: self.handle,
            type_: sys::AMDXDNA_CMD_SUBMIT_EXEC_BUF,
            cmd_handles: cmd.handle as u64,
            args: args.as_ptr() as u64,
            cmd_count: 1,
            arg_count: args.len() as u32,
            ..Default::default()
        };
        unsafe { sys::ioctl(self.dev.fd(), sys::DRM_IOCTL_AMDXDNA_EXEC_CMD, &mut e) }
            .map_err(|e| Error::os("AMDXDNA_EXEC_CMD", e))?;
        Ok(e.seq)
    }

    /// Wait for `seq` on the context's syncobj. `Ok(false)` on timeout.
    pub fn wait(&self, seq: u64, timeout_ms: u32) -> Result<bool> {
        let mut now = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
        let abs = now.tv_sec * 1_000_000_000 + now.tv_nsec + timeout_ms as i64 * 1_000_000;
        let handle = self.syncobj;
        let point = seq;
        let mut w = sys::drm_syncobj_timeline_wait {
            handles: &handle as *const u32 as u64,
            points: &point as *const u64 as u64,
            timeout_nsec: abs,
            count_handles: 1,
            flags: sys::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
            ..Default::default()
        };
        match unsafe { sys::ioctl(self.dev.fd(), sys::DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &mut w) } {
            Ok(()) => Ok(true),
            Err(e) if e.raw_os_error() == Some(libc::ETIME) => Ok(false),
            Err(e) => Err(Error::os("SYNCOBJ_TIMELINE_WAIT", e)),
        }
    }
}

impl Drop for HwCtx {
    fn drop(&mut self) {
        let fd = self.dev.fd();
        if self.syncobj != 0 {
            let mut s = sys::drm_syncobj_destroy {
                handle: self.syncobj,
                pad: 0,
            };
            let _ = unsafe { sys::ioctl(fd, sys::DRM_IOCTL_SYNCOBJ_DESTROY, &mut s) };
        }
        let mut d = sys::amdxdna_drm_destroy_hwctx {
            handle: self.handle,
            pad: 0,
        };
        let _ = unsafe { sys::ioctl(fd, sys::DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, &mut d) };
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Design

/// The `ERT_START_CU` packet XRT builds for an mlir-aie DPU kernel without an ELF module: header, one CU mask,
/// the register map laid out by the kernel's argument offsets (`opcode` = 3, `instr`, `ninstr` in bytes, then
/// the data buffer addresses in `buf_args` order; unused buffer slots stay 0).
pub fn start_cu_packet(
    x: &Xclbin,
    buf_args: &[usize],
    instr_addr: u64,
    instr_len: usize,
    bufs: &[u64],
) -> Vec<u32> {
    let words = x.regmap_words();
    let mut regmap = vec![0u8; words * 4];
    let mut set = |a: &xclbin::Arg, v: u64| {
        regmap[a.offset..a.offset + a.size].copy_from_slice(&v.to_le_bytes()[..a.size.min(8)]);
    };
    for a in &x.args {
        match a.name.as_str() {
            "opcode" => set(a, 3),
            "instr" => set(a, instr_addr),
            "ninstr" => set(a, instr_len as u64),
            _ => {}
        }
    }
    for (&addr, &ai) in bufs.iter().zip(buf_args) {
        set(&x.args[ai], addr);
    }
    let count = 1 + words as u32; // one CU mask + register map
    let mut p = Vec::with_capacity(2 + words);
    p.push(ert::NEW | (count << 12) | (ert::START_CU << 23) | (ert::TYPE_CU << 28));
    p.push(1 << x.cu_index);
    p.extend(
        regmap
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c)),
    );
    p
}

/// The `ERT_START_NPU_PREEMPT_ELF` packet XRT builds for a group ELF with PDIs (`xrt_elf.cpp`
/// `get_ert_opcode`, `xrt_module.cpp` `fill_ert_aie_gen2_preempt_data`): header, CU mask, `ert_npu_preempt_data`
/// (instruction buffer address, no save/restore buffers, sizes, 0 properties), then the first register-map entry
/// (argument 0, 8 bytes). The driver ignores the CU and the arguments for this opcode.
pub fn npu_elf_packet(instr_addr: u64, instr_len: usize, arg0: u64) -> Vec<u32> {
    let mut p = Vec::with_capacity(14);
    let count = 1 + 10 + 2;
    p.push(ert::NEW | (count << 12) | (ert::START_NPU_PREEMPT_ELF << 23) | (ert::TYPE_CU << 28));
    p.push(1); // CU mask
    p.extend([instr_addr as u32, (instr_addr >> 32) as u32]); // instruction_buffer
    p.extend([0, 0, 0, 0]); // save_buffer, restore_buffer
    p.extend([instr_len as u32, 0, 0, 0]); // instruction_buffer_size, save/restore size, prop count
    p.extend([arg0 as u32, (arg0 >> 32) as u32]);
    p
}

/// Size of the command buffer (one page holds the header, a CU mask and any mlir-aie register map).
const CMD_BYTES: usize = 4096;

enum Pack {
    /// mlir-aie xclbin + instruction stream: `ERT_START_CU` with the kernel's register map.
    Xclbin {
        xclbin: Xclbin,
        /// Index into `xclbin.args` of each data buffer argument (bo0, bo1, …).
        buf_args: Vec<usize>,
    },
    /// AIE2P full ELF: patched control code, PDIs in DEV buffers, `ERT_START_NPU_PREEMPT_ELF`.
    Elf {
        elf: FullElf,
        pdis: Vec<Bo>,
        packets: Option<Bo>,
    },
}

/// A loaded design with its data buffers. Load once, dispatch many times.
///
/// - [`Design::xclbin_insts`]: mlir-aie's `MLIR_AIE` kernel: `opcode` = 3, `instr` = instruction buffer address,
///   `ninstr` = its size in bytes, then one address per data buffer in [`Design::add_buffer`] order.
/// - [`Design::full_elf`]: data buffer *i* is kernel argument *i* (patched into the control code).
pub struct Design {
    // Drop order: command buffers and data buffers, instruction buffers, PDIs (in `pack`), context, then the device.
    entries: Vec<Entry>,
    /// The entry dispatches run.
    at: usize,
    bufs: Vec<Bo>,
    ctx: HwCtx,
    dev: Device,
    last_state: u32,
}

/// One kernel of a design.
struct Entry {
    cmd: Bo,
    instr: Bo,
    pack: Pack,
    /// BO handles passed with each submission: instruction buffer + data buffers.
    arg_handles: Vec<u32>,
    dirty: bool,
}

impl Entry {
    fn new(dev: &Device, instr: Bo, pack: Pack) -> Result<Entry> {
        Ok(Entry {
            cmd: Bo::new(dev, CMD_BYTES, BoKind::Cmd)?,
            arg_handles: vec![instr.handle],
            instr,
            pack,
            dirty: true,
        })
    }

    /// PDIs and control code live in DEV buffers (XRT: XRT_BO_FLAGS_CACHEABLE, use pdi / instruction).
    fn elf(dev: &Device, elf: FullElf) -> Result<Entry> {
        let mut pdis = Vec::with_capacity(elf.pdis.len());
        for (_, bytes) in &elf.pdis {
            let mut b = Bo::new(dev, bytes.len(), BoKind::Dev)?;
            b.as_mut_slice().copy_from_slice(bytes);
            b.sync_to_device()?;
            pdis.push(b);
        }
        let packets = match &elf.packets[..] {
            [] => None,
            p => {
                let mut b = Bo::new(dev, p.len(), BoKind::Data)?;
                b.as_mut_slice().copy_from_slice(p);
                b.sync_to_device()?;
                Some(b)
            }
        };
        let instr = Bo::new(dev, elf.ctrl.len(), BoKind::Dev)?;
        let handle = packets.as_ref().map(|b| b.handle);
        let mut e = Entry::new(dev, instr, Pack::Elf { elf, pdis, packets })?;
        e.arg_handles.extend(handle);
        Ok(e)
    }
}

impl Design {
    /// Open the NPU and load an mlir-aie xclbin + instruction stream (`insts.bin`). `kernel` is usually
    /// `MLIR_AIE`.
    pub fn xclbin_insts(xclbin: &Path, insts: &Path, kernel: &str) -> Result<Design> {
        let raw =
            std::fs::read(xclbin).map_err(|e| Error::msg(format!("{}: {e}", xclbin.display())))?;
        let x = Xclbin::parse(&raw, Some(kernel))
            .map_err(|e| Error::msg(format!("{}: {e}", xclbin.display())))?;
        let ins =
            std::fs::read(insts).map_err(|e| Error::msg(format!("{}: {e}", insts.display())))?;
        if ins.is_empty() || ins.len() % 4 != 0 {
            return Err(Error::msg(format!(
                "{}: not a word stream ({} bytes)",
                insts.display(),
                ins.len()
            )));
        }
        Design::load(Device::shared()?, x, &ins)
    }

    /// Open the NPU and load an AIE2P full ELF (`aiecc --get-full-elf`); `kernel` is `"<device>:<sequence>"`,
    /// e.g. `main:run`.
    pub fn full_elf(elf: &Path, kernel: &str) -> Result<Design> {
        Design::load_elf(Device::shared()?, FullElf::read(elf, kernel)?)
    }

    /// Load a parsed xclbin and instruction stream on `dev` (which must have its heap, as [`Device::shared`] gives,
    /// or not be shared yet: the heap is made here).
    pub fn load(mut dev: Device, x: Xclbin, insts: &[u8]) -> Result<Design> {
        for want in ["opcode", "instr", "ninstr"] {
            if !x.args.iter().any(|a| a.name == want) {
                return Err(Error::msg(format!(
                    "kernel {} has no `{want}` argument",
                    x.kernel
                )));
            }
        }
        if x.regmap_words() + 2 > CMD_BYTES / 4 || x.regmap_words() + 1 > 0x7ff {
            return Err(Error::msg("kernel register map too large"));
        }
        dev.ensure_heap()?;
        let ctx = HwCtx::new(&dev, &x.pdi, x.functional, x.column_width, x.ops_per_cycle)?;
        let mut instr = Bo::new(&dev, insts.len(), BoKind::Dev)?;
        instr.as_mut_slice().copy_from_slice(insts);
        instr.sync_to_device()?;
        let buf_args = x
            .args
            .iter()
            .enumerate()
            .filter(|(_, a)| a.is_buffer && a.name != "instr")
            .map(|(i, _)| i)
            .collect();
        let pack = Pack::Xclbin {
            xclbin: x,
            buf_args,
        };
        let entry = Entry::new(&dev, instr, pack)?;
        Ok(Design::finish(dev, ctx, vec![entry]))
    }

    /// Load a parsed full ELF on `dev` (with its heap, or not shared yet).
    pub fn load_elf(mut dev: Device, elf: FullElf) -> Result<Design> {
        dev.ensure_heap()?;
        let ctx = HwCtx::partition(&dev, elf.partition_columns, 0)?;
        let entry = Entry::elf(&dev, elf)?;
        Ok(Design::finish(dev, ctx, vec![entry]))
    }

    /// Several kernels of a full ELF in one context, on the same data buffers; [`Design::select`] says which the next
    /// dispatches run. `priority` is an `AMDXDNA_QOS_*_PRIORITY`, 0 for the default.
    pub fn full_elf_entries(elf: &Path, kernels: &[&str], priority: u32) -> Result<Design> {
        let raw = std::fs::read(elf).map_err(|e| Error::msg(format!("{}: {e}", elf.display())))?;
        let mut parsed = Vec::with_capacity(kernels.len());
        for k in kernels {
            parsed.push(
                FullElf::parse(&raw, k)
                    .map_err(|e| Error::msg(format!("{}: {e}", elf.display())))?,
            );
        }
        let columns = parsed
            .first()
            .ok_or_else(|| Error::msg("no kernel given"))?
            .partition_columns;
        let mut dev = Device::shared()?;
        dev.ensure_heap()?;
        let ctx = HwCtx::with_priority(&dev, columns, 0, priority)?;
        let entries = parsed
            .into_iter()
            .map(|e| Entry::elf(&dev, e))
            .collect::<Result<_>>()?;
        Ok(Design::finish(dev, ctx, entries))
    }

    /// The kernel the next dispatches run (an index into the ones given to [`Design::full_elf_entries`]).
    pub fn select(&mut self, entry: usize) {
        assert!(entry < self.entries.len());
        self.at = entry;
    }

    fn finish(dev: Device, ctx: HwCtx, entries: Vec<Entry>) -> Design {
        Design {
            entries,
            at: 0,
            bufs: Vec::new(),
            ctx,
            dev,
            last_state: 0,
        }
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    /// Add the next data buffer (argument order). Returns its index.
    pub fn add_buffer(&mut self, len: usize) -> Result<usize> {
        if let Pack::Xclbin { xclbin, buf_args } = &self.entries[0].pack
            && self.bufs.len() == buf_args.len()
        {
            return Err(Error::msg(format!(
                "kernel {} takes {} data buffers",
                xclbin.kernel,
                buf_args.len()
            )));
        }
        let b = Bo::new(&self.dev, len, BoKind::Data)?;
        for e in &mut self.entries {
            e.arg_handles.push(b.handle);
            e.dirty = true;
        }
        self.bufs.push(b);
        Ok(self.bufs.len() - 1)
    }
    pub fn buffer(&self, i: usize) -> &[u8] {
        self.bufs[i].as_slice()
    }
    pub fn buffer_mut(&mut self, i: usize) -> &mut [u8] {
        self.bufs[i].as_mut_slice()
    }

    /// The command packet words as they will be submitted (header with state NEW).
    pub fn packet(&self) -> Vec<u32> {
        let bufs: Vec<u64> = self.bufs.iter().map(|b| b.xdna_addr).collect();
        let e = &self.entries[self.at];
        match &e.pack {
            Pack::Xclbin { xclbin, buf_args } => {
                start_cu_packet(xclbin, buf_args, e.instr.xdna_addr, e.instr.len, &bufs)
            }
            Pack::Elf { .. } => npu_elf_packet(
                e.instr.xdna_addr,
                e.instr.len,
                bufs.first().copied().unwrap_or(0),
            ),
        }
    }

    /// Full ELF: copy the control code, patch PDI and buffer addresses (as XRT's `symbol_patcher`), sync it.
    fn patch_ctrl(&mut self) -> Result<()> {
        let e = &mut self.entries[self.at];
        let Pack::Elf { elf, pdis, packets } = &e.pack else {
            return Ok(());
        };
        let addrs: Vec<u64> = self.bufs.iter().map(|b| b.xdna_addr).collect();
        let code = e.instr.as_mut_slice();
        code.copy_from_slice(&elf.ctrl);
        let shim48 = |code: &mut [u8], offset: usize, a: u64| {
            if offset + 12 > code.len() || !offset.is_multiple_of(4) {
                return Err(Error::msg("ELF patch past the control code"));
            }
            let w = &mut code[offset..offset + 12];
            let mut bd = [0, 4, 8].map(|i| u32::from_le_bytes(w[i..i + 4].try_into().unwrap()));
            elf::patch_shim48(&mut bd, a);
            for (c, v) in w.chunks_mut(4).zip(bd) {
                c.copy_from_slice(&v.to_le_bytes());
            }
            Ok(())
        };
        for p in &elf.patches {
            match *p {
                elf::Patch::Pdi { offset, pdi } => {
                    if offset + 8 > code.len() {
                        return Err(Error::msg("ELF patch past the control code"));
                    }
                    let a = pdis[pdi].xdna_addr;
                    code[offset..offset + 4].copy_from_slice(&(a as u32).to_le_bytes());
                    code[offset + 4..offset + 8].copy_from_slice(&((a >> 32) as u32).to_le_bytes());
                }
                elf::Patch::Arg {
                    offset,
                    arg,
                    addend,
                } => {
                    let Some(&a) = addrs.get(arg) else {
                        continue; // argument not given: left as is (XRT leaves an unset argument unpatched)
                    };
                    shim48(code, offset, a.wrapping_add(addend as u64))?;
                }
                elf::Patch::Packets { offset, addend } => {
                    let Some(b) = packets else {
                        return Err(Error::msg("ELF: control packets used, none given"));
                    };
                    shim48(code, offset, b.xdna_addr.wrapping_add(addend as u64))?;
                }
            }
        }
        e.instr.sync_to_device()
    }

    fn prepare(&mut self) -> Result<()> {
        if !self.entries[self.at].dirty {
            return Ok(());
        }
        self.patch_ctrl()?;
        let p = self.packet();
        let e = &mut self.entries[self.at];
        let dst = e.cmd.as_mut_slice();
        dst.fill(0);
        for (i, w) in p.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        e.dirty = false;
        Ok(())
    }

    /// ERT state of the last finished dispatch.
    pub fn last_state(&self) -> u32 {
        self.last_state
    }

    /// Sync the buffers in `to_device` (bit i = buffer i), dispatch, wait, sync the buffers in `from_device` back.
    pub fn dispatch(&mut self, to_device: u64, from_device: u64, timeout_ms: u32) -> Result<()> {
        for (i, b) in self.bufs.iter().enumerate() {
            if to_device >> i & 1 == 1 {
                b.sync_to_device()?;
            }
        }
        self.exec(timeout_ms)?;
        for (i, b) in self.bufs.iter().enumerate() {
            if from_device >> i & 1 == 1 {
                b.sync_from_device()?;
            }
        }
        Ok(())
    }

    /// [`Self::dispatch`] with only parts of the buffers synced: (buffer, bytes).
    pub fn dispatch_ranges(
        &mut self,
        to_device: &[(usize, Range<usize>)],
        from_device: &[(usize, Range<usize>)],
        timeout_ms: u32,
    ) -> Result<()> {
        for (i, r) in to_device {
            self.bufs[*i].sync_range_to_device(r.clone())?;
        }
        self.exec(timeout_ms)?;
        for (i, r) in from_device {
            self.bufs[*i].sync_range_from_device(r.clone())?;
        }
        Ok(())
    }

    /// Submit and wait.
    fn exec(&mut self, timeout_ms: u32) -> Result<()> {
        self.prepare()?;
        // Reset the state field: the driver wrote the last state into the header.
        let e = &self.entries[self.at];
        let hdr = e.cmd.ptr as *mut u32;
        unsafe {
            let h = hdr.read_volatile();
            hdr.write_volatile((h & !0xf) | ert::NEW);
        }
        let seq = self.ctx.submit(&e.cmd, &e.arg_handles)?;
        if !self.ctx.wait(seq, timeout_ms)? {
            return Err(Error::msg(format!(
                "dispatch timed out after {timeout_ms} ms"
            )));
        }
        let state = unsafe { hdr.read_volatile() } & 0xf;
        self.last_state = state;
        if state != ert::COMPLETED {
            return Err(Error::msg(format!(
                "dispatch ended in ERT state {state} ({})",
                ert::state_name(state)
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_matches_xrt_layout() {
        // The MLIR_AIE kernel of an mlir-aie xclbin (offsets from its EMBEDDED_METADATA).
        let arg = |name: &str, offset, size, is_buffer| xclbin::Arg {
            name: name.into(),
            offset,
            size,
            is_buffer,
        };
        let mut args = vec![
            arg("opcode", 0x00, 8, false),
            arg("instr", 0x08, 8, true),
            arg("ninstr", 0x10, 4, false),
        ];
        for i in 0..5 {
            args.push(arg(&format!("bo{i}"), 0x14 + 8 * i, 8, true));
        }
        let x = Xclbin {
            kernel: "MLIR_AIE".into(),
            dpu_kernel_id: 0x901,
            functional: 0,
            cu_index: 0,
            args,
            pdi: vec![],
            column_width: 7,
            ops_per_cycle: 2048,
        };
        let p = start_cu_packet(
            &x,
            &[3, 4, 5, 6, 7],
            0x0400_1000,
            3160,
            &[0x7f00_1122_3344, 0x7f00_5566_7788],
        );
        assert_eq!(p.len(), 2 + 15);
        assert_eq!(p[0], 0x3001_0001); // type ERT_CU, opcode START_CU, count 16, state NEW
        assert_eq!(p[1], 1);
        assert_eq!(&p[2..4], &[3, 0]); // opcode
        assert_eq!(&p[4..6], &[0x0400_1000, 0]); // instr
        assert_eq!(p[6], 3160); // ninstr, bytes
        assert_eq!(&p[7..9], &[0x1122_3344, 0x7f00]); // bo0 at 0x14 (unaligned)
        assert_eq!(&p[9..11], &[0x5566_7788, 0x7f00]); // bo1 at 0x1c
        assert!(p[11..].iter().all(|&w| w == 0)); // bo2..bo4 unused
    }

    #[test]
    fn ioctl_numbers_match_the_73_header() {
        // Values computed by the C preprocessor from /usr/src/linux-cachyos/include/uapi/drm/{drm,amdxdna_accel}.h.
        assert_eq!(sys::DRM_IOCTL_AMDXDNA_CREATE_HWCTX, 0xc038_6440);
        assert_eq!(sys::DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, 0xc008_6441);
        assert_eq!(sys::DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, 0xc018_6442);
        assert_eq!(sys::DRM_IOCTL_AMDXDNA_CREATE_BO, 0xc020_6443);
        assert_eq!(sys::DRM_IOCTL_AMDXDNA_GET_BO_INFO, 0xc030_6444);
        assert_eq!(sys::DRM_IOCTL_AMDXDNA_SYNC_BO, 0xc018_6445);
        assert_eq!(sys::DRM_IOCTL_AMDXDNA_EXEC_CMD, 0xc038_6446);
        assert_eq!(sys::DRM_IOCTL_AMDXDNA_GET_INFO, 0xc010_6447);
        assert_eq!(sys::DRM_IOCTL_AMDXDNA_GET_ARRAY, 0xc018_644a);
        assert_eq!(sys::DRM_IOCTL_GEM_CLOSE, 0x4008_6409);
        assert_eq!(sys::DRM_IOCTL_SYNCOBJ_DESTROY, 0xc008_64c0);
        assert_eq!(sys::DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, 0xc030_64ca);
        assert_eq!(sys::DRM_IOCTL_VERSION, 0xc040_6400);
    }
}
