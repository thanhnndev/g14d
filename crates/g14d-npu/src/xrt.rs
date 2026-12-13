//! Safe wrapper over `shim/xrt_shim.cpp`: the only way g14d talks to XRT.
//!
//! Low level: [`Npu`] (device + hardware context + kernel), [`Bo`] (buffer, zeroed and synced at allocation),
//! [`Run`] (one dispatch with explicit arguments). Higher level: [`Design`], which knows the argument conventions of
//! the three ways a design is packaged, so consumers only deal with their data buffers.
use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt;
use std::path::Path;

#[repr(C)]
struct RawNpu {
    _p: [u8; 0],
}
#[repr(C)]
struct RawBo {
    _p: [u8; 0],
}
#[repr(C)]
struct RawRun {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn g14_npu_last_error() -> *const c_char;
    fn g14_npu_open_xclbin_elf(
        xclbin: *const c_char,
        elf: *const c_char,
        kernel: *const c_char,
    ) -> *mut RawNpu;
    fn g14_npu_open_xclbin(xclbin: *const c_char, kernel: *const c_char) -> *mut RawNpu;
    fn g14_npu_open_full_elf(elf: *const c_char, kernel: *const c_char) -> *mut RawNpu;
    fn g14_npu_close(h: *mut RawNpu);
    fn g14_bo_new(h: *mut RawNpu, size: usize, kind: i32) -> *mut RawBo;
    fn g14_bo_map(b: *mut RawBo) -> *mut c_void;
    fn g14_bo_sync(b: *mut RawBo, to_device: i32) -> i32;
    fn g14_bo_free(b: *mut RawBo);
    fn g14_run_new(h: *mut RawNpu) -> *mut RawRun;
    fn g14_run_set_u32(r: *mut RawRun, idx: i32, v: u32) -> i32;
    fn g14_run_set_u64(r: *mut RawRun, idx: i32, v: u64) -> i32;
    fn g14_run_set_bo(r: *mut RawRun, idx: i32, b: *mut RawBo) -> i32;
    fn g14_run_exec(r: *mut RawRun, timeout_ms: u32) -> i32;
    fn g14_run_free(r: *mut RawRun);
}

/// Error from XRT (the C++ exception text) or from this wrapper.
#[derive(Debug, Clone)]
pub struct Error(pub String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

fn last() -> Error {
    Error(
        unsafe { CStr::from_ptr(g14_npu_last_error()) }
            .to_string_lossy()
            .into_owned(),
    )
}
fn cstr(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error(format!("NUL in {s:?}")))
}
fn cpath(p: &Path) -> Result<CString> {
    cstr(
        p.to_str()
            .ok_or_else(|| Error(format!("non-UTF-8 path {}", p.display())))?,
    )
}
fn ok(rc: i32) -> Result<()> {
    if rc == 0 { Ok(()) } else { Err(last()) }
}

/// ERT command state returned by XRT when a dispatch completed.
pub const COMPLETED: i32 = 4;

/// Device 0 with a hardware context and one kernel.
///
/// Drop every [`Run`] and [`Bo`] made from an `Npu` before the `Npu` itself (the mic branch saw failures otherwise);
/// [`Design`] does this for you.
pub struct Npu(*mut RawNpu);
// XRT objects may be used from another thread as long as one thread uses them at a time; a worker owns its Npu.
unsafe impl Send for Npu {}

/// What a buffer is for; decides flags and memory group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoKind {
    /// Data buffer of an mlir-aie design (xclbin + insts or full ELF).
    Data = 0,
    /// Instruction stream of an mlir-aie xclbin design.
    Instructions = 1,
    /// Buffer for the XRT recipe flow (xclbin + control ELF).
    Ext = 2,
}

impl Npu {
    /// XRT recipe flow: xclbin + control-code ELF (e.g. AMD's `validate.xclbin` + `nop.elf`, kernel `DPU`).
    pub fn open_xclbin_elf(xclbin: &Path, elf: &Path, kernel: &str) -> Result<Npu> {
        let h = unsafe {
            g14_npu_open_xclbin_elf(
                cpath(xclbin)?.as_ptr(),
                cpath(elf)?.as_ptr(),
                cstr(kernel)?.as_ptr(),
            )
        };
        if h.is_null() { Err(last()) } else { Ok(Npu(h)) }
    }
    /// mlir-aie `--get-xclbin --get-npu-insts` flow (kernel usually `MLIR_AIE`).
    pub fn open_xclbin(xclbin: &Path, kernel: &str) -> Result<Npu> {
        let h = unsafe { g14_npu_open_xclbin(cpath(xclbin)?.as_ptr(), cstr(kernel)?.as_ptr()) };
        if h.is_null() { Err(last()) } else { Ok(Npu(h)) }
    }
    /// mlir-aie `--get-full-elf` flow; kernel is `"<device>:<runtime_sequence>"`.
    pub fn open_full_elf(elf: &Path, kernel: &str) -> Result<Npu> {
        let h = unsafe { g14_npu_open_full_elf(cpath(elf)?.as_ptr(), cstr(kernel)?.as_ptr()) };
        if h.is_null() { Err(last()) } else { Ok(Npu(h)) }
    }
    /// A zeroed buffer, already synced to the device.
    pub fn bo(&self, len: usize, kind: BoKind) -> Result<Bo> {
        let raw = unsafe { g14_bo_new(self.0, len, kind as i32) };
        if raw.is_null() {
            return Err(last());
        }
        let ptr = unsafe { g14_bo_map(raw) } as *mut u8;
        if ptr.is_null() {
            unsafe { g14_bo_free(raw) };
            return Err(last());
        }
        Ok(Bo { raw, ptr, len })
    }
    pub fn run(&self) -> Result<Run> {
        let r = unsafe { g14_run_new(self.0) };
        if r.is_null() { Err(last()) } else { Ok(Run(r)) }
    }
}
impl Drop for Npu {
    fn drop(&mut self) {
        unsafe { g14_npu_close(self.0) }
    }
}

/// A device buffer with a persistent host mapping.
pub struct Bo {
    raw: *mut RawBo,
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for Bo {}

impl Bo {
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
    pub fn sync_to_device(&self) -> Result<()> {
        ok(unsafe { g14_bo_sync(self.raw, 1) })
    }
    pub fn sync_from_device(&self) -> Result<()> {
        ok(unsafe { g14_bo_sync(self.raw, 0) })
    }
}
impl Drop for Bo {
    fn drop(&mut self) {
        unsafe { g14_bo_free(self.raw) }
    }
}

/// One dispatch; arguments stay set between `exec` calls, so a run can be reused.
pub struct Run(*mut RawRun);
unsafe impl Send for Run {}

impl Run {
    pub fn set_u32(&self, idx: i32, v: u32) -> Result<()> {
        ok(unsafe { g14_run_set_u32(self.0, idx, v) })
    }
    pub fn set_u64(&self, idx: i32, v: u64) -> Result<()> {
        ok(unsafe { g14_run_set_u64(self.0, idx, v) })
    }
    pub fn set_bo(&self, idx: i32, b: &Bo) -> Result<()> {
        ok(unsafe { g14_run_set_bo(self.0, idx, b.raw) })
    }
    /// Start and wait. Errors on an XRT exception, a timeout, or any state other than completed.
    pub fn exec(&self, timeout_ms: u32) -> Result<()> {
        match unsafe { g14_run_exec(self.0, timeout_ms) } {
            COMPLETED => Ok(()),
            s if s < 0 => Err(last()),
            0 => Err(Error(format!("dispatch timed out after {timeout_ms} ms"))),
            s => Err(Error(format!("dispatch ended in ERT state {s}"))),
        }
    }
}
impl Drop for Run {
    fn drop(&mut self) {
        unsafe { g14_run_free(self.0) }
    }
}

/// How a design is packaged; decides the run-argument convention.
enum Packaging {
    /// args: (opcode 3, instruction bo, instruction size in BYTES, data 0, data 1, ...)
    XclbinInsts { instr: Bo },
    /// args: (data 0, data 1, ...)
    FullElf,
    /// args: (opcode 3, 0, 0, data 0, data 1, ...) — XRT recipe flow as AMD's validate archive uses it.
    XclbinElf,
}

/// A loaded design with its data buffers. Load once (tens of ms), dispatch many times (tens of µs).
pub struct Design {
    // Fields drop in declaration order: run, buffers and the instruction buffer must go before the device.
    run: Option<Run>,
    bufs: Vec<Bo>,
    pack: Packaging,
    npu: Npu,
}

impl Design {
    /// mlir-aie xclbin + instruction stream file (`insts.bin`).
    pub fn xclbin_insts(xclbin: &Path, insts: &Path, kernel: &str) -> Result<Design> {
        let npu = Npu::open_xclbin(xclbin, kernel)?;
        let raw = std::fs::read(insts).map_err(|e| Error(format!("{}: {e}", insts.display())))?;
        if raw.is_empty() || raw.len() % 4 != 0 {
            return Err(Error(format!(
                "{}: not a word stream ({} bytes)",
                insts.display(),
                raw.len()
            )));
        }
        let mut instr = npu.bo(raw.len(), BoKind::Instructions)?;
        instr.as_mut_slice().copy_from_slice(&raw);
        instr.sync_to_device()?;
        Ok(Design {
            npu,
            pack: Packaging::XclbinInsts { instr },
            bufs: Vec::new(),
            run: None,
        })
    }
    /// mlir-aie full ELF; kernel is `"<device>:<runtime_sequence>"`.
    pub fn full_elf(elf: &Path, kernel: &str) -> Result<Design> {
        Ok(Design {
            npu: Npu::open_full_elf(elf, kernel)?,
            pack: Packaging::FullElf,
            bufs: Vec::new(),
            run: None,
        })
    }
    /// XRT recipe flow (xclbin + control ELF).
    pub fn xclbin_elf(xclbin: &Path, elf: &Path, kernel: &str) -> Result<Design> {
        Ok(Design {
            npu: Npu::open_xclbin_elf(xclbin, elf, kernel)?,
            pack: Packaging::XclbinElf,
            bufs: Vec::new(),
            run: None,
        })
    }

    /// Add the next data buffer (argument order). Returns its index.
    pub fn add_buffer(&mut self, len: usize) -> Result<usize> {
        let kind = match self.pack {
            Packaging::XclbinElf => BoKind::Ext,
            _ => BoKind::Data,
        };
        self.bufs.push(self.npu.bo(len, kind)?);
        self.run = None;
        Ok(self.bufs.len() - 1)
    }
    pub fn buffer(&self, i: usize) -> &[u8] {
        self.bufs[i].as_slice()
    }
    pub fn buffer_mut(&mut self, i: usize) -> &mut [u8] {
        self.bufs[i].as_mut_slice()
    }

    fn prepare(&mut self) -> Result<()> {
        if self.run.is_some() {
            return Ok(());
        }
        let r = self.npu.run()?;
        let first = match &self.pack {
            Packaging::XclbinInsts { instr } => {
                r.set_u32(0, 3)?;
                r.set_bo(1, instr)?;
                r.set_u32(2, instr.len() as u32)?;
                3
            }
            Packaging::FullElf => 0,
            Packaging::XclbinElf => {
                r.set_u32(0, 3)?;
                r.set_u32(1, 0)?;
                r.set_u32(2, 0)?;
                3
            }
        };
        for (i, b) in self.bufs.iter().enumerate() {
            r.set_bo(first + i as i32, b)?;
        }
        self.run = Some(r);
        Ok(())
    }

    /// Sync the buffers in `to_device` (bit i = buffer i), dispatch, wait, sync the buffers in `from_device` back.
    pub fn dispatch(&mut self, to_device: u64, from_device: u64, timeout_ms: u32) -> Result<()> {
        self.prepare()?;
        for (i, b) in self.bufs.iter().enumerate() {
            if to_device >> i & 1 == 1 {
                b.sync_to_device()?;
            }
        }
        self.run.as_ref().unwrap().exec(timeout_ms)?;
        for (i, b) in self.bufs.iter().enumerate() {
            if from_device >> i & 1 == 1 {
                b.sync_from_device()?;
            }
        }
        Ok(())
    }
}
