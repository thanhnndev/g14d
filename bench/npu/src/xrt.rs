//! Safe-ish Rust wrapper over `shim/xrt_shim.cpp`.
use std::ffi::{CStr, CString, c_char, c_void};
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
    fn g14_npu_open(
        xclbin: *const c_char,
        elf: *const c_char,
        kernel: *const c_char,
    ) -> *mut RawNpu;
    fn g14_npu_open_xclbin(xclbin: *const c_char, kernel: *const c_char) -> *mut RawNpu;
    fn g14_npu_close(h: *mut RawNpu);
    fn g14_bo_new_group(h: *mut RawNpu, size: usize, arg_idx: i32, cacheable: i32) -> *mut RawBo;
    fn g14_bo_new(h: *mut RawNpu, size: usize) -> *mut RawBo;
    fn g14_bo_map(b: *mut RawBo) -> *mut c_void;
    fn g14_bo_sync(b: *mut RawBo, to_device: i32) -> i32;
    fn g14_bo_free(b: *mut RawBo);
    fn g14_run_new(h: *mut RawNpu) -> *mut RawRun;
    fn g14_run_set_u32(r: *mut RawRun, idx: i32, v: u32) -> i32;
    fn g14_run_set_bo(r: *mut RawRun, idx: i32, b: *mut RawBo) -> i32;
    fn g14_run_exec(r: *mut RawRun, timeout_ms: u32) -> i32;
    fn g14_run_free(r: *mut RawRun);
}

fn err() -> String {
    unsafe { CStr::from_ptr(g14_npu_last_error()) }
        .to_string_lossy()
        .into_owned()
}

pub struct Npu(*mut RawNpu);
pub struct Bo {
    raw: *mut RawBo,
    len: usize,
}
pub struct Run(*mut RawRun);

pub const COMPLETED: i32 = 4;

impl Npu {
    pub fn open(xclbin: &Path, elf: &Path, kernel: &str) -> Result<Npu, String> {
        let c = |p: &Path| CString::new(p.to_str().unwrap()).unwrap();
        let k = CString::new(kernel).unwrap();
        let h = unsafe { g14_npu_open(c(xclbin).as_ptr(), c(elf).as_ptr(), k.as_ptr()) };
        if h.is_null() { Err(err()) } else { Ok(Npu(h)) }
    }
    /// IRON / mlir-aie artifacts: xclbin + instruction sequence (see `run_insts`). Untested so far.
    #[allow(dead_code)]
    pub fn open_xclbin(xclbin: &Path, kernel: &str) -> Result<Npu, String> {
        let x = CString::new(xclbin.to_str().unwrap()).unwrap();
        let k = CString::new(kernel).unwrap();
        let h = unsafe { g14_npu_open_xclbin(x.as_ptr(), k.as_ptr()) };
        if h.is_null() { Err(err()) } else { Ok(Npu(h)) }
    }
    /// Buffer in the memory group of kernel argument `arg_idx` (IRON flow).
    #[allow(dead_code)]
    pub fn bo_group(&self, len: usize, arg_idx: i32, cacheable: bool) -> Result<Bo, String> {
        let raw = unsafe { g14_bo_new_group(self.0, len, arg_idx, cacheable as i32) };
        if raw.is_null() {
            Err(err())
        } else {
            Ok(Bo { raw, len })
        }
    }
    pub fn bo(&self, len: usize) -> Result<Bo, String> {
        let raw = unsafe { g14_bo_new(self.0, len) };
        if raw.is_null() {
            Err(err())
        } else {
            Ok(Bo { raw, len })
        }
    }
    pub fn run(&self) -> Result<Run, String> {
        let r = unsafe { g14_run_new(self.0) };
        if r.is_null() { Err(err()) } else { Ok(Run(r)) }
    }
}
impl Drop for Npu {
    fn drop(&mut self) {
        unsafe { g14_npu_close(self.0) }
    }
}

impl Bo {
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let p = unsafe { g14_bo_map(self.raw) } as *mut u8;
        assert!(!p.is_null(), "{}", err());
        unsafe { std::slice::from_raw_parts_mut(p, self.len) }
    }
    pub fn sync_to_device(&self) -> Result<(), String> {
        if unsafe { g14_bo_sync(self.raw, 1) } == 0 {
            Ok(())
        } else {
            Err(err())
        }
    }
    pub fn sync_from_device(&self) -> Result<(), String> {
        if unsafe { g14_bo_sync(self.raw, 0) } == 0 {
            Ok(())
        } else {
            Err(err())
        }
    }
}
impl Drop for Bo {
    fn drop(&mut self) {
        unsafe { g14_bo_free(self.raw) }
    }
}

impl Run {
    pub fn set_u32(&self, idx: i32, v: u32) -> Result<(), String> {
        if unsafe { g14_run_set_u32(self.0, idx, v) } == 0 {
            Ok(())
        } else {
            Err(err())
        }
    }
    pub fn set_bo(&self, idx: i32, b: &Bo) -> Result<(), String> {
        if unsafe { g14_run_set_bo(self.0, idx, b.raw) } == 0 {
            Ok(())
        } else {
            Err(err())
        }
    }
    /// Start and wait. Returns the ERT command state (4 = completed).
    pub fn exec(&self, timeout_ms: u32) -> Result<i32, String> {
        let s = unsafe { g14_run_exec(self.0, timeout_ms) };
        if s < 0 { Err(err()) } else { Ok(s) }
    }
}
impl Drop for Run {
    fn drop(&mut self) {
        unsafe { g14_run_free(self.0) }
    }
}
