//! JPEG decoding to planar YUV through the system's libjpeg-turbo (`libturbojpeg`), no colour conversion.

use std::ffi::{CStr, c_char, c_int, c_uchar, c_ulong, c_void};

#[link(name = "turbojpeg")]
unsafe extern "C" {
    fn tjInitDecompress() -> *mut c_void;
    fn tjDestroy(h: *mut c_void) -> c_int;
    fn tjGetErrorStr2(h: *mut c_void) -> *mut c_char;
    fn tjDecompressHeader3(
        h: *mut c_void,
        buf: *const c_uchar,
        size: c_ulong,
        w: *mut c_int,
        ht: *mut c_int,
        subsamp: *mut c_int,
        colorspace: *mut c_int,
    ) -> c_int;
    fn tjDecompressToYUVPlanes(
        h: *mut c_void,
        buf: *const c_uchar,
        size: c_ulong,
        planes: *mut *mut c_uchar,
        w: c_int,
        strides: *mut c_int,
        ht: c_int,
        flags: c_int,
    ) -> c_int;
}

/// Full-range BT.601 planes (JPEG's own).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Yuv {
    pub w: usize,
    pub h: usize,
    /// Size of the chroma planes: w/2 × h (4:2:2) or w/2 × h/2 (4:2:0).
    pub cw: usize,
    pub ch: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

pub struct Decoder(*mut c_void);

// SAFETY: the handle is used by one thread at a time (&mut self).
unsafe impl Send for Decoder {}

impl Decoder {
    pub fn new() -> Result<Decoder, String> {
        // SAFETY: no preconditions.
        let h = unsafe { tjInitDecompress() };
        if h.is_null() {
            return Err("tjInitDecompress failed".into());
        }
        Ok(Decoder(h))
    }

    fn error(&self) -> String {
        // SAFETY: libjpeg-turbo returns a NUL-terminated string owned by the handle.
        unsafe { CStr::from_ptr(tjGetErrorStr2(self.0)) }
            .to_string_lossy()
            .into_owned()
    }

    /// Decode into `out`, reusing its planes. Damaged frames are an error.
    pub fn decode(&mut self, jpeg: &[u8], out: &mut Yuv) -> Result<(), String> {
        let (mut w, mut h, mut ss, mut cs) = (0, 0, 0, 0);
        // SAFETY: the pointers are valid for the call and the size is the slice's.
        let r = unsafe {
            tjDecompressHeader3(
                self.0,
                jpeg.as_ptr(),
                jpeg.len() as c_ulong,
                &mut w,
                &mut h,
                &mut ss,
                &mut cs,
            )
        };
        if r != 0 {
            return Err(self.error());
        }
        let (wu, hu) = (w as usize, h as usize);
        // TJSAMP_422 = 1, TJSAMP_420 = 2.
        let (cw, ch) = match ss {
            1 => (wu / 2, hu),
            2 => (wu / 2, hu / 2),
            s => return Err(format!("JPEG subsampling {s} is not supported")),
        };
        if wu == 0 || hu == 0 || wu % 16 != 0 || hu % 2 != 0 {
            return Err(format!("JPEG size {w}x{h}"));
        }
        (out.w, out.h, out.cw, out.ch) = (wu, hu, cw, ch);
        out.y.resize(wu * hu, 0);
        out.u.resize(cw * ch, 0);
        out.v.resize(cw * ch, 0);
        let mut planes = [out.y.as_mut_ptr(), out.u.as_mut_ptr(), out.v.as_mut_ptr()];
        let mut strides = [w, cw as c_int, cw as c_int];
        // SAFETY: three planes of the sizes libjpeg-turbo writes for this subsampling (w is a multiple of 16).
        let r = unsafe {
            tjDecompressToYUVPlanes(
                self.0,
                jpeg.as_ptr(),
                jpeg.len() as c_ulong,
                planes.as_mut_ptr(),
                w,
                strides.as_mut_ptr(),
                h,
                0,
            )
        };
        if r != 0 {
            return Err(self.error());
        }
        Ok(())
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: our handle, destroyed once.
        unsafe { tjDestroy(self.0) };
    }
}
