//! The IR camera through V4L2 (mmap streaming, raw ioctls over libc, no extra crates). GREY 640×400; the emitter
//! lights every other frame, so frames come as lit / dark pairs (docs/face-unlock.md §1).

use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const W: usize = 640;
pub const H: usize = 400;
/// A frame with a mean grey above this was taken with the emitter on.
pub const LIT_MEAN: u64 = 20;

const fn iowr(nr: u64, size: usize) -> u64 {
    (3 << 30) | ((size as u64) << 16) | ((b'V' as u64) << 8) | nr
}
const fn iow(nr: u64, size: usize) -> u64 {
    (1 << 30) | ((size as u64) << 16) | ((b'V' as u64) << 8) | nr
}

const BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
const MEMORY_MMAP: u32 = 1;
const PIX_GREY: u32 = u32::from_le_bytes(*b"GREY");
const FIELD_NONE: u32 = 1;

#[repr(C)]
#[derive(Default)]
struct PixFormat {
    width: u32,
    height: u32,
    pixelformat: u32,
    field: u32,
    bytesperline: u32,
    sizeimage: u32,
    colorspace: u32,
    priv_: u32,
    flags: u32,
    ycbcr_enc: u32,
    quantization: u32,
    xfer_func: u32,
}

#[repr(C)]
struct Format {
    type_: u32,
    _pad: u32,
    pix: PixFormat,
    _rest: [u8; 200 - 48],
}

#[repr(C)]
#[derive(Default)]
struct RequestBuffers {
    count: u32,
    type_: u32,
    memory: u32,
    capabilities: u32,
    flags: u8,
    reserved: [u8; 3],
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Buffer {
    index: u32,
    type_: u32,
    bytesused: u32,
    flags: u32,
    field: u32,
    _pad: u32,
    timestamp: [i64; 2],
    timecode: [u32; 4],
    sequence: u32,
    memory: u32,
    offset: u64, // union m: offset for MMAP
    length: u32,
    reserved2: u32,
    request_fd: u32,
    _pad2: u32,
}

const _: () = assert!(std::mem::size_of::<Format>() == 208);
const _: () = assert!(std::mem::size_of::<Buffer>() == 88);
const _: () = assert!(std::mem::size_of::<RequestBuffers>() == 20);

const VIDIOC_S_FMT: u64 = iowr(5, 208);
const VIDIOC_REQBUFS: u64 = iowr(8, 20);
const VIDIOC_QUERYBUF: u64 = iowr(9, 88);
const VIDIOC_QBUF: u64 = iowr(15, 88);
const VIDIOC_DQBUF: u64 = iowr(17, 88);
const VIDIOC_STREAMON: u64 = iow(18, 4);
const VIDIOC_STREAMOFF: u64 = iow(19, 4);

fn ioctl<T>(fd: i32, req: u64, arg: &mut T) -> io::Result<()> {
    loop {
        // SAFETY: `arg` is a #[repr(C)] struct of the size encoded in `req`.
        let r = unsafe { libc::ioctl(fd, req as _, arg as *mut T) };
        if r == 0 {
            return Ok(());
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
}

/// The IR camera's capture node: the `video4linux` device named "...IR camera" with index 0.
pub fn find() -> Option<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir("/sys/class/video4linux")
        .ok()?
        .flatten()
        .map(|e| e.path())
        .collect();
    v.sort();
    v.into_iter().find_map(|d| {
        let name = std::fs::read_to_string(d.join("name")).ok()?;
        let index = std::fs::read_to_string(d.join("index")).ok()?;
        let file = d.file_name()?;
        (name.contains("IR camera") && index.trim() == "0").then(|| Path::new("/dev").join(file))
    })
}

/// The laptop lid is closed (ACPI `/proc/acpi/button/lid/*/state` says `closed`): the camera then sees the
/// keyboard, so an attempt would only burn its timeout. No lid file means open.
pub fn lid_closed() -> bool {
    std::fs::read_dir("/proc/acpi/button/lid")
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            std::fs::read_to_string(e.path().join("state")).is_ok_and(|s| s.contains("closed"))
        })
}

struct Mapped {
    ptr: *mut libc::c_void,
    len: usize,
}

/// An open, streaming camera. Dropping it stops the stream and closes the device (the emitter goes off).
pub struct Camera {
    file: File,
    bufs: Vec<Mapped>,
}

// The mappings belong to this value only.
unsafe impl Send for Camera {}

impl Camera {
    pub fn open(path: &Path) -> io::Result<Camera> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;
        let fd = file.as_raw_fd();
        let mut f = Format {
            type_: BUF_TYPE_VIDEO_CAPTURE,
            _pad: 0,
            pix: PixFormat {
                width: W as u32,
                height: H as u32,
                pixelformat: PIX_GREY,
                field: FIELD_NONE,
                ..Default::default()
            },
            _rest: [0; 152],
        };
        ioctl(fd, VIDIOC_S_FMT, &mut f)?;
        if (f.pix.width, f.pix.height, f.pix.pixelformat) != (W as u32, H as u32, PIX_GREY)
            || f.pix.bytesperline != W as u32
        {
            return Err(io::Error::other(format!(
                "camera gives {}x{} format {:#x}, not GREY {W}x{H}",
                f.pix.width, f.pix.height, f.pix.pixelformat
            )));
        }
        let mut rb = RequestBuffers {
            count: 4,
            type_: BUF_TYPE_VIDEO_CAPTURE,
            memory: MEMORY_MMAP,
            ..Default::default()
        };
        ioctl(fd, VIDIOC_REQBUFS, &mut rb)?;
        let mut cam = Camera {
            file,
            bufs: Vec::new(),
        };
        for i in 0..rb.count {
            let mut b = Buffer {
                index: i,
                type_: BUF_TYPE_VIDEO_CAPTURE,
                memory: MEMORY_MMAP,
                ..Default::default()
            };
            ioctl(fd, VIDIOC_QUERYBUF, &mut b)?;
            // SAFETY: mapping the driver's buffer at the offset it gave, length it gave.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    b.length as usize,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    b.offset as libc::off_t,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            cam.bufs.push(Mapped {
                ptr,
                len: b.length as usize,
            });
            ioctl(fd, VIDIOC_QBUF, &mut b)?;
        }
        let mut t = BUF_TYPE_VIDEO_CAPTURE as i32;
        ioctl(fd, VIDIOC_STREAMON, &mut t)?;
        Ok(cam)
    }

    /// The next frame (W×H GREY) into `out`, waiting at most `timeout`. Returns the driver's sequence number.
    pub fn next(&mut self, out: &mut [u8], timeout: Duration) -> io::Result<u32> {
        let fd = self.file.as_raw_fd();
        let mut p = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid pollfd.
        let r = unsafe { libc::poll(&mut p, 1, timeout.as_millis().min(i32::MAX as u128) as i32) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        if r == 0 {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "no camera frame"));
        }
        let mut b = Buffer {
            type_: BUF_TYPE_VIDEO_CAPTURE,
            memory: MEMORY_MMAP,
            ..Default::default()
        };
        ioctl(fd, VIDIOC_DQBUF, &mut b)?;
        let m = &self.bufs[b.index as usize];
        let n = (b.bytesused as usize).min(m.len).min(out.len());
        // SAFETY: the dequeued buffer is ours until QBUF; n is within its mapping.
        out[..n].copy_from_slice(unsafe { std::slice::from_raw_parts(m.ptr as *const u8, n) });
        ioctl(fd, VIDIOC_QBUF, &mut b)?;
        if n != W * H {
            return Err(io::Error::other(format!("short frame: {n} bytes")));
        }
        Ok(b.sequence)
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        let mut t = BUF_TYPE_VIDEO_CAPTURE as i32;
        let _ = ioctl(self.file.as_raw_fd(), VIDIOC_STREAMOFF, &mut t);
        for m in &self.bufs {
            // SAFETY: unmapping our own mapping once.
            unsafe { libc::munmap(m.ptr, m.len) };
        }
    }
}

pub fn mean(f: &[u8]) -> u64 {
    f.iter().map(|&v| v as u64).sum::<u64>() / f.len().max(1) as u64
}

/// A lit frame and the dark frame next to it.
pub struct Pair {
    pub lit: Vec<u8>,
    pub dark: Vec<u8>,
}

/// Lit / dark pairs, in order, until `f` returns false or `deadline` passes. The first frames after opening are
/// darker (auto exposure); the caller decides whether to use them.
pub fn pairs(
    cam: &mut Camera,
    deadline: Instant,
    mut f: impl FnMut(&Pair) -> bool,
) -> io::Result<()> {
    let mut prev: Option<(Vec<u8>, bool)> = None;
    let mut buf = vec![0u8; W * H];
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(());
        }
        match cam.next(&mut buf, left) {
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::TimedOut => return Ok(()),
            Err(e) => return Err(e),
        }
        let lit = mean(&buf) > LIT_MEAN;
        match prev.take() {
            Some((p, plit)) if plit != lit => {
                let pair = if lit {
                    Pair {
                        lit: buf.clone(),
                        dark: p,
                    }
                } else {
                    Pair {
                        lit: p,
                        dark: buf.clone(),
                    }
                };
                if !f(&pair) {
                    return Ok(());
                }
            }
            _ => prev = Some((buf.clone(), lit)),
        }
    }
}
