//! V4L2 over libc, two roles: [`Capture`] reads MJPG from the webcam, [`Loopback`] feeds the v4l2loopback device the
//! applications read, and tells when one of them starts or stops reading (no polling: the driver queues an event).

use std::ffi::CString;
use std::fs::File;
use std::io::{self, Read};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

const fn ioc(dir: u64, nr: u64, size: usize) -> u64 {
    (dir << 30) | ((size as u64) << 16) | ((b'V' as u64) << 8) | nr
}
const CAPTURE: u32 = 1;
const OUTPUT: u32 = 2;
const MMAP: u32 = 1;
const FIELD_NONE: u32 = 1;
const COLORSPACE_SRGB: u32 = 8;
pub const MJPG: u32 = u32::from_le_bytes(*b"MJPG");
/// Planar 4:2:0, Y then U then V.
pub const YU12: u32 = u32::from_le_bytes(*b"YU12");
/// v4l2loopback's private event: `count` is 1 while a reader streams (v4l2loopback.c, V4L2_EVENT_PRI_CLIENT_USAGE).
const EVENT_CLIENT_USAGE: u32 = 0x0800_0000 + 0x08E0_0000 + 1;
const SEND_INITIAL: u32 = 1;

#[repr(C)]
struct Format {
    type_: u32,
    _pad: u32,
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
    _rest: [u8; 152],
}

#[repr(C)]
#[derive(Default)]
struct Parm {
    type_: u32,
    capability: u32,
    mode: u32,
    numerator: u32,
    denominator: u32,
    _rest: [u32; 30],
    _rest2: [u32; 16],
}

#[repr(C)]
#[derive(Default)]
struct RequestBuffers {
    count: u32,
    type_: u32,
    memory: u32,
    capabilities: u32,
    flags: u32,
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
    offset: u64,
    length: u32,
    reserved2: u32,
    request_fd: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Default)]
struct Subscription {
    type_: u32,
    id: u32,
    flags: u32,
    reserved: [u32; 5],
}

#[repr(C)]
#[derive(Default)]
struct Event {
    type_: u32,
    _pad: u32,
    data: [u64; 8],
    pending: u32,
    sequence: u32,
    timestamp: [i64; 2],
    id: u32,
    reserved: [u32; 8],
    _pad2: u32,
}

const _: () = assert!(size_of::<Format>() == 208);
const _: () = assert!(size_of::<Parm>() == 204);
const _: () = assert!(size_of::<RequestBuffers>() == 20);
const _: () = assert!(size_of::<Buffer>() == 88);
const _: () = assert!(size_of::<Subscription>() == 32);
const _: () = assert!(size_of::<Event>() == 136);

const S_FMT: u64 = ioc(3, 5, 208);
const REQBUFS: u64 = ioc(3, 8, 20);
const QUERYBUF: u64 = ioc(3, 9, 88);
const QBUF: u64 = ioc(3, 15, 88);
const DQBUF: u64 = ioc(3, 17, 88);
const STREAMON: u64 = ioc(1, 18, 4);
const STREAMOFF: u64 = ioc(1, 19, 4);
const S_PARM: u64 = ioc(3, 22, 204);
const DQEVENT: u64 = ioc(2, 89, 136);
const SUBSCRIBE_EVENT: u64 = ioc(1, 90, 32);

fn ioctl<T>(fd: i32, req: u64, arg: &mut T, what: &str) -> io::Result<()> {
    loop {
        // SAFETY: `arg` is a #[repr(C)] value of the size encoded in `req`.
        if unsafe { libc::ioctl(fd, req as _, arg as *mut T) } == 0 {
            return Ok(());
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(io::Error::new(e.kind(), format!("{what}: {e}")));
        }
    }
}

/// Wait for `events` on `fd`; false on timeout. `None` waits for ever.
fn wait(fd: i32, events: i16, timeout: Option<Duration>) -> io::Result<bool> {
    let mut p = libc::pollfd {
        fd,
        events,
        revents: 0,
    };
    let ms = timeout.map_or(-1, |t| t.as_millis().min(i32::MAX as u128) as i32);
    // SAFETY: one valid pollfd.
    let r = unsafe { libc::poll(&mut p, 1, ms) };
    if r < 0 {
        let e = io::Error::last_os_error();
        if e.kind() == io::ErrorKind::Interrupted {
            return Ok(false);
        }
        return Err(e);
    }
    if r > 0 && p.revents & events == 0 {
        return Err(io::Error::other("the video device is gone"));
    }
    Ok(r > 0)
}

/// The capture node (index 0) of the `video4linux` device whose name `pick` accepts.
pub fn find(pick: impl Fn(&str) -> bool) -> Option<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir("/sys/class/video4linux")
        .ok()?
        .flatten()
        .map(|e| e.path())
        .collect();
    v.sort();
    v.into_iter().find_map(|d| {
        let read = |f: &str| std::fs::read_to_string(d.join(f)).ok();
        let ok = read("index")?.trim() == "0" && pick(read("name")?.trim());
        ok.then(|| Path::new("/dev").join(d.file_name().unwrap()))
    })
}

struct Mapped {
    ptr: *mut u8,
    len: usize,
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: unmapping our own mapping once.
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

/// An open device with a format set, its buffers mapped and the stream on.
struct Stream {
    // Unmapped before the file closes.
    bufs: Vec<Mapped>,
    file: File,
    type_: u32,
}

// SAFETY: the mappings belong to this value only.
unsafe impl Send for Stream {}

impl Stream {
    fn fd(&self) -> i32 {
        self.file.as_raw_fd()
    }

    fn open(path: &Path, type_: u32, want: (u32, u32, u32), fps: u32) -> io::Result<Stream> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;
        let fd = file.as_raw_fd();
        let (width, height, pixelformat) = want;
        // SAFETY: all-zero is a valid Format.
        let mut f: Format = unsafe { std::mem::zeroed() };
        f.type_ = type_;
        (f.width, f.height, f.pixelformat) = want;
        f.field = FIELD_NONE;
        if pixelformat == YU12 {
            f.bytesperline = width;
            f.sizeimage = width * height * 3 / 2;
            f.colorspace = COLORSPACE_SRGB;
        }
        ioctl(fd, S_FMT, &mut f, "set format")?;
        if (f.width, f.height, f.pixelformat) != want {
            return Err(io::Error::other(format!(
                "{} gives {}x{} format {:#x}",
                path.display(),
                f.width,
                f.height,
                f.pixelformat
            )));
        }
        let mut p = Parm {
            type_,
            numerator: 1,
            denominator: fps,
            ..Default::default()
        };
        ioctl(fd, S_PARM, &mut p, "set frame rate")?;
        let mut rb = RequestBuffers {
            count: 4,
            type_,
            memory: MMAP,
            ..Default::default()
        };
        ioctl(fd, REQBUFS, &mut rb, "request buffers")?;
        let mut s = Stream {
            bufs: Vec::new(),
            file,
            type_,
        };
        for index in 0..rb.count {
            let mut b = Buffer {
                index,
                type_,
                memory: MMAP,
                ..Default::default()
            };
            ioctl(fd, QUERYBUF, &mut b, "query buffer")?;
            let len = b.length as usize;
            // SAFETY: mapping the driver's buffer at the offset and length it gave.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    b.offset as libc::off_t,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            s.bufs.push(Mapped {
                ptr: ptr.cast(),
                len,
            });
            if type_ == CAPTURE {
                ioctl(fd, QBUF, &mut b, "queue buffer")?;
            }
        }
        ioctl(fd, STREAMON, &mut { type_ }, "start stream")?;
        Ok(s)
    }

    fn buffer(&self) -> Buffer {
        Buffer {
            type_: self.type_,
            memory: MMAP,
            ..Default::default()
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let _ = ioctl(self.fd(), STREAMOFF, &mut { self.type_ }, "stop stream");
    }
}

/// When a frame left the camera.
#[derive(Debug, Clone, Copy)]
pub struct Stamp {
    /// CLOCK_MONOTONIC, start or end of the exposure as the driver reports it.
    pub time: Duration,
    /// The driver's frame counter: a gap is a frame the camera dropped.
    pub sequence: u32,
}

/// CLOCK_MONOTONIC now, to compare with [`Stamp::time`].
pub fn now() -> Duration {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a valid timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    Duration::new(t.tv_sec as u64, t.tv_nsec as u32)
}

/// The webcam, streaming MJPG. Dropping it stops the stream and turns the camera off.
pub struct Capture(Stream);

impl Capture {
    pub fn open(path: &Path, w: usize, h: usize, fps: u32) -> io::Result<Capture> {
        Stream::open(path, CAPTURE, (w as u32, h as u32, MJPG), fps).map(Capture)
    }

    /// The newest frame's JPEG bytes into `out`; older frames waiting in the queue are dropped.
    pub fn next(&mut self, out: &mut Vec<u8>, timeout: Duration) -> io::Result<Stamp> {
        let s = &self.0;
        if !wait(s.fd(), libc::POLLIN, Some(timeout))? {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "no camera frame"));
        }
        let mut b = s.buffer();
        ioctl(s.fd(), DQBUF, &mut b, "dequeue frame")?;
        while wait(s.fd(), libc::POLLIN, Some(Duration::ZERO))? {
            ioctl(s.fd(), QBUF, &mut b, "queue buffer")?;
            b = s.buffer();
            ioctl(s.fd(), DQBUF, &mut b, "dequeue frame")?;
        }
        let m = &s.bufs[b.index as usize];
        out.clear();
        // SAFETY: the dequeued buffer is ours until QBUF, and the length is within its mapping.
        out.extend_from_slice(unsafe {
            std::slice::from_raw_parts(m.ptr, (b.bytesused as usize).min(m.len))
        });
        let stamp = Stamp {
            time: Duration::new(b.timestamp[0] as u64, b.timestamp[1] as u32 * 1000),
            sequence: b.sequence,
        };
        ioctl(s.fd(), QBUF, &mut b, "queue buffer")?;
        Ok(stamp)
    }
}

/// The writer's side of a v4l2loopback device, YU12. Holding it keeps the device announced as a camera.
pub struct Loopback {
    s: Stream,
    next: usize,
    size: usize,
}

impl AsRawFd for Loopback {
    /// POLLPRI: [`Loopback::reader`] has news.
    fn as_raw_fd(&self) -> i32 {
        self.s.fd()
    }
}

impl Loopback {
    pub fn open(path: &Path, w: usize, h: usize, fps: u32) -> io::Result<Loopback> {
        let s = Stream::open(path, OUTPUT, (w as u32, h as u32, YU12), fps)?;
        let mut sub = Subscription {
            type_: EVENT_CLIENT_USAGE,
            flags: SEND_INITIAL,
            ..Default::default()
        };
        ioctl(s.fd(), SUBSCRIBE_EVENT, &mut sub, "subscribe to readers")?;
        let mut l = Loopback {
            s,
            next: 0,
            size: w * h * 3 / 2,
        };
        l.blank()?;
        Ok(l)
    }

    /// Wait until a reader starts (`Some(true)`) or stops (`Some(false)`); `None` on timeout. With no timeout the
    /// process sleeps until the driver has something to say.
    pub fn reader(&self, timeout: Option<Duration>) -> io::Result<Option<bool>> {
        if !wait(self.s.fd(), libc::POLLPRI, timeout)? {
            return Ok(None);
        }
        let mut e = Event::default();
        loop {
            ioctl(self.s.fd(), DQEVENT, &mut e, "read event")?;
            if e.pending == 0 {
                break;
            }
        }
        Ok((e.type_ == EVENT_CLIENT_USAGE).then_some(e.data[0] as u32 != 0))
    }

    /// Fill the next buffer with `f` and show it.
    pub fn write(&mut self, f: impl FnOnce(&mut [u8])) -> io::Result<()> {
        let m = &self.s.bufs[self.next];
        if m.len < self.size {
            return Err(io::Error::other("loopback buffer too small"));
        }
        // SAFETY: our mapping; the driver does not write to it.
        f(unsafe { std::slice::from_raw_parts_mut(m.ptr, self.size) });
        let mut b = Buffer {
            index: self.next as u32,
            bytesused: self.size as u32,
            field: FIELD_NONE,
            ..self.s.buffer()
        };
        ioctl(self.s.fd(), QBUF, &mut b, "queue output frame")?;
        self.next = (self.next + 1) % self.s.bufs.len();
        Ok(())
    }

    /// Show one black frame, stamped now.
    pub fn black(&mut self) -> io::Result<()> {
        let luma = self.size * 2 / 3;
        self.write(|b| {
            b[..luma].fill(16);
            b[luma..].fill(128);
        })
    }

    /// Black in every buffer, so that the next reader never sees the last frames of the previous one.
    pub fn blank(&mut self) -> io::Result<()> {
        for _ in 0..self.s.bufs.len() {
            self.black()?;
        }
        Ok(())
    }
}

/// Tells when somebody opens a file. Readable after an open; no polling.
pub struct Opens(File);

impl AsRawFd for Opens {
    fn as_raw_fd(&self) -> i32 {
        self.0.as_raw_fd()
    }
}

impl Opens {
    pub fn new(path: &Path) -> io::Result<Opens> {
        // SAFETY: no preconditions; the descriptor is owned by the File from here on.
        let f = unsafe {
            let fd = libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC);
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            File::from_raw_fd(fd)
        };
        let path = CString::new(path.as_os_str().as_bytes())?;
        // SAFETY: a valid descriptor and a C string.
        if unsafe { libc::inotify_add_watch(f.as_raw_fd(), path.as_ptr(), libc::IN_OPEN) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Opens(f))
    }

    /// Forget the opens so far.
    pub fn clear(&mut self) {
        let mut b = [0u8; 4096];
        while self.0.read(&mut b).is_ok_and(|n| n > 0) {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opens_are_seen_once() {
        let path = std::env::temp_dir().join(format!("g14d-opens-{}", std::process::id()));
        std::fs::write(&path, "").unwrap();
        let mut o = Opens::new(&path).unwrap();
        let seen = |o: &Opens| wait(o.as_raw_fd(), libc::POLLIN, Some(Duration::ZERO)).unwrap();
        assert!(!seen(&o));
        let _ = File::open(&path).unwrap();
        assert!(seen(&o));
        o.clear();
        assert!(!seen(&o));
        std::fs::remove_file(path).unwrap();
    }
}
