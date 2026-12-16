//! A live preview for the GUI: a Unix socket (only this user can reach its directory) that sends the finished picture at
//! half size while a client is connected. The connection is what keeps the camera on, so a GUI that dies turns it off.
//!
//! Each picture: width and height (u32, little endian), then width · height RGBA pixels.

use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;

#[derive(Default)]
pub struct Preview {
    listener: Option<UnixListener>,
    client: Option<UnixStream>,
    /// The picture being sent, and how much of it is gone.
    out: Vec<u8>,
    sent: usize,
}

impl AsRawFd for Preview {
    /// −1 (ignored by poll) without a socket.
    fn as_raw_fd(&self) -> RawFd {
        self.listener.as_ref().map_or(-1, |l| l.as_raw_fd())
    }
}

impl Preview {
    pub fn new(path: Option<&Path>) -> io::Result<Preview> {
        let Some(path) = path else {
            return Ok(Preview::default());
        };
        let _ = std::fs::remove_file(path);
        let l = UnixListener::bind(path)?;
        l.set_nonblocking(true)?;
        Ok(Preview {
            listener: Some(l),
            ..Default::default()
        })
    }

    /// Take the waiting client; it replaces the one before.
    pub fn accept(&mut self) {
        if let Some(Ok((c, _))) = self.listener.as_ref().map(UnixListener::accept)
            && c.set_nonblocking(true).is_ok()
        {
            self.client = Some(c);
            self.out.clear();
            self.sent = 0;
        }
    }

    /// Is someone connected?
    pub fn watched(&mut self) -> bool {
        let Some(c) = &mut self.client else {
            return false;
        };
        // Clients send nothing: anything but "no data yet" is a closed connection.
        let mut b = [0u8; 16];
        let gone = match c.read(&mut b) {
            Ok(n) => n == 0,
            Err(e) => e.kind() != io::ErrorKind::WouldBlock,
        };
        if gone {
            self.client = None;
        }
        !gone
    }

    /// Send a limited-range 4:2:0 picture, or drop it while the client is still busy with the one before.
    pub fn show(&mut self, yuv: &[u8], (w, h): (usize, usize)) {
        let Some(c) = &mut self.client else { return };
        if self.sent == self.out.len() {
            self.out.clear();
            self.sent = 0;
            rgba(yuv, (w, h), &mut self.out);
        }
        while self.sent < self.out.len() {
            match c.write(&self.out[self.sent..]) {
                Ok(0) => break,
                Ok(n) => self.sent += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => {
                    if e.kind() != io::ErrorKind::WouldBlock {
                        self.client = None;
                    }
                    break;
                }
            }
        }
    }
}

/// Half size, with the header.
fn rgba(yuv: &[u8], (w, h): (usize, usize), out: &mut Vec<u8>) {
    let (w2, h2) = (w / 2, h / 2);
    out.extend((w2 as u32).to_le_bytes());
    out.extend((h2 as u32).to_le_bytes());
    let (y, uv) = yuv.split_at(w * h);
    let (u, v) = uv.split_at(w2 * h2);
    for r in 0..h2 {
        let (a, b) = (&y[2 * r * w..][..w], &y[(2 * r + 1) * w..][..w]);
        let (u, v) = (&u[r * w2..][..w2], &v[r * w2..][..w2]);
        for x in 0..w2 {
            let l = a[2 * x] as i32 + a[2 * x + 1] as i32 + b[2 * x] as i32 + b[2 * x + 1] as i32;
            // BT.601 limited range, 8 fraction bits.
            let l = (l - 64) * 298 / 4 + 128;
            let (u, v) = (u[x] as i32 - 128, v[x] as i32 - 128);
            let c = |x: i32| (x >> 8).clamp(0, 255) as u8;
            out.extend([
                c(l + 409 * v),
                c(l - 100 * u - 208 * v),
                c(l + 516 * u),
                255,
            ]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connects_sends_and_notices_the_end() {
        let path = std::env::temp_dir().join(format!("g14d-preview-{}", std::process::id()));
        let mut p = Preview::new(Some(&path)).unwrap();
        assert!(!p.watched());
        let mut c = UnixStream::connect(&path).unwrap();
        p.accept();
        assert!(p.watched());
        // White 4×2 picture.
        let mut yuv = vec![235u8; 8];
        yuv.extend([128; 4]);
        p.show(&yuv, (4, 2));
        let mut b = [0u8; 16];
        c.read_exact(&mut b).unwrap();
        assert_eq!(b[..8], [2, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(b[8..], [255; 8]);
        drop(c);
        assert!(!p.watched());
        std::fs::remove_file(&path).unwrap();
    }
}
