//! A live preview for the GUI: a Unix socket (only this user can reach its directory) that sends the finished picture at
//! half size while a client is connected. The connection is what keeps the camera on, so a GUI that dies turns it off.
//!
//! Each picture: width and height (u32, little endian), then width · height RGBA pixels.

use std::io::{self, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::mpsc::{SyncSender, sync_channel};
use std::time::Duration;

/// A connected window. Pictures are written by a thread of their own: they are larger than a socket's buffer, and the
/// video must not wait.
struct Client {
    stream: UnixStream,
    pictures: SyncSender<Vec<u8>>,
}

#[derive(Default)]
pub struct Preview {
    listener: Option<UnixListener>,
    client: Option<Client>,
}

impl AsRawFd for Preview {
    /// −1 (ignored by poll) without a socket.
    fn as_raw_fd(&self) -> RawFd {
        self.listener.as_ref().map_or(-1, |l| l.as_raw_fd())
    }
}

impl Client {
    fn new(stream: UnixStream) -> io::Result<Client> {
        stream.set_nonblocking(false)?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        let mut out = stream.try_clone()?;
        let (pictures, waiting) = sync_channel::<Vec<u8>>(1);
        std::thread::Builder::new()
            .name("preview".into())
            .spawn(move || {
                for p in waiting {
                    if out.write_all(&p).is_err() {
                        let _ = out.shutdown(std::net::Shutdown::Both);
                        return;
                    }
                }
            })?;
        Ok(Client { stream, pictures })
    }

    /// Clients send nothing: anything but "no data yet" is a closed connection.
    fn gone(&self) -> bool {
        let mut b = 0u8;
        // SAFETY: one byte into a local.
        let n = unsafe {
            libc::recv(
                self.stream.as_raw_fd(),
                (&raw mut b).cast(),
                1,
                libc::MSG_DONTWAIT,
            )
        };
        n == 0 || n < 0 && io::Error::last_os_error().kind() != io::ErrorKind::WouldBlock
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
            client: None,
        })
    }

    /// Take the waiting client; it replaces the one before.
    pub fn accept(&mut self) {
        if let Some(Ok((c, _))) = self.listener.as_ref().map(UnixListener::accept)
            && let Ok(c) = Client::new(c)
        {
            self.client = Some(c);
        }
    }

    /// Is someone connected?
    pub fn watched(&mut self) -> bool {
        if self.client.as_ref().is_some_and(Client::gone) {
            self.client = None;
        }
        self.client.is_some()
    }

    /// Send a limited-range 4:2:0 picture, or drop it while the client is still busy with the ones before.
    pub fn show(&mut self, yuv: &[u8], size: (usize, usize)) {
        if let Some(c) = &self.client {
            let mut p = Vec::with_capacity(size.0 * size.1 + 8);
            rgba(yuv, size, &mut p);
            let _ = c.pictures.try_send(p);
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
    use std::io::Read;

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
