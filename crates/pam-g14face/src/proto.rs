//! The client side of the g14d face socket protocol v1 (docs/face-unlock.md §4), without any PAM in it.

use std::io::{self, Read};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

/// Longest line either side sends, `\n` included.
pub const MAX_LINE: usize = 512;
/// The module waits this much longer than the `timeout_ms` it sends.
pub const GRACE: Duration = Duration::from_millis(500);

/// What the service decided, before it is turned into a PAM code.
#[derive(Debug, PartialEq, Eq)]
pub enum Verdict {
    /// `MATCH`: PAM_SUCCESS.
    Match,
    /// `NOMATCH`: a face was seen and rejected; still PAM_AUTHINFO_UNAVAIL (never PAM_AUTH_ERR).
    NoMatch,
    /// `UNAVAIL`, malformed reply, closed socket, timeout: PAM_AUTHINFO_UNAVAIL.
    Unavail,
}

/// Bytes zeroed when dropped (the keyring secret and the lines that carried it).
pub struct Secret(Vec<u8>);

impl Secret {
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for Secret {
    fn drop(&mut self) {
        wipe(&mut self.0);
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Secret({} bytes)", self.0.len())
    }
}

/// Zero a buffer in a way the optimiser keeps.
pub fn wipe(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned &mut u8.
        unsafe { std::ptr::write_volatile(b, 0) };
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

/// The result of one request.
#[derive(Debug)]
pub struct Outcome {
    pub verdict: Verdict,
    /// Only with `Verdict::Match`, and only when the caller allowed a secret.
    pub secret: Option<Secret>,
}

impl Outcome {
    fn unavail() -> Self {
        Outcome {
            verdict: Verdict::Unavail,
            secret: None,
        }
    }
}

/// A request field: printable ASCII/UTF-8 with no spaces or control characters, else `-`.
pub fn field(s: Option<&str>) -> &str {
    match s {
        Some(s)
            if !s.is_empty()
                && s.len() <= 128
                && s.chars().all(|c| !c.is_whitespace() && !c.is_control()) =>
        {
            s
        }
        _ => "-",
    }
}

/// `G14FACE1 AUTH <service> <user> <timeout_ms>\n`.
pub fn request(service: &str, user: &str, timeout_ms: u32) -> String {
    format!("G14FACE1 AUTH {service} {user} {timeout_ms}\n")
}

/// `G14FACE1 SECRET <service> <user>\n`: the user's sealed login keyring password (root.sock only).
pub fn secret_request(service: &str, user: &str) -> String {
    format!("G14FACE1 SECRET {service} {user}\n")
}

/// Send a `SECRET` request and read `SECRET <base64>`; `None` on `UNAVAIL`, anything else, or no answer in time.
pub fn fetch_secret(stream: &UnixStream, req: &str) -> Option<Secret> {
    let deadline = Instant::now() + Duration::from_millis(3000);
    if req.len() > MAX_LINE || send_all(stream, req.as_bytes(), deadline).is_err() {
        return None;
    }
    let mut lines = Lines {
        stream,
        buf: Vec::with_capacity(2 * MAX_LINE),
        deadline,
    };
    read_secret(&mut lines)
}

/// Connect to `path` without blocking on a full backlog; `None` when it is not there or refuses.
/// With `require_root_peer`, also `None` unless the listening process is uid 0 (`SO_PEERCRED`).
pub fn connect(path: &Path, require_root_peer: bool) -> Option<UnixStream> {
    use std::os::unix::ffi::OsStrExt;
    let bytes = path.as_os_str().as_bytes();
    // SAFETY: zeroed sockaddr_un is valid; the path is copied in with a bound check below.
    let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    if bytes.is_empty() || bytes.len() >= addr.sun_path.len() || bytes.contains(&0) {
        return None;
    }
    addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    for (d, s) in addr.sun_path.iter_mut().zip(bytes) {
        *d = *s as libc::c_char;
    }
    // SAFETY: plain syscalls on a fd we own; errors are checked.
    unsafe {
        let fd = libc::socket(
            libc::AF_UNIX,
            libc::SOCK_STREAM | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK,
            0,
        );
        if fd < 0 {
            return None;
        }
        let fd = OwnedFd::from_raw_fd(fd);
        let len = (std::mem::size_of::<libc::sa_family_t>() + bytes.len() + 1) as libc::socklen_t;
        // A Unix stream connect either completes at once or fails with EAGAIN (backlog full): no wait.
        if libc::connect(
            fd.as_raw_fd(),
            &addr as *const _ as *const libc::sockaddr,
            len,
        ) != 0
        {
            return None;
        }
        if require_root_peer {
            let mut cred: libc::ucred = std::mem::zeroed();
            let mut clen = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
            if libc::getsockopt(
                fd.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                &mut cred as *mut _ as *mut libc::c_void,
                &mut clen,
            ) != 0
                || cred.uid != 0
            {
                return None;
            }
        }
        let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFL);
        if flags < 0 || libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags & !libc::O_NONBLOCK) != 0 {
            return None;
        }
        Some(UnixStream::from(fd))
    }
}

/// Write all of `buf` with MSG_NOSIGNAL: a closed peer must not SIGPIPE the host process (sudo, greetd).
fn send_all(stream: &UnixStream, mut buf: &[u8], deadline: Instant) -> io::Result<()> {
    while !buf.is_empty() {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        stream.set_write_timeout(Some(left))?;
        // SAFETY: buf is a valid slice for its length.
        let n = unsafe {
            libc::send(
                stream.as_raw_fd(),
                buf.as_ptr() as *const libc::c_void,
                buf.len(),
                libc::MSG_NOSIGNAL,
            )
        };
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        buf = &buf[n as usize..];
    }
    Ok(())
}

/// Reads `\n`-terminated lines of at most MAX_LINE bytes before a deadline.
struct Lines<'a> {
    stream: &'a UnixStream,
    buf: Vec<u8>,
    deadline: Instant,
}

enum Line {
    Text(Vec<u8>),
    Eof,
    Bad,
}

impl Lines<'_> {
    fn next(&mut self) -> Line {
        loop {
            if let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
                if pos + 1 > MAX_LINE {
                    return Line::Bad;
                }
                let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
                line.pop();
                return Line::Text(line);
            }
            if self.buf.len() >= MAX_LINE {
                return Line::Bad;
            }
            let left = self.deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || self.stream.set_read_timeout(Some(left)).is_err() {
                return Line::Bad;
            }
            let mut chunk = [0u8; MAX_LINE];
            let mut s = self.stream;
            match s.read(&mut chunk) {
                Ok(0) => {
                    return if self.buf.is_empty() {
                        Line::Eof
                    } else {
                        Line::Bad
                    };
                }
                Ok(n) => self.buf.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => return Line::Bad, // timeout or reset
            }
            wipe(&mut chunk);
        }
    }
}

impl Drop for Lines<'_> {
    fn drop(&mut self) {
        let cap = self.buf.capacity();
        self.buf.resize(cap, 0);
        wipe(&mut self.buf);
    }
}

fn is_score(s: &str) -> bool {
    s.parse::<f64>().is_ok_and(|v| v.is_finite())
}

/// Send the request on `stream` and read the reply until the final line (and, when `allow_secret`, until the
/// service closes, for a `SECRET` after `MATCH`). `info` is called with every `INFO` text.
pub fn exchange(
    stream: &UnixStream,
    req: &str,
    timeout_ms: u32,
    allow_secret: bool,
    info: &mut dyn FnMut(&str),
) -> Outcome {
    let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms)) + GRACE;
    if req.len() > MAX_LINE || send_all(stream, req.as_bytes(), deadline).is_err() {
        return Outcome::unavail();
    }
    let mut lines = Lines {
        stream,
        buf: Vec::with_capacity(2 * MAX_LINE),
        deadline,
    };
    loop {
        let Line::Text(mut raw) = lines.next() else {
            return Outcome::unavail();
        };
        let out = match std::str::from_utf8(&raw) {
            Err(_) => Some(Outcome::unavail()),
            Ok(line) => {
                let (kw, rest) = line.split_once(' ').unwrap_or((line, ""));
                let args: Vec<&str> = rest.split(' ').filter(|a| !a.is_empty()).collect();
                match kw {
                    "INFO" => {
                        let text: String = rest.chars().filter(|c| !c.is_control()).collect();
                        if !text.trim().is_empty() {
                            info(&text);
                        }
                        None
                    }
                    "MATCH" if args.len() == 2 && is_score(args[0]) => Some(Outcome {
                        verdict: Verdict::Match,
                        secret: None,
                    }),
                    "NOMATCH" if args.len() == 1 && is_score(args[0]) => Some(Outcome {
                        verdict: Verdict::NoMatch,
                        secret: None,
                    }),
                    _ => Some(Outcome::unavail()), // UNAVAIL, unknown keyword, malformed
                }
            }
        };
        wipe(&mut raw);
        let Some(mut out) = out else { continue };
        if out.verdict == Verdict::Match && allow_secret {
            out.secret = read_secret(&mut lines);
        }
        return out;
    }
}

/// After MATCH on root.sock for greetd: an optional `SECRET <base64>`, then the close. Anything else (or nothing
/// before the deadline) leaves the match standing without a secret.
fn read_secret(lines: &mut Lines<'_>) -> Option<Secret> {
    let Line::Text(raw) = lines.next() else {
        return None;
    };
    let raw = Secret(raw);
    let b64 = raw.as_bytes().strip_prefix(b"SECRET ")?;
    let secret = base64_decode(b64)?;
    if secret.as_bytes().is_empty() || secret.as_bytes().contains(&0) {
        return None;
    }
    Some(secret)
}

/// Standard base64 (RFC 4648, `=` padding optional). `None` on any other byte.
pub fn base64_decode(input: &[u8]) -> Option<Secret> {
    fn val(c: u8) -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    }
    let mut end = input.len();
    while end > 0 && input[end - 1] == b'=' {
        end -= 1;
    }
    if input.len() - end > 2 || end % 4 == 1 {
        return None;
    }
    let mut out = Secret(Vec::with_capacity(end * 3 / 4));
    let mut acc: u32 = 0;
    let mut bits = 0;
    for &c in &input[..end] {
        acc = (acc << 6) | val(c)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.0.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn run(reply: &'static [u8], allow_secret: bool) -> (Outcome, Vec<String>, String) {
        let (a, mut b) = UnixStream::pair().unwrap();
        let t = std::thread::spawn(move || {
            let mut req = [0u8; 128];
            let n = b.read(&mut req).unwrap();
            b.write_all(reply).unwrap();
            String::from_utf8(req[..n].to_vec()).unwrap()
        });
        let mut infos = Vec::new();
        let out = exchange(
            &a,
            &request("sudo", "u", 100),
            100,
            allow_secret,
            &mut |s| infos.push(s.to_string()),
        );
        drop(a);
        (out, infos, t.join().unwrap())
    }

    #[test]
    fn replies() {
        let (o, _, req) = run(b"MATCH 0.71 m1\n", false);
        assert_eq!(req, "G14FACE1 AUTH sudo u 100\n");
        assert_eq!(o.verdict, Verdict::Match);
        assert_eq!(run(b"NOMATCH 0.12\n", false).0.verdict, Verdict::NoMatch);
        assert_eq!(
            run(b"UNAVAIL no camera\n", false).0.verdict,
            Verdict::Unavail
        );
        assert_eq!(run(b"MATCHED 1 2\n", false).0.verdict, Verdict::Unavail);
        assert_eq!(run(b"MATCH x m1\n", false).0.verdict, Verdict::Unavail);
        assert_eq!(run(b"MATCH 0.7 m1", false).0.verdict, Verdict::Unavail); // no newline
        assert_eq!(run(b"", false).0.verdict, Verdict::Unavail);
        let (o, infos, _) = run(
            b"INFO Looking for your face\x07\nINFO \nMATCH 0.8 m\n",
            false,
        );
        assert_eq!(o.verdict, Verdict::Match);
        assert_eq!(infos, ["Looking for your face"]);
    }

    #[test]
    fn secret_only_when_allowed() {
        let (o, _, _) = run(b"MATCH 0.8 m\nSECRET aHVudGVyMg==\n", true);
        assert_eq!(o.verdict, Verdict::Match);
        assert_eq!(o.secret.unwrap().as_bytes(), b"hunter2");
        let (o, _, _) = run(b"MATCH 0.8 m\nSECRET aHVudGVyMg==\n", false);
        assert!(o.secret.is_none());
        let (o, _, _) = run(b"MATCH 0.8 m\nSECRET !!\n", true);
        assert_eq!(o.verdict, Verdict::Match);
        assert!(o.secret.is_none());
        let (o, _, _) = run(b"MATCH 0.8 m\n", true);
        assert_eq!(o.verdict, Verdict::Match);
        assert!(o.secret.is_none());
    }

    #[test]
    fn long_line_is_unavail() {
        static LONG: [u8; 600] = [b'I'; 600];
        assert_eq!(run(&LONG, false).0.verdict, Verdict::Unavail);
    }

    #[test]
    fn b64() {
        assert_eq!(base64_decode(b"").unwrap().as_bytes(), b"");
        assert_eq!(base64_decode(b"Zm9vYmFy").unwrap().as_bytes(), b"foobar");
        assert_eq!(base64_decode(b"Zm9vYg").unwrap().as_bytes(), b"foob");
        assert_eq!(base64_decode(b"Zm9vYmE=").unwrap().as_bytes(), b"fooba");
        assert!(base64_decode(b"Zm9v*").is_none());
        assert!(base64_decode(b"Z").is_none());
    }

    #[test]
    fn fields() {
        assert_eq!(field(Some("sudo")), "sudo");
        assert_eq!(field(Some("a b")), "-");
        assert_eq!(field(Some("")), "-");
        assert_eq!(field(None), "-");
    }
}
