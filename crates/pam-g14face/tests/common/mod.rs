//! Shared test harness: a fake g14d-faced on a temp Unix socket, and real Linux-PAM (`pam_start_confdir`) loading
//! the built `libpam_g14face.so` from a temp confdir. No root, nothing outside the temp dir.
#![allow(dead_code, non_camel_case_types)]

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::io::{Read, Write};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use pam_g14face::{ConvFn, PAM_TEXT_INFO, pam_conv, pam_handle_t, pam_message, pam_response};

pub const PAM_PROMPT_ECHO_OFF: c_int = 1;
pub const PAM_RHOST: c_int = 4;

#[link(name = "pam")]
unsafe extern "C" {
    fn pam_start_confdir(
        service: *const c_char,
        user: *const c_char,
        conv: *const pam_conv,
        confdir: *const c_char,
        pamh: *mut *mut pam_handle_t,
    ) -> c_int;
    fn pam_authenticate(pamh: *mut pam_handle_t, flags: c_int) -> c_int;
    fn pam_set_item(pamh: *mut pam_handle_t, item_type: c_int, item: *const c_void) -> c_int;
    fn pam_end(pamh: *mut pam_handle_t, status: c_int) -> c_int;
}

/// A fresh temp dir with `pam.d/` inside, removed on drop.
pub struct Scratch {
    pub dir: PathBuf,
}

impl Scratch {
    pub fn new() -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        // Short path: sockaddr_un holds 108 bytes.
        let dir = std::env::temp_dir().join(format!(
            "g14face-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("pam.d")).unwrap();
        Scratch { dir }
    }

    /// Write `pam.d/<service>`; `MODULE` in `lines` becomes the absolute module path.
    pub fn service(&self, service: &str, lines: &str) {
        let text = lines.replace("MODULE", module().to_str().unwrap());
        std::fs::write(self.dir.join("pam.d").join(service), text).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// target/<profile>/libpam_g14face.so: the nearest ancestor dir of the test binary that holds it (deps/ or
/// build/<pkg>/<hash>/out/, depending on the cargo layout).
pub fn module() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    // `cargo test` builds the cdylib but does not always copy it up to target/<profile>/; then take the newest one
    // under target/<profile>/build/pam-g14face/*/out/.
    let newest_built = |d: &std::path::Path| -> Option<PathBuf> {
        std::fs::read_dir(d.join("build/pam-g14face"))
            .ok()?
            .flatten()
            .map(|e| e.path().join("out/libpam_g14face.so"))
            .filter(|p| p.exists())
            .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
    };
    exe.ancestors()
        .skip(1)
        .find_map(|d| {
            Some(d.join("libpam_g14face.so"))
                .filter(|p| p.exists())
                .or_else(|| newest_built(d))
        })
        .unwrap_or_else(|| panic!("libpam_g14face.so not found above {}", exe.display()))
}

/// What the fake service does after reading the request.
pub enum Script {
    /// Write these bytes, then close.
    Reply(&'static [u8]),
    /// Never answer; hold the connection open this long.
    Silence(Duration),
}

/// A fake g14d-faced: one connection at most. `join()` gives the request line, or `None` if nobody connected
/// within `wait`.
pub struct FakeService {
    handle: JoinHandle<Option<String>>,
}

impl FakeService {
    pub fn start(sock: &Path, script: Script, wait: Duration) -> Self {
        let listener = UnixListener::bind(sock).unwrap();
        listener.set_nonblocking(true).unwrap();
        let handle = std::thread::spawn(move || {
            let end = Instant::now() + wait;
            let mut s = loop {
                match listener.accept() {
                    Ok((s, _)) => break s,
                    Err(_) if Instant::now() < end => std::thread::sleep(Duration::from_millis(5)),
                    Err(_) => return None,
                }
            };
            s.set_nonblocking(false).unwrap();
            let mut req = Vec::new();
            let mut b = [0u8; 1];
            while s.read(&mut b).unwrap_or(0) == 1 {
                req.push(b[0]);
                if b[0] == b'\n' {
                    break;
                }
            }
            match script {
                Script::Reply(bytes) => {
                    let _ = s.write_all(bytes);
                }
                Script::Silence(d) => std::thread::sleep(d),
            }
            Some(String::from_utf8_lossy(&req).into_owned())
        });
        FakeService { handle }
    }

    pub fn join(self) -> Option<String> {
        self.handle.join().unwrap()
    }
}

#[derive(Default)]
pub struct Conv {
    pub infos: Vec<String>,
    pub prompts: usize,
}

unsafe extern "C" fn conv_fn(
    num_msg: c_int,
    msg: *mut *const pam_message,
    resp: *mut *mut pam_response,
    appdata: *mut c_void,
) -> c_int {
    // SAFETY: Linux-PAM passes an array of num_msg message pointers; appdata is our &RefCell<Conv>.
    unsafe {
        let conv = &*(appdata as *const RefCell<Conv>);
        let n = num_msg as usize;
        let out = libc::calloc(n, std::mem::size_of::<pam_response>()) as *mut pam_response;
        for i in 0..n {
            let m = &**msg.add(i);
            let text = CStr::from_ptr(m.msg).to_string_lossy().into_owned();
            if m.msg_style == PAM_TEXT_INFO {
                conv.borrow_mut().infos.push(text);
            } else if m.msg_style == PAM_PROMPT_ECHO_OFF {
                conv.borrow_mut().prompts += 1;
                (*out.add(i)).resp = libc::strdup(c"PROMPTED".as_ptr());
            }
        }
        *resp = out;
        0
    }
}

pub struct Run {
    pub code: c_int,
    pub conv: Conv,
    pub elapsed: Duration,
}

/// pam_start_confdir(service, user) → [PAM_RHOST] → pam_authenticate(flags) → pam_end.
pub fn authenticate(
    scratch: &Scratch,
    service: &str,
    user: &str,
    rhost: Option<&str>,
    flags: c_int,
) -> Run {
    let conv = RefCell::new(Conv::default());
    let pc = pam_conv {
        conv: Some(conv_fn as ConvFn),
        appdata_ptr: &conv as *const _ as *mut c_void,
    };
    let service = CString::new(service).unwrap();
    let user = CString::new(user).unwrap();
    let confdir = CString::new(scratch.dir.join("pam.d").to_str().unwrap()).unwrap();
    let mut pamh: *mut pam_handle_t = std::ptr::null_mut();
    // SAFETY: valid C strings and conv that outlive the handle (pam_end below).
    unsafe {
        assert_eq!(
            pam_start_confdir(
                service.as_ptr(),
                user.as_ptr(),
                &pc,
                confdir.as_ptr(),
                &mut pamh
            ),
            0
        );
        if let Some(h) = rhost {
            let h = CString::new(h).unwrap();
            assert_eq!(
                pam_set_item(pamh, PAM_RHOST, h.as_ptr() as *const c_void),
                0
            );
        }
        let t = Instant::now();
        let code = pam_authenticate(pamh, flags);
        let elapsed = t.elapsed();
        pam_end(pamh, code);
        Run {
            code,
            conv: conv.into_inner(),
            elapsed,
        }
    }
}
