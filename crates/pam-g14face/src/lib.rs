//! `pam_g14face.so`: the PAM side of g14d face unlock.
//!
//! The module has no ML and opens no camera. It sends one request to `g14d-faced` over a Unix socket and maps the
//! reply to a PAM code (protocol v1, docs/face-unlock.md §4):
//!
//! | reply | PAM |
//! |---|---|
//! | `MATCH <score> <model_id>` | `PAM_SUCCESS` |
//! | `NOMATCH <score>`, `UNAVAIL`, malformed, closed, timeout, no service | `PAM_AUTHINFO_UNAVAIL` |
//!
//! Never `PAM_AUTH_ERR`: a face miss must not fail a `required` line or look like a wrong password, so the
//! password prompt that follows runs at once and `pam_faillock` (which only counts after `pam_unix`) sees nothing.
//!
//! Build: `cargo build --release -p pam-g14face` gives `target/release/libpam_g14face.so`; install it as
//! `/usr/lib/security/pam_g14face.so` (root 0755). The PAM lines are the user's to add (see the GUI / docs).
//!
//! Module arguments:
//! - `off`: return `PAM_AUTHINFO_UNAVAIL` at once.
//! - `timeout_ms=N`: what the service may spend (default 2500); the module waits N + 500 ms at most (3 s with the default).
//! - `socket_dir=DIR`: use `DIR/{root,user}.sock` instead of `/run/g14d-face` (tests).
//! - `quiet`: show no `INFO` text (for greeters that answer the first message with the typed password).
//! - `keyring`: no face; as root, fetch the user's sealed login keyring password from the service and set it as
//!   `PAM_AUTHTOK` for `pam_gnome_keyring.so` on the next line. Always returns `PAM_IGNORE`. Put it after the face
//!   and password lines of the greeter's stack, so a face login and a password login both unlock the keyring.
//!
//! The env `G14FACE_SOCKET_DIR` also overrides the directory, but only when the process does not run as root and is
//! not setuid/setgid (`secure_getenv`), so a user cannot point `sudo` at a fake service. With the default
//! directory the module also checks with `SO_PEERCRED` that the listener is uid 0.
//!
//! Panics never cross the FFI boundary (`catch_unwind` → `PAM_AUTHINFO_UNAVAIL`). Note the workspace release
//! profile has `panic = "abort"`, under which a panic aborts the host process instead; the code avoids panicking
//! paths, and the `pam` profile in the workspace Cargo.toml builds the module with unwinding.

#![allow(non_camel_case_types)]

pub mod proto;

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

use proto::{Verdict, connect, exchange, field, request};

// ---- Linux-PAM FFI (security/_pam_types.h, pam_modules.h, pam_appl.h) ----

pub const PAM_SUCCESS: c_int = 0;
pub const PAM_AUTH_ERR: c_int = 7;
pub const PAM_AUTHINFO_UNAVAIL: c_int = 9;
pub const PAM_IGNORE: c_int = 25;

pub const PAM_SERVICE: c_int = 1;
pub const PAM_USER: c_int = 2;
pub const PAM_RHOST: c_int = 4;
pub const PAM_CONV: c_int = 5;
pub const PAM_AUTHTOK: c_int = 6;

pub const PAM_SILENT: c_int = 0x8000;
pub const PAM_TEXT_INFO: c_int = 4;

#[repr(C)]
pub struct pam_handle_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct pam_message {
    pub msg_style: c_int,
    pub msg: *const c_char,
}

#[repr(C)]
pub struct pam_response {
    pub resp: *mut c_char,
    pub resp_retcode: c_int,
}

pub type ConvFn = unsafe extern "C" fn(
    num_msg: c_int,
    msg: *mut *const pam_message,
    resp: *mut *mut pam_response,
    appdata_ptr: *mut c_void,
) -> c_int;

#[repr(C)]
pub struct pam_conv {
    pub conv: Option<ConvFn>,
    pub appdata_ptr: *mut c_void,
}

#[link(name = "pam")]
unsafe extern "C" {
    fn pam_get_item(pamh: *const pam_handle_t, item_type: c_int, item: *mut *const c_void)
    -> c_int;
    fn pam_set_item(pamh: *mut pam_handle_t, item_type: c_int, item: *const c_void) -> c_int;
    fn pam_getenv(pamh: *mut pam_handle_t, name: *const c_char) -> *const c_char;
}

unsafe extern "C" {
    // glibc; not in the libc crate for linux-gnu.
    fn secure_getenv(name: *const c_char) -> *mut c_char;
}

// ---- configuration ----

const DEFAULT_DIR: &str = "/run/g14d-face";
const DEFAULT_TIMEOUT_MS: u32 = 2500;
const MAX_TIMEOUT_MS: u32 = 30_000;

struct Args {
    off: bool,
    quiet: bool,
    keyring: bool,
    timeout_ms: u32,
    socket_dir: Option<PathBuf>,
}

/// # Safety
/// `argv` must hold `argc` valid C strings (as PAM passes them).
unsafe fn parse_args(argc: c_int, argv: *const *const c_char) -> Args {
    let mut a = Args {
        off: false,
        quiet: false,
        keyring: false,
        timeout_ms: DEFAULT_TIMEOUT_MS,
        socket_dir: None,
    };
    if argv.is_null() {
        return a;
    }
    for i in 0..argc.max(0) as usize {
        // SAFETY: per the contract above.
        let p = unsafe { *argv.add(i) };
        if p.is_null() {
            continue;
        }
        // SAFETY: a valid C string.
        let Ok(arg) = unsafe { CStr::from_ptr(p) }.to_str() else {
            continue;
        };
        if arg == "off" {
            a.off = true;
        } else if arg == "quiet" {
            a.quiet = true;
        } else if arg == "keyring" {
            a.keyring = true;
        } else if let Some(v) = arg.strip_prefix("timeout_ms=") {
            if let Ok(n) = v.parse::<u32>() {
                a.timeout_ms = n.clamp(1, MAX_TIMEOUT_MS);
            }
        } else if let Some(v) = arg.strip_prefix("socket_dir=")
            && !v.is_empty()
        {
            a.socket_dir = Some(PathBuf::from(v));
        }
    }
    a
}

/// A string item, or `None` when unset / not UTF-8.
unsafe fn get_str_item(pamh: *mut pam_handle_t, item: c_int) -> Option<String> {
    let mut p: *const c_void = std::ptr::null();
    // SAFETY: pamh comes from PAM; p is an out pointer.
    if unsafe { pam_get_item(pamh, item, &mut p) } != PAM_SUCCESS || p.is_null() {
        return None;
    }
    // SAFETY: string items are NUL-terminated C strings owned by PAM.
    unsafe { CStr::from_ptr(p as *const c_char) }
        .to_str()
        .ok()
        .map(str::to_owned)
}

fn env_set(pamh: *mut pam_handle_t, name: &CStr) -> bool {
    // SAFETY: valid handle and C string; the returned pointers are only checked for null / emptiness.
    unsafe {
        let p = pam_getenv(pamh, name.as_ptr());
        // Plain getenv: this only ever refuses, so a user-set value is harmless (secure_getenv hides it in sudo).
        let q = libc::getenv(name.as_ptr());
        (!p.is_null() && *p != 0) || (!q.is_null() && *q != 0)
    }
}

/// Best-effort PAM_TEXT_INFO through the application's conversation function.
fn text_info(pamh: *mut pam_handle_t, text: &str) {
    let Ok(text) = CString::new(text) else { return };
    let mut p: *const c_void = std::ptr::null();
    // SAFETY: pamh comes from PAM; PAM_CONV is a `struct pam_conv *` owned by PAM.
    unsafe {
        if pam_get_item(pamh, PAM_CONV, &mut p) != PAM_SUCCESS || p.is_null() {
            return;
        }
        let conv = &*(p as *const pam_conv);
        let Some(f) = conv.conv else { return };
        let msg = pam_message {
            msg_style: PAM_TEXT_INFO,
            msg: text.as_ptr(),
        };
        let mut msgp: *const pam_message = &msg;
        let mut resp: *mut pam_response = std::ptr::null_mut();
        let _ = f(1, &mut msgp, &mut resp, conv.appdata_ptr);
        if !resp.is_null() {
            // The application allocates the reply array with malloc; the module frees it.
            if !(*resp).resp.is_null() {
                libc::free((*resp).resp as *mut c_void);
            }
            libc::free(resp as *mut c_void);
        }
    }
}

fn authenticate(pamh: *mut pam_handle_t, flags: c_int, args: Args) -> c_int {
    let unavail = if args.keyring {
        PAM_IGNORE
    } else {
        PAM_AUTHINFO_UNAVAIL
    };
    if args.off {
        return unavail;
    }
    // SAFETY: pamh comes from PAM.
    if unsafe { get_str_item(pamh, PAM_RHOST) }.is_some_and(|h| !h.is_empty())
        || env_set(pamh, c"SSH_CONNECTION")
    {
        return unavail;
    }
    // SAFETY: as above.
    let service = unsafe { get_str_item(pamh, PAM_SERVICE) };
    let user = unsafe { get_str_item(pamh, PAM_USER) };
    let user = field(user.as_deref());
    if user == "-" {
        // Without a user name the service cannot pick a template: don't turn the camera on for nothing.
        return unavail;
    }
    let service = field(service.as_deref());

    // SAFETY: plain getters.
    let (euid, uid, gid, egid) = unsafe {
        (
            libc::geteuid(),
            libc::getuid(),
            libc::getgid(),
            libc::getegid(),
        )
    };
    let root = euid == 0;
    let env_dir = if !root && euid == uid && egid == gid {
        // SAFETY: a C string literal; the result is copied at once.
        unsafe {
            let p = secure_getenv(c"G14FACE_SOCKET_DIR".as_ptr());
            (!p.is_null() && *p != 0)
                .then(|| CStr::from_ptr(p).to_str().ok().map(PathBuf::from))
                .flatten()
        }
    } else {
        None
    };
    let overridden = args.socket_dir.is_some() || env_dir.is_some();
    let dir = args
        .socket_dir
        .or(env_dir)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_DIR));
    let path = dir.join(if root { "root.sock" } else { "user.sock" });

    let Some(stream) = connect(&path, !overridden) else {
        return unavail;
    };
    if args.keyring {
        if root
            && let Some(secret) =
                proto::fetch_secret(&stream, &proto::secret_request(service, user))
        {
            let mut buf = Vec::with_capacity(secret.as_bytes().len() + 1);
            buf.extend_from_slice(secret.as_bytes());
            buf.push(0);
            // SAFETY: buf is NUL-terminated with no inner NUL (checked when decoded); PAM copies it.
            unsafe { pam_set_item(pamh, PAM_AUTHTOK, buf.as_ptr() as *const c_void) };
            proto::wipe(&mut buf);
        }
        return PAM_IGNORE;
    }
    let silent = args.quiet || flags & PAM_SILENT != 0;
    let allow_secret = root && service == "greetd";
    let out = exchange(
        &stream,
        &request(service, user, args.timeout_ms),
        args.timeout_ms,
        allow_secret,
        &mut |text| {
            if !silent {
                text_info(pamh, text);
            }
        },
    );
    drop(stream);

    match out.verdict {
        Verdict::Match => {
            if let Some(secret) = out.secret {
                let mut buf = Vec::with_capacity(secret.as_bytes().len() + 1);
                buf.extend_from_slice(secret.as_bytes());
                buf.push(0);
                // SAFETY: buf is NUL-terminated with no inner NUL (checked when decoded); PAM copies it.
                unsafe { pam_set_item(pamh, PAM_AUTHTOK, buf.as_ptr() as *const c_void) };
                proto::wipe(&mut buf);
            }
            PAM_SUCCESS
        }
        // A face miss is not a failed password: never PAM_AUTH_ERR (docs/face-unlock.md, fallback).
        Verdict::NoMatch | Verdict::Unavail => PAM_AUTHINFO_UNAVAIL,
    }
}

// ---- entry points ----

/// # Safety
/// Called by libpam with a valid handle and argument vector.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pam_sm_authenticate(
    pamh: *mut pam_handle_t,
    flags: c_int,
    argc: c_int,
    argv: *const *const c_char,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if pamh.is_null() {
            return PAM_AUTHINFO_UNAVAIL;
        }
        // SAFETY: argv/argc come from PAM.
        let args = unsafe { parse_args(argc, argv) };
        authenticate(pamh, flags, args)
    }))
    .unwrap_or(PAM_AUTHINFO_UNAVAIL)
}

/// # Safety
/// Called by libpam.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pam_sm_setcred(
    _pamh: *mut pam_handle_t,
    _flags: c_int,
    _argc: c_int,
    _argv: *const *const c_char,
) -> c_int {
    PAM_SUCCESS
}

/// # Safety
/// Called by libpam. Face unlock says nothing about accounts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pam_sm_acct_mgmt(
    _pamh: *mut pam_handle_t,
    _flags: c_int,
    _argc: c_int,
    _argv: *const *const c_char,
) -> c_int {
    PAM_IGNORE
}
