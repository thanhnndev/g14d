//! Run real Linux-PAM as the current user against a PAM module build and the installed g14d-faced, with a stack in a
//! temp confdir (nothing in /etc is read or changed):
//!
//! ```text
//! auth sufficient MODULE [ARGS]
//! auth required   pam_faillock.so preauth  dir=TMP
//! auth [success=1 default=bad] pam_permit.so|pam_deny.so      (the password, right or wrong: --wrong)
//! auth [default=die] pam_faillock.so authfail dir=TMP
//! auth optional   pam_permit.so
//! auth required   pam_faillock.so authsucc dir=TMP
//! ```
//!
//! Prints the PAM code, the time pam_authenticate took, the PAM_TEXT_INFO texts, and the faillock records in TMP.
//!
//! cargo run --release -p pam-g14face --example pam-try -- MODULE.so [--wrong] [--n N] [-- module args…]
#![allow(non_camel_case_types)]

use pam_g14face::{ConvFn, PAM_TEXT_INFO, pam_conv, pam_handle_t, pam_message, pam_response};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::time::Instant;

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
    fn pam_end(pamh: *mut pam_handle_t, status: c_int) -> c_int;
    fn pam_strerror(pamh: *mut pam_handle_t, errnum: c_int) -> *const c_char;
}

unsafe extern "C" fn conv_fn(
    n: c_int,
    msg: *mut *const pam_message,
    resp: *mut *mut pam_response,
    appdata: *mut c_void,
) -> c_int {
    // SAFETY: PAM passes n message pointers; appdata is our &RefCell<Vec<(Instant, String)>>.
    unsafe {
        let infos = &*(appdata as *const RefCell<Vec<(Instant, String)>>);
        let out =
            libc::calloc(n as usize, std::mem::size_of::<pam_response>()) as *mut pam_response;
        for i in 0..n as usize {
            let m = &**msg.add(i);
            let t = CStr::from_ptr(m.msg).to_string_lossy().into_owned();
            if m.msg_style == PAM_TEXT_INFO {
                infos.borrow_mut().push((Instant::now(), t));
            }
        }
        *resp = out;
        0
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let module = std::fs::canonicalize(a.first().expect("MODULE.so")).unwrap();
    let wrong = a.iter().any(|x| x == "--wrong");
    let n: u32 = a
        .iter()
        .position(|x| x == "--n")
        .and_then(|i| a.get(i + 1))
        .map_or(1, |v| v.parse().unwrap());
    let margs = a
        .iter()
        .position(|x| x == "--")
        .map_or(String::new(), |i| a[i + 1..].join(" "));
    // SAFETY: getpwuid on our own uid; the name is copied at once.
    let user = unsafe { CStr::from_ptr((*libc::getpwuid(libc::getuid())).pw_name) }
        .to_string_lossy()
        .into_owned();

    let dir = std::env::temp_dir().join(format!("pam-try-{}", std::process::id()));
    let fl = dir.join("faillock");
    std::fs::create_dir_all(dir.join("pam.d")).unwrap();
    std::fs::create_dir_all(&fl).unwrap();
    let pw = if wrong {
        "pam_deny.so"
    } else {
        "pam_permit.so"
    };
    std::fs::write(
        dir.join("pam.d/g14try"),
        format!(
            "auth sufficient {m} {margs}\n\
             auth required pam_faillock.so preauth dir={fl}\n\
             auth [success=1 default=bad] {pw}\n\
             auth [default=die] pam_faillock.so authfail dir={fl}\n\
             auth optional pam_permit.so\n\
             auth required pam_faillock.so authsucc dir={fl}\n",
            m = module.display(),
            fl = fl.display()
        ),
    )
    .unwrap();

    for i in 1..=n {
        let infos: RefCell<Vec<(Instant, String)>> = RefCell::new(Vec::new());
        let pc = pam_conv {
            conv: Some(conv_fn as ConvFn),
            appdata_ptr: &infos as *const _ as *mut c_void,
        };
        let (svc, usr) = (
            CString::new("g14try").unwrap(),
            CString::new(user.clone()).unwrap(),
        );
        let cd = CString::new(dir.join("pam.d").to_str().unwrap()).unwrap();
        let mut h: *mut pam_handle_t = std::ptr::null_mut();
        // SAFETY: valid strings and conv outliving the handle.
        unsafe {
            assert_eq!(
                pam_start_confdir(svc.as_ptr(), usr.as_ptr(), &pc, cd.as_ptr(), &mut h),
                0
            );
            let t = Instant::now();
            let code = pam_authenticate(h, 0);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let err = CStr::from_ptr(pam_strerror(h, code))
                .to_string_lossy()
                .into_owned();
            pam_end(h, code);
            let texts: Vec<String> = infos
                .borrow()
                .iter()
                .map(|(at, s)| {
                    format!(
                        "{s:?} at {:.0} ms",
                        at.duration_since(t).as_secs_f64() * 1e3
                    )
                })
                .collect();
            let records = std::process::Command::new("faillock")
                .args(["--dir", fl.to_str().unwrap(), "--user", &user])
                .output()
                .map(|o| {
                    String::from_utf8_lossy(&o.stdout)
                        .lines()
                        .filter(|l| {
                            l.contains(" TTY ") || l.contains(" SVC ") || l.contains(" RHOST ")
                        })
                        .count()
                })
                .unwrap_or(usize::MAX);
            println!(
                "try {i}: code {code} ({err}) in {ms:.0} ms; info {texts:?}; faillock records {records}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
