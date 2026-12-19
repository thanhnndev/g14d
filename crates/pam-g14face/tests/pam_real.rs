//! Real Linux-PAM against the built module, with a scripted fake service (runs as a normal user, so the module
//! picks `user.sock`).

mod common;

use std::time::Duration;

use common::*;
use pam_g14face::{PAM_AUTH_ERR, PAM_AUTHINFO_UNAVAIL, PAM_SILENT, PAM_SUCCESS};

const WAIT: Duration = Duration::from_secs(3);

/// `auth required MODULE ...`: pam_authenticate returns the module's own code.
fn single(script: Script, extra: &str) -> (Run, Option<String>) {
    let s = Scratch::new();
    s.service(
        "g14test",
        &format!(
            "auth required MODULE socket_dir={} timeout_ms=300 {extra}\n",
            s.dir.display()
        ),
    );
    let fake = FakeService::start(&s.dir.join("user.sock"), script, WAIT);
    let run = authenticate(&s, "g14test", "tester", None, 0);
    (run, fake.join())
}

#[test]
fn match_is_success_and_request_is_v1() {
    let (run, req) = single(Script::Reply(b"MATCH 0.82 m1\n"), "");
    assert_eq!(run.code, PAM_SUCCESS);
    assert_eq!(req.as_deref(), Some("G14FACE1 AUTH g14test tester 300\n"));
}

#[test]
fn nomatch_is_authinfo_unavail_never_auth_err() {
    assert_eq!(
        single(Script::Reply(b"NOMATCH 0.11\n"), "").0.code,
        PAM_AUTHINFO_UNAVAIL
    );
}

#[test]
fn unavail_is_authinfo_unavail() {
    let (run, _) = single(Script::Reply(b"UNAVAIL camera busy\n"), "");
    assert_eq!(run.code, PAM_AUTHINFO_UNAVAIL);
}

#[test]
fn info_reaches_the_conversation() {
    let (run, _) = single(
        Script::Reply(b"INFO Looking for your face\xe2\x80\xa6\nINFO Hold still\nMATCH 0.9 m1\n"),
        "",
    );
    assert_eq!(run.code, PAM_SUCCESS);
    assert_eq!(run.conv.infos, ["Looking for your face…", "Hold still"]);
}

#[test]
fn info_is_dropped_when_silent() {
    let s = Scratch::new();
    s.service(
        "g14test",
        &format!("auth required MODULE socket_dir={}\n", s.dir.display()),
    );
    let fake = FakeService::start(
        &s.dir.join("user.sock"),
        Script::Reply(b"INFO hi\nMATCH 0.9 m1\n"),
        WAIT,
    );
    let run = authenticate(&s, "g14test", "tester", None, PAM_SILENT);
    fake.join();
    assert_eq!(run.code, PAM_SUCCESS);
    assert!(run.conv.infos.is_empty());
}

#[test]
fn garbage_is_authinfo_unavail() {
    for reply in [
        &b"HELLO\n"[..],
        b"MATCH\n",
        b"MATCH notanumber m1\n",
        b"\xff\xfe\n",
        b"MATCH 0.9 m1", // closed before the newline
        b"",             // closed at once
    ] {
        let (run, _) = single(Script::Reply(reply), "");
        assert_eq!(
            run.code,
            PAM_AUTHINFO_UNAVAIL,
            "{:?}",
            String::from_utf8_lossy(reply)
        );
    }
}

#[test]
fn silence_times_out_at_timeout_plus_grace() {
    let (run, _) = single(Script::Silence(Duration::from_secs(4)), "");
    assert_eq!(run.code, PAM_AUTHINFO_UNAVAIL);
    // timeout_ms=300 + 500 ms grace.
    assert!(
        run.elapsed >= Duration::from_millis(750),
        "{:?}",
        run.elapsed
    );
    assert!(
        run.elapsed < Duration::from_millis(1500),
        "{:?}",
        run.elapsed
    );
}

#[test]
fn no_service_is_authinfo_unavail() {
    let s = Scratch::new();
    s.service(
        "g14test",
        &format!("auth required MODULE socket_dir={}\n", s.dir.display()),
    );
    assert_eq!(
        authenticate(&s, "g14test", "tester", None, 0).code,
        PAM_AUTHINFO_UNAVAIL
    );
}

#[test]
fn rhost_never_connects() {
    let s = Scratch::new();
    s.service(
        "g14test",
        &format!("auth required MODULE socket_dir={}\n", s.dir.display()),
    );
    let fake = FakeService::start(
        &s.dir.join("user.sock"),
        Script::Reply(b"MATCH 0.9 m1\n"),
        Duration::from_millis(300),
    );
    let run = authenticate(&s, "g14test", "tester", Some("203.0.113.7"), 0);
    assert_eq!(run.code, PAM_AUTHINFO_UNAVAIL);
    assert_eq!(fake.join(), None, "module connected despite PAM_RHOST");
}

#[test]
fn off_never_connects() {
    let (run, req) = {
        let s = Scratch::new();
        s.service(
            "g14test",
            &format!("auth required MODULE socket_dir={} off\n", s.dir.display()),
        );
        let fake = FakeService::start(
            &s.dir.join("user.sock"),
            Script::Reply(b"MATCH 0.9 m1\n"),
            Duration::from_millis(300),
        );
        let run = authenticate(&s, "g14test", "tester", None, 0);
        (run, fake.join())
    };
    assert_eq!(run.code, PAM_AUTHINFO_UNAVAIL);
    assert_eq!(req, None);
}

/// The stack from the docs: `sufficient` face, then the rest (here pam_deny).
#[test]
fn sufficient_stack() {
    for (reply, want) in [
        (&b"MATCH 0.9 m1\n"[..], PAM_SUCCESS),
        (b"NOMATCH 0.2\n", PAM_AUTH_ERR),
        (b"UNAVAIL no face\n", PAM_AUTH_ERR),
    ] {
        let s = Scratch::new();
        s.service(
            "g14test",
            &format!(
                "auth sufficient MODULE socket_dir={}\nauth required pam_deny.so\n",
                s.dir.display()
            ),
        );
        let fake = FakeService::start(&s.dir.join("user.sock"), Script::Reply(reply), WAIT);
        let run = authenticate(&s, "g14test", "tester", None, 0);
        fake.join();
        assert_eq!(run.code, want, "{:?}", String::from_utf8_lossy(reply));
    }
}

/// SECRET from `user.sock` must never become PAM_AUTHTOK, even for greetd. pam_exec `expose_authtok` writes the
/// token it sees into a file; with no token set it prompts, and the test conversation answers `PROMPTED`.
#[test]
fn secret_ignored_on_user_sock() {
    let s = Scratch::new();
    let out = s.dir.join("authtok");
    s.service(
        "greetd",
        &format!(
            "auth [success=ok default=bad] MODULE socket_dir={}\n\
             auth required pam_exec.so expose_authtok quiet /usr/bin/cp /dev/stdin {}\n",
            s.dir.display(),
            out.display()
        ),
    );
    let fake = FakeService::start(
        &s.dir.join("user.sock"),
        Script::Reply(b"MATCH 0.9 m1\nSECRET aHVudGVyMg==\n"),
        WAIT,
    );
    let run = authenticate(&s, "greetd", "tester", None, 0);
    fake.join();
    assert_eq!(run.code, PAM_SUCCESS);
    let tok = std::fs::read(&out).unwrap();
    let tok = String::from_utf8_lossy(&tok);
    assert!(
        !tok.contains("hunter2"),
        "secret leaked into PAM_AUTHTOK: {tok:?}"
    );
    assert!(tok.starts_with("PROMPTED"), "pam_exec saw {tok:?}");
    assert_eq!(run.conv.prompts, 1);
}

#[test]
fn quiet_drops_info() {
    let (run, _) = single(Script::Reply(b"INFO hi\nMATCH 0.9 m1\n"), "quiet");
    assert_eq!(run.code, PAM_SUCCESS);
    assert!(run.conv.infos.is_empty());
}

/// `keyring` as a normal user: asks nothing, never changes the stack's result.
#[test]
fn keyring_as_user_is_ignored() {
    let s = Scratch::new();
    s.service(
        "g14test",
        &format!(
            "auth required pam_deny.so\nauth optional MODULE keyring socket_dir={}\n",
            s.dir.display()
        ),
    );
    let fake = FakeService::start(
        &s.dir.join("user.sock"),
        Script::Reply(b"SECRET aHVudGVyMg==\n"),
        WAIT,
    );
    let run = authenticate(&s, "g14test", "tester", None, 0);
    let req = fake.join();
    assert_eq!(run.code, PAM_AUTH_ERR);
    assert!(req.is_none_or(|r| !r.contains("SECRET")));
}

/// The name of the user running the tests (pam_faillock refuses unknown users).
fn me() -> String {
    // SAFETY: getpwuid on our own uid; the name is copied at once.
    unsafe {
        let pw = libc::getpwuid(libc::getuid());
        assert!(!pw.is_null());
        std::ffi::CStr::from_ptr((*pw).pw_name)
            .to_string_lossy()
            .into_owned()
    }
}

/// Records in a pam_faillock tally dir for `user` (`faillock --dir`), 0 when there is no file.
fn tally(dir: &std::path::Path, user: &str) -> usize {
    let out = std::process::Command::new("faillock")
        .args(["--dir", dir.to_str().unwrap(), "--user", user])
        .output()
        .expect("faillock");
    // Header lines: "<user>:" and "When  Type  Source  Valid"; then one line per failure.
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| l.contains(" RHOST ") || l.contains(" TTY ") || l.contains(" SVC "))
        .count()
}

/// This machine's stack (`auth sufficient pam_g14face.so` above `system-auth`), with the password step replaced by
/// pam_permit (right password) or pam_deny (wrong one) and faillock writing to a temp dir. A face miss, a missing
/// service or a match never adds a faillock record; only a wrong password does.
#[test]
fn faillock_never_counts_face() {
    let user = me();
    for (reply, password_ok, want, want_tally) in [
        (&b"NOMATCH 0.2\n"[..], true, PAM_SUCCESS, 0),
        (b"UNAVAIL no IR camera\n", true, PAM_SUCCESS, 0),
        (b"", true, PAM_SUCCESS, 0), // service closes without a word
        (b"MATCH 0.9 m1\n", false, PAM_SUCCESS, 0),
        (b"NOMATCH 0.2\n", false, PAM_AUTH_ERR, 1), // the wrong password, not the face, is counted
    ] {
        let s = Scratch::new();
        let fl = s.dir.join("faillock");
        std::fs::create_dir_all(&fl).unwrap();
        let pw = if password_ok {
            "pam_permit.so"
        } else {
            "pam_deny.so"
        };
        s.service(
            "g14test",
            &format!(
                "auth sufficient MODULE socket_dir={sd}\n\
                 auth required pam_faillock.so preauth dir={fl}\n\
                 auth [success=1 default=bad] {pw}\n\
                 auth [default=die] pam_faillock.so authfail dir={fl}\n\
                 auth optional pam_permit.so\n\
                 auth required pam_faillock.so authsucc dir={fl}\n",
                sd = s.dir.display(),
                fl = fl.display(),
            ),
        );
        let fake = FakeService::start(&s.dir.join("user.sock"), Script::Reply(reply), WAIT);
        let run = authenticate(&s, "g14test", &user, None, 0);
        fake.join();
        let what = format!(
            "{:?} password_ok={password_ok}",
            String::from_utf8_lossy(reply)
        );
        assert_eq!(run.code, want, "{what}");
        assert_eq!(tally(&fl, &user), want_tally, "{what}");
    }
}
