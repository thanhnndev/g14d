//! `G14FACE_SOCKET_DIR` (its own test binary: it sets the process environment).

mod common;

use std::time::Duration;

use common::*;
use pam_g14face::{PAM_AUTHINFO_UNAVAIL, PAM_SUCCESS};

#[test]
fn env_socket_dir_and_ssh_connection() {
    let s = Scratch::new();
    s.service("g14test", "auth required MODULE\n");
    // SAFETY: the only test in this binary; no other thread reads the environment.
    unsafe { std::env::set_var("G14FACE_SOCKET_DIR", &s.dir) };
    let fake = FakeService::start(
        &s.dir.join("user.sock"),
        Script::Reply(b"MATCH 0.9 m1\n"),
        Duration::from_secs(3),
    );
    assert_eq!(
        authenticate(&s, "g14test", "tester", None, 0).code,
        PAM_SUCCESS
    );
    assert!(fake.join().is_some());

    // A process started over SSH never uses face, even locally on PAM's side.
    std::fs::remove_file(s.dir.join("user.sock")).unwrap();
    let fake = FakeService::start(
        &s.dir.join("user.sock"),
        Script::Reply(b"MATCH 0.9 m1\n"),
        Duration::from_millis(300),
    );
    // SAFETY: as above.
    unsafe { std::env::set_var("SSH_CONNECTION", "203.0.113.7 50000 192.0.2.1 22") };
    assert_eq!(
        authenticate(&s, "g14test", "tester", None, 0).code,
        PAM_AUTHINFO_UNAVAIL
    );
    assert_eq!(fake.join(), None);
}
