//! The login keyring's password, sealed with the TPM, so a face login can unlock the GNOME keyring.
//!
//! The user's login keyring is moved from their login password to a random secret (`g14d-face-keyring setup`). The
//! service keeps that secret sealed with `systemd-creds --with-key=tpm2` in `<state>/<uid>.keyring.cred` (root
//! 0600): it opens only on this machine's TPM, and the credential name binds it to the uid. At login (greetd, as
//! root) `pam_g14face.so keyring` asks for it on `root.sock` and hands it to `pam_gnome_keyring` as the password, for
//! a face login and a password login alike, so the keyring no longer depends on the login password.
//!
//! No PCRs are bound (`--tpm2-pcrs=`): a firmware or Secure Boot change must not lock the keyring for good.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const SYSTEMD_CREDS: &str = "systemd-creds";
pub const MAX_SECRET: usize = 256;

fn path(state: &Path, uid: u32) -> PathBuf {
    state.join(format!("{uid}.keyring.cred"))
}

fn name(uid: u32) -> String {
    format!("g14d-face-keyring-{uid}")
}

pub fn exists(state: &Path, uid: u32) -> bool {
    path(state, uid).is_file()
}

/// A usable keyring password: printable ASCII, no spaces (it travels as a C string and in the line protocol).
pub fn check(secret: &[u8]) -> Result<(), String> {
    if secret.len() < 16 || secret.len() > MAX_SECRET {
        return Err("the secret must be 16 to 256 bytes".into());
    }
    if !secret.iter().all(|b| b.is_ascii_graphic()) {
        return Err("the secret must be printable ASCII without spaces".into());
    }
    Ok(())
}

pub fn seal(state: &Path, uid: u32, secret: &[u8]) -> Result<(), String> {
    check(secret)?;
    let out = path(state, uid);
    let tmp = out.with_extension("tmp");
    let mut child = Command::new(SYSTEMD_CREDS)
        .args([
            "encrypt",
            "--with-key=tpm2",
            "--tpm2-pcrs=",
            &format!("--name={}", name(uid)),
            "-",
        ])
        .arg(&tmp)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{SYSTEMD_CREDS}: {e}"))?;
    child
        .stdin
        .take()
        .ok_or("no stdin")?
        .write_all(secret)
        .map_err(|e| e.to_string())?;
    let o = child.wait_with_output().map_err(|e| e.to_string())?;
    if !o.status.success() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!(
            "{SYSTEMD_CREDS} encrypt: {}",
            String::from_utf8_lossy(&o.stderr).trim()
        ));
    }
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))
        .map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &out).map_err(|e| e.to_string())?;
    // check it opens again before anyone relies on it
    match unseal(state, uid) {
        Ok(s) if s == secret => Ok(()),
        Ok(_) => Err("the sealed secret reads back different".into()),
        Err(e) => Err(format!("the sealed secret does not open: {e}")),
    }
}

pub fn unseal(state: &Path, uid: u32) -> Result<Vec<u8>, String> {
    let p = path(state, uid);
    if !p.is_file() {
        return Err("no keyring secret".into());
    }
    let o = Command::new(SYSTEMD_CREDS)
        .args(["decrypt", &format!("--name={}", name(uid))])
        .arg(&p)
        .arg("-")
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("{SYSTEMD_CREDS}: {e}"))?;
    if !o.status.success() {
        return Err(format!(
            "{SYSTEMD_CREDS} decrypt: {}",
            String::from_utf8_lossy(&o.stderr).trim()
        ));
    }
    check(&o.stdout)?;
    Ok(o.stdout)
}

pub fn remove(state: &Path, uid: u32) -> Result<(), String> {
    match std::fs::remove_file(path(state, uid)) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}

/// Standard base64 with padding.
pub fn base64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                s.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64() {
        assert_eq!(super::base64(b"hunter2"), "aHVudGVyMg==");
        assert_eq!(super::base64(b"abc"), "YWJj");
        assert_eq!(super::base64(b"ab"), "YWI=");
        assert!(super::check(b"short").is_err());
        assert!(super::check(b"has space in it ok").is_err());
        assert!(super::check(b"AbCdEfGhIjKlMnOp0123").is_ok());
    }
}
