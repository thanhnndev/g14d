//! The GNOME login keyring on face login: g14d-faced keeps a random keyring password sealed with the TPM and
//! `pam_g14face.so keyring` (in /etc/pam.d/greetd) hands it to pam_gnome_keyring at login. Same steps as
//! `g14d-face-keyring setup | restore | recovery-key` on the face-unlock branch.
//!
//! Passwords pass through here only on their way to the keyring and the service; nothing is written or logged.

use std::io::Read;

use zbus::{Connection, OwnedObjectPath, OwnedVariant, Variant};

use crate::face::FaceProxy;

const LOGIN: &str = "/org/freedesktop/secrets/collection/login";
const SECRETS: &str = "org.freedesktop.secrets";
const SECRETS_PATH: &str = "/org/freedesktop/secrets";
const GUILT: &str = "org.gnome.keyring.InternalUnsupportedGuiltRiddenInterface";

/// The PAM file the keyring hand-over needs (packaging/face/greetd.pam on the face-unlock branch).
pub const GREETD_PAM: &str = "#%PAM-1.0
auth       required     pam_securetty.so
auth       requisite    pam_nologin.so
auth       [success=1 default=ignore]  pam_g14face.so quiet
auth       substack     system-local-login
auth       optional     pam_g14face.so keyring
auth       optional     pam_gnome_keyring.so
account    include      system-local-login
session    include      system-local-login
session    optional     pam_gnome_keyring.so auto_start";

/// Whether the greeter's PAM file hands the sealed password to the keyring.
pub fn in_greetd() -> bool {
    std::fs::read_to_string("/etc/pam.d/greetd").is_ok_and(|s| {
        s.lines().any(|l| {
            let l = l.trim_start();
            !l.starts_with('#') && l.contains("pam_g14face.so") && l.contains("keyring")
        })
    })
}

type Secret<'a> = (OwnedObjectPath, Vec<u8>, &'a [u8], &'a str);

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

async fn plain_session(c: &Connection) -> Result<OwnedObjectPath, String> {
    let m = c
        .call_method(
            Some(SECRETS),
            SECRETS_PATH,
            Some("org.freedesktop.Secret.Service"),
            "OpenSession",
            &("plain", Variant::from("")),
        )
        .await
        .map_err(|e| format!("GNOME keyring is not running in this session ({e})"))?;
    let (_, s): (OwnedVariant, OwnedObjectPath) = m.body().deserialize().map_err(err)?;
    Ok(s)
}

/// Change the login keyring's password from `old` to `new`; `old == new` only checks `old`.
async fn change(c: &Connection, s: &OwnedObjectPath, old: &[u8], new: &[u8]) -> Result<(), String> {
    let o: Secret = (s.clone(), Vec::new(), old, "text/plain");
    let n: Secret = (s.clone(), Vec::new(), new, "text/plain");
    let login = OwnedObjectPath::try_from(LOGIN).map_err(err)?;
    c.call_method(
        Some(SECRETS),
        SECRETS_PATH,
        Some(GUILT),
        "ChangeWithMasterPassword",
        &(login, o, n),
    )
    .await
    .map(|_| ())
    .map_err(|e| match &e {
        zbus::Error::MethodError(name, ..) if name.as_str() == "org.gnome.keyring.Error.Denied" => {
            "That is not the keyring's password.".to_string()
        }
        _ => format!("The keyring refused the change ({e})."),
    })
}

/// 32 random bytes, standard base64 with padding (44 characters).
fn random_secret() -> Result<String, String> {
    let mut b = [0u8; 32];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .map_err(err)?;
    Ok(base64(&b))
}

pub fn base64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                out.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn text(secret: Vec<u8>) -> String {
    String::from_utf8_lossy(&secret).into_owned()
}

/// The sealed password: the recovery key. Asks for authentication (polkit) each time.
pub async fn recovery_key(sys: Connection) -> Result<String, String> {
    let f = FaceProxy::new(&sys).await.map_err(err)?;
    f.get_keyring_secret().await.map(text).map_err(err)
}

/// Move the keyring to face login. `current` is its password now; returns the recovery key.
pub async fn enable(sys: Connection, ses: Connection, current: String) -> Result<String, String> {
    let s = plain_session(&ses).await?;
    let old = current.as_bytes();
    change(&ses, &s, old, old).await?;
    let secret = random_secret()?;
    let f = FaceProxy::new(&sys).await.map_err(err)?;
    f.set_keyring_secret(secret.as_bytes())
        .await
        .map_err(|e| format!("g14d-faced did not keep the new password ({e}). Nothing changed."))?;
    if let Err(e) = change(&ses, &s, old, secret.as_bytes()).await {
        let _ = f.take_keyring_secret().await;
        return Err(format!("{e} Nothing changed."));
    }
    change(&ses, &s, secret.as_bytes(), secret.as_bytes()).await?;
    Ok(secret)
}

/// Why moving back to a password failed. `only_copy` is the keyring's password when the service has already
/// forgotten it: then nothing else knows it.
#[derive(Debug, Clone)]
pub struct DisableError {
    pub message: String,
    pub only_copy: Option<String>,
}

/// Move the keyring back to the password `new`; the service forgets the sealed one.
pub async fn disable(sys: Connection, ses: Connection, new: String) -> Result<(), DisableError> {
    let fail = |message: String| DisableError {
        message,
        only_copy: None,
    };
    let s = plain_session(&ses).await.map_err(fail)?;
    let f = FaceProxy::new(&sys).await.map_err(|e| fail(err(e)))?;
    let secret = f
        .take_keyring_secret()
        .await
        .map_err(|e| fail(format!("g14d-faced: {e}")))?;
    change(&ses, &s, &secret, new.as_bytes())
        .await
        .map_err(|message| DisableError {
            message,
            only_copy: Some(text(secret)),
        })
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64() {
        assert_eq!(super::base64(b""), "");
        assert_eq!(super::base64(b"f"), "Zg==");
        assert_eq!(super::base64(b"fo"), "Zm8=");
        assert_eq!(super::base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(super::base64(&[0xff; 32]).len(), 44);
    }
}
