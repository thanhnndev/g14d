//! Move your GNOME login keyring to face login, or back to a password.
//!
//!   g14d-face-keyring setup     asks the keyring's current password (your login password), gives the keyring a
//!                               random password and has g14d-faced keep it sealed with the TPM
//!   g14d-face-keyring restore   gives the keyring a password you choose and has g14d-faced forget the sealed one
//!   g14d-face-keyring status
//!   g14d-face-keyring recovery-key  prints the sealed password: keep it in a password manager or on paper; if the
//!                               TPM is cleared or the sealed file lost, typing it at the keyring prompt opens it
//!   g14d-face-keyring check     only checks a password against the login keyring
//!
//! After `setup`, `pam_g14face.so keyring` in /etc/pam.d/greetd hands the sealed password to pam_gnome_keyring at
//! every login, with the face or with your password. Run as yourself, in your desktop session.

use std::io::{BufRead, Write};
use zbus::Connection;
use zbus::{OwnedObjectPath, OwnedVariant, Variant as Value};

const LOGIN: &str = "/org/freedesktop/secrets/collection/login";
const SECRETS: &str = "org.freedesktop.secrets";
const SECRETS_PATH: &str = "/org/freedesktop/secrets";
const GUILT: &str = "org.gnome.keyring.InternalUnsupportedGuiltRiddenInterface";
const FACE: &str = "dev.thanhnn.G14d.Face";
const FACE_PATH: &str = "/dev/thanhnn/G14d/Face";
const FACE_IFACE: &str = "dev.thanhnn.G14d1.Face";

type Secret<'a> = (OwnedObjectPath, Vec<u8>, &'a [u8], &'a str);

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_default();
    let r = zbus::block_on(async {
        match cmd.as_str() {
            "setup" => setup().await,
            "restore" => restore().await,
            "status" => status().await,
            "check" => check().await,
            "recovery-key" => recovery_key().await,
            _ => Err(
                "usage: g14d-face-keyring setup | restore | status | recovery-key | check".into(),
            ),
        }
    });
    if let Err(e) = r {
        eprintln!("g14d-face-keyring: {e}");
        std::process::exit(1);
    }
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Read a line without echo.
fn ask(prompt: &str) -> Result<Vec<u8>, String> {
    eprint!("{prompt}");
    let _ = std::io::stderr().flush();
    // SAFETY: termios on stdin; restored below.
    let old = unsafe {
        let mut t: libc::termios = std::mem::zeroed();
        let tty = libc::tcgetattr(0, &mut t) == 0;
        if tty {
            let mut n = t;
            n.c_lflag &= !libc::ECHO;
            libc::tcsetattr(0, libc::TCSANOW, &n);
        }
        tty.then_some(t)
    };
    let mut line = String::new();
    let r = std::io::stdin().lock().read_line(&mut line);
    if let Some(t) = old {
        // SAFETY: restoring the saved state.
        unsafe { libc::tcsetattr(0, libc::TCSANOW, &t) };
        eprintln!();
    }
    r.map_err(err)?;
    Ok(line.trim_end_matches(['\n', '\r']).as_bytes().to_vec())
}

async fn plain_session(c: &Connection) -> Result<OwnedObjectPath, String> {
    let m = c
        .call_method(
            Some(SECRETS),
            SECRETS_PATH,
            Some("org.freedesktop.Secret.Service"),
            "OpenSession",
            &("plain", Value::from("")),
        )
        .await
        .map_err(|e| format!("GNOME keyring is not running in this session ({e})"))?;
    let (_, s): (OwnedVariant, OwnedObjectPath) = m.body().deserialize().map_err(err)?;
    Ok(s)
}

/// Change the login keyring's password from `old` to `new` (with `old == new`: only checks `old`).
async fn change(c: &Connection, s: &OwnedObjectPath, old: &[u8], new: &[u8]) -> Result<(), String> {
    let o: Secret = (s.clone(), Vec::new(), old, "text/plain");
    let n: Secret = (s.clone(), Vec::new(), new, "text/plain");
    c.call_method(
        Some(SECRETS),
        SECRETS_PATH,
        Some(GUILT),
        "ChangeWithMasterPassword",
        &(OwnedObjectPath::try_from(LOGIN).unwrap(), o, n),
    )
    .await
    .map(|_| ())
    .map_err(|e| format!("the keyring refused the password ({e})"))
}

async fn face_status(sys: &Connection) -> Result<bool, String> {
    let m = sys
        .call_method(Some(FACE), FACE_PATH, Some(FACE_IFACE), "Status", &())
        .await
        .map_err(|e| format!("g14d-faced: {e}"))?;
    let st: std::collections::HashMap<String, OwnedVariant> =
        m.body().deserialize().map_err(err)?;
    Ok(st
        .get("keyring")
        .and_then(|v| bool::try_from(v).ok())
        .unwrap_or(false))
}

fn random_secret() -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut b = [0u8; 32];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .map_err(err)?;
    Ok(g14d_face::keyring::base64(&b).into_bytes())
}

async fn setup() -> Result<(), String> {
    let sys = Connection::system().await.map_err(err)?;
    if face_status(&sys).await? {
        return Err(
            "the login keyring is already on face login (restore first to set it up again)".into(),
        );
    }
    let ses = Connection::session().await.map_err(err)?;
    let s = plain_session(&ses).await?;
    let old = ask("Current login keyring password (usually your login password): ")?;
    change(&ses, &s, &old, &old).await?;
    let secret = random_secret()?;
    eprintln!(
        "Sealing a new keyring password with the TPM (g14d-faced may ask for your password)…"
    );
    sys.call_method(
        Some(FACE),
        FACE_PATH,
        Some(FACE_IFACE),
        "SetKeyringSecret",
        &(secret.as_slice(),),
    )
    .await
    .map_err(|e| format!("g14d-faced: {e}"))?;
    if let Err(e) = change(&ses, &s, &old, &secret).await {
        let _ = sys
            .call_method(
                Some(FACE),
                FACE_PATH,
                Some(FACE_IFACE),
                "TakeKeyringSecret",
                &(),
            )
            .await;
        return Err(e);
    }
    change(&ses, &s, &secret, &secret).await?;
    println!("Done: the login keyring now opens with a password sealed in this machine's TPM.");
    println!();
    println!("Recovery key (keep it in a password manager or on paper, not on this disk only):");
    println!("    {}", String::from_utf8_lossy(&secret));
    println!(
        "If the TPM is ever cleared or /var/lib/g14d/face is lost, type it at the keyring's unlock prompt."
    );
    println!("`g14d-face-keyring recovery-key` shows it again.");
    println!();
    println!(
        "Add `auth optional pam_g14face.so keyring` above pam_gnome_keyring in /etc/pam.d/greetd (see docs),"
    );
    println!(
        "then logins unlock the keyring with the face or with your password. `g14d-face-keyring restore` undoes it."
    );
    Ok(())
}

async fn restore() -> Result<(), String> {
    let sys = Connection::system().await.map_err(err)?;
    if !face_status(&sys).await? {
        return Err("the login keyring is not on face login".into());
    }
    let ses = Connection::session().await.map_err(err)?;
    let s = plain_session(&ses).await?;
    let new = ask("New login keyring password (use your login password so logins unlock it): ")?;
    if ask("Again: ")? != new {
        return Err("the passwords differ; nothing changed".into());
    }
    let m = sys
        .call_method(
            Some(FACE),
            FACE_PATH,
            Some(FACE_IFACE),
            "TakeKeyringSecret",
            &(),
        )
        .await
        .map_err(|e| format!("g14d-faced: {e}"))?;
    let secret: Vec<u8> = m.body().deserialize().map_err(err)?;
    if let Err(e) = change(&ses, &s, &secret, &new).await {
        // the service has forgotten it: this is the only copy left
        println!("Could not change the keyring: {e}");
        println!("Its password is now: {}", String::from_utf8_lossy(&secret));
        println!("Keep it: Seahorse (Passwords and Keys) can change it later.");
        return Err("keyring unchanged".into());
    }
    println!("Done: the login keyring opens with the password you chose; the sealed one is gone.");
    Ok(())
}

async fn status() -> Result<(), String> {
    let sys = Connection::system().await.map_err(err)?;
    println!(
        "login keyring on face login: {}",
        if face_status(&sys).await? {
            "yes"
        } else {
            "no"
        }
    );
    Ok(())
}

async fn check() -> Result<(), String> {
    let ses = Connection::session().await.map_err(err)?;
    let s = plain_session(&ses).await?;
    let p = ask("Login keyring password to check: ")?;
    change(&ses, &s, &p, &p).await?;
    println!("correct");
    Ok(())
}

async fn recovery_key() -> Result<(), String> {
    let sys = Connection::system().await.map_err(err)?;
    let m = sys
        .call_method(
            Some(FACE),
            FACE_PATH,
            Some(FACE_IFACE),
            "GetKeyringSecret",
            &(),
        )
        .await
        .map_err(|e| format!("g14d-faced: {e}"))?;
    let secret: Vec<u8> = m.body().deserialize().map_err(err)?;
    println!("{}", String::from_utf8_lossy(&secret));
    Ok(())
}
