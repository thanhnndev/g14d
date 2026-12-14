//! g14d-faced: the face unlock service (docs/face-unlock.md §4).
//! - D-Bus `dev.thanhnn.G14d.Face` at `/dev/thanhnn/G14d/Face`, interface `dev.thanhnn.G14d1.Face` (settings UI).
//! - Unix sockets `root.sock` (0600) and `user.sock` (0666) for `pam_g14face.so`, protocol v1.
//!
//! As installed: root, system bus, `/var/lib/g14d/face`, `/run/g14d-face`, polkit checks. For a test as the user
//! without installing anything: `g14d-faced --user` (session bus, `~/.local/share/g14d/face`,
//! `$XDG_RUNTIME_DIR/g14d-face`, no polkit; only the user's own uid).
//! Options: `--state-dir DIR`, `--npu-dir DIR`, `--socket-dir DIR`, `--no-dbus`.

use g14d_face::service::{Config, Core, FrameView, Outcome};
use g14d_face::{
    runtime,
    store::{Look, Settings},
};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use zbus::{OwnedObjectPath, OwnedVariant as OwnedValue, Variant as Value};
use zbus::{fdo, interface, message::Header};

const BUS_NAME: &str = "dev.thanhnn.G14d.Face";
const PATH: &str = "/dev/thanhnn/G14d/Face";
const JOB_IFACE: &str = "dev.thanhnn.G14d1.Face.Job";
const ACTION_SELF: &str = "dev.thanhnn.g14d.face.enroll-self";
const ACTION_CONFIGURE: &str = "dev.thanhnn.g14d.face.configure";
const ACTION_KEYRING: &str = "dev.thanhnn.g14d.face.keyring";
const MAX_LINE: usize = 512;

/// uid of a user name.
fn uid_of(user: &str) -> Option<u32> {
    let name = std::ffi::CString::new(user).ok()?;
    let mut pw: libc::passwd = unsafe { std::mem::zeroed() };
    let mut buf = vec![0 as libc::c_char; 4096];
    let mut out: *mut libc::passwd = std::ptr::null_mut();
    // SAFETY: all pointers valid for the call; `out` points into `pw` or is null.
    let r = unsafe {
        libc::getpwnam_r(
            name.as_ptr(),
            &mut pw,
            buf.as_mut_ptr(),
            buf.len(),
            &mut out,
        )
    };
    (r == 0 && !out.is_null()).then_some(pw.pw_uid)
}

fn peer_uid(s: &UnixStream) -> Option<u32> {
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: SO_PEERCRED fills a ucred.
    let r = unsafe {
        libc::getsockopt(
            s.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            &mut cred as *mut _ as *mut libc::c_void,
            &mut len,
        )
    };
    (r == 0).then_some(cred.uid)
}

/// One PAM request on a socket. `root`: the root-only socket.
fn serve_pam(core: &Core, mut s: UnixStream, root: bool) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    let mut line = String::new();
    let mut r = BufReader::new(s.try_clone().unwrap()).take(MAX_LINE as u64);
    if r.read_line(&mut line).is_err() {
        return;
    }
    let reply = |s: &mut UnixStream, l: &str| {
        let _ = s.write_all(format!("{l}\n").as_bytes());
    };
    let f: Vec<&str> = line.trim_end().split(' ').collect();
    let Some(peer) = peer_uid(&s) else {
        return reply(&mut s, "UNAVAIL no peer credentials");
    };
    // The login keyring's password, for pam_g14face.so keyring at login. Root callers only: root can read the
    // sealed file anyway.
    if let ["G14FACE1", "SECRET", service, user] = f.as_slice() {
        if !root || peer != 0 {
            return reply(&mut s, "UNAVAIL refused");
        }
        let Some(uid) = uid_of(user) else {
            return reply(&mut s, "UNAVAIL unknown user");
        };
        let r = g14d_face::keyring::unseal(&core.cfg.state_dir, uid);
        eprintln!(
            "g14d-faced: keyring secret for {service} uid {uid}: {}",
            r.as_ref().map_or_else(|e| e.as_str(), |_| "given")
        );
        return match r {
            Ok(mut secret) => {
                reply(
                    &mut s,
                    &format!("SECRET {}", g14d_face::keyring::base64(&secret)),
                );
                secret.fill(0);
            }
            Err(e) => reply(&mut s, &format!("UNAVAIL {e}")),
        };
    }
    let (service, user, timeout) = match f.as_slice() {
        ["G14FACE1", "AUTH", service, user, t] => (
            *service,
            *user,
            t.parse::<u64>().unwrap_or(2500).clamp(500, 10_000),
        ),
        _ => return reply(&mut s, "UNAVAIL bad request"),
    };
    let Some(uid) = uid_of(user) else {
        return reply(&mut s, "UNAVAIL unknown user");
    };
    if (root && peer != 0) || (!root && peer != uid && peer != 0) {
        return reply(&mut s, "UNAVAIL refused");
    }
    let t = std::time::Instant::now();
    let mut w = s.try_clone().unwrap();
    let out = core.authenticate(uid, Duration::from_millis(timeout), &mut |m| {
        reply(&mut w, &format!("INFO {m}"))
    });
    eprintln!(
        "g14d-faced: pam {service} uid {uid}: {out:?} in {} ms",
        t.elapsed().as_millis()
    );
    core.record(uid, service, &out, t.elapsed());
    match out {
        Outcome::Match { score, model } => reply(&mut s, &format!("MATCH {score:.4} {model}")),
        Outcome::NoMatch { score } => reply(&mut s, &format!("NOMATCH {score:.4}")),
        Outcome::Unavail(r) => reply(&mut s, &format!("UNAVAIL {r}")),
    }
}

/// `root.sock` and `user.sock`: from systemd socket activation (LISTEN_FDS, names "root" / "user"), else bound in `dir`.
fn listeners(dir: &Path, user_mode: bool) -> std::io::Result<Vec<(UnixListener, bool)>> {
    let pid_ok = std::env::var("LISTEN_PID")
        .ok()
        .and_then(|p| p.parse::<u32>().ok())
        == Some(std::process::id());
    if pid_ok
        && let Some(n) = std::env::var("LISTEN_FDS")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
    {
        let names: Vec<String> = std::env::var("LISTEN_FDNAMES")
            .unwrap_or_default()
            .split(':')
            .map(String::from)
            .collect();
        return Ok((0..n)
            .map(|i| {
                // SAFETY: systemd passed these descriptors to us, starting at 3.
                let l = unsafe { UnixListener::from_raw_fd(3 + i) };
                (l, names.get(i as usize).is_some_and(|n| n == "root"))
            })
            .collect());
    }
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir)?;
    let mut v = Vec::new();
    for (name, root, mode) in [("root.sock", true, 0o600), ("user.sock", false, 0o666)] {
        if user_mode && root {
            continue;
        }
        let p = dir.join(name);
        let _ = std::fs::remove_file(&p);
        let l = UnixListener::bind(&p)?;
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(mode))?;
        v.push((l, root));
    }
    Ok(v)
}

#[zbus::proxy(
    interface = "org.freedesktop.PolicyKit1.Authority",
    default_service = "org.freedesktop.PolicyKit1",
    default_path = "/org/freedesktop/PolicyKit1/Authority"
)]
trait Authority {
    fn check_authorization(
        &self,
        subject: &(&str, HashMap<&str, Value<'_>>),
        action_id: &str,
        details: HashMap<&str, &str>,
        flags: u32,
        cancellation_id: &str,
    ) -> zbus::Result<(bool, bool, HashMap<String, String>)>;
}

/// Running enroll/preview jobs: id → (owner uid, cancel flag).
type Jobs = Arc<Mutex<HashMap<String, (u32, Arc<AtomicBool>)>>>;

struct Face {
    core: Arc<Core>,
    /// Session-bus test mode: no polkit, the caller is the user running the service.
    user_mode: bool,
    jobs: Jobs,
    next_job: AtomicU32,
}

/// Signals of one job, sent only to the connection that started it (frames are pictures of a face: never broadcast).
struct Job {
    conn: zbus::Connection,
    path: String,
    owner: String,
}

impl Job {
    fn emit<B: serde::Serialize + zbus::zvariant::Type>(&self, member: &str, body: &B) {
        if let Err(e) = zbus::block_on(self.conn.emit_signal(
            Some(self.owner.as_str()),
            self.path.as_str(),
            JOB_IFACE,
            member,
            body,
        )) {
            eprintln!("g14d-faced: {member} signal: {e}");
        }
    }
    fn progress(&self, captured: u32, needed: u32, hint: &str) {
        self.emit("Progress", &(captured, needed, hint));
    }
    fn frame(&self, f: &FrameView) {
        self.emit(
            "Frame",
            &(f.width, f.height, f.grey.as_slice(), f.face, f.score),
        );
    }
}

impl Face {
    /// Run `work` on its own thread as a job of `uid`; returns the job's path. `work` gives Done's (ok, id, error).
    fn job(
        &self,
        conn: &zbus::Connection,
        hdr: &Header<'_>,
        uid: u32,
        work: impl FnOnce(&Core, &AtomicBool, &Job) -> (bool, String, String) + Send + 'static,
    ) -> fdo::Result<OwnedObjectPath> {
        let n = self.next_job.fetch_add(1, Ordering::Relaxed);
        let path = format!("{PATH}/Jobs/{n}");
        let owner = hdr.sender().ok_or_else(|| failed("no sender"))?.to_string();
        let cancel = Arc::new(AtomicBool::new(false));
        self.jobs
            .lock()
            .unwrap()
            .insert(path.clone(), (uid, cancel.clone()));
        let (core, jobs) = (self.core.clone(), self.jobs.clone());
        let job = Job {
            conn: conn.clone(),
            path: path.clone(),
            owner,
        };
        std::thread::spawn(move || {
            // give the caller time to subscribe to the job's signals
            std::thread::sleep(Duration::from_millis(300));
            let (ok, id, err) = work(&core, &cancel, &job);
            job.emit("Done", &(ok, id.as_str(), err.as_str()));
            jobs.lock().unwrap().remove(&job.path);
        });
        OwnedObjectPath::try_from(path).map_err(failed)
    }
}

fn failed(e: impl std::fmt::Display) -> fdo::Error {
    fdo::Error::Failed(e.to_string())
}

impl Face {
    async fn caller(&self, conn: &zbus::Connection, hdr: &Header<'_>) -> fdo::Result<u32> {
        if self.user_mode {
            // SAFETY: getuid has no preconditions.
            return Ok(unsafe { libc::getuid() });
        }
        let sender = hdr.sender().ok_or_else(|| failed("no sender"))?;
        fdo::DBusProxy::new(conn)
            .await?
            .get_connection_unix_user(sender.clone().into())
            .await
    }

    /// The caller's uid, after polkit allows `action` (system bus only).
    async fn authorize(
        &self,
        conn: &zbus::Connection,
        hdr: &Header<'_>,
        action: &str,
    ) -> fdo::Result<u32> {
        let uid = self.caller(conn, hdr).await?;
        if self.user_mode {
            return Ok(uid);
        }
        let sender = hdr.sender().ok_or_else(|| failed("no sender"))?.to_string();
        let subject = (
            "system-bus-name",
            HashMap::from([("name", Value::from(sender.as_str()))]),
        );
        let (ok, _, _) = AuthorityProxy::new(conn)
            .await?
            .check_authorization(&subject, action, HashMap::new(), 1, "")
            .await
            .map_err(failed)?;
        if ok {
            Ok(uid)
        } else {
            Err(fdo::Error::AccessDenied(format!(
                "not authorized for {action}"
            )))
        }
    }

    async fn enroll_job(
        &self,
        name: String,
        look: Look,
        conn: &zbus::Connection,
        hdr: Header<'_>,
    ) -> fdo::Result<OwnedObjectPath> {
        let uid = self.authorize(conn, &hdr, ACTION_SELF).await?;
        self.job(conn, &hdr, uid, move |core, cancel, job| {
            let r = core.enroll(
                uid,
                &name,
                look,
                cancel,
                &mut |c, need, hint| job.progress(c, need, hint),
                &mut |f| job.frame(f),
            );
            eprintln!("g14d-faced: enroll uid {uid}: {r:?}");
            match r {
                Ok(id) => (true, id, String::new()),
                Err(e) => (false, String::new(), e),
            }
        })
    }
}

#[interface(name = "dev.thanhnn.G14d1.Face")]
impl Face {
    async fn status(
        &self,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<HashMap<String, OwnedValue>> {
        let uid = self.caller(conn, &hdr).await?;
        let core = self.core.clone();
        let (st, n) = blocking::unblock(move || {
            (
                core.status(),
                core.store.models(uid).map(|m| m.len()).unwrap_or(0),
            )
        })
        .await;
        let mut m: HashMap<String, OwnedValue> = HashMap::new();
        m.insert(
            "version".into(),
            Value::from(env!("CARGO_PKG_VERSION")).try_into().unwrap(),
        );
        m.insert("camera".into(), Value::from(st.camera).try_into().unwrap());
        m.insert("npu".into(), Value::from(st.npu).try_into().unwrap());
        m.insert(
            "models_ok".into(),
            Value::from(st.models_ok).try_into().unwrap(),
        );
        m.insert(
            "enrolled_count".into(),
            Value::from(n as u32).try_into().unwrap(),
        );
        m.insert(
            "keyring".into(),
            Value::from(g14d_face::keyring::exists(&self.core.cfg.state_dir, uid))
                .try_into()
                .unwrap(),
        );
        m.insert(
            "backend".into(),
            Value::from(st.backend).try_into().unwrap(),
        );
        Ok(m)
    }

    async fn list_models(
        &self,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<Vec<(String, String, u64)>> {
        let uid = self.caller(conn, &hdr).await?;
        let m = self.core.store.models(uid).map_err(failed)?;
        Ok(m.into_iter().map(|m| (m.id, m.name, m.created)).collect())
    }

    /// The caller's faces: (id, name, look, created unix time, samples). Look is `glasses`, `no-glasses` or `other`.
    async fn list_faces(
        &self,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<Vec<(String, String, String, u64, u32)>> {
        let uid = self.caller(conn, &hdr).await?;
        let m = self.core.store.models(uid).map_err(failed)?;
        Ok(m.into_iter()
            .map(|m| {
                let n = m.embeddings.len() as u32;
                (m.id, m.name, m.look.key().to_string(), m.created, n)
            })
            .collect())
    }

    /// Enroll a face; its look is guessed from the name ("Glasses", "No glasses"). Prefer StartEnrollLook.
    async fn start_enroll(
        &self,
        name: String,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<OwnedObjectPath> {
        let look = Look::from_name(&name);
        self.enroll_job(name, look, conn, hdr).await
    }

    /// Enroll a face of one look (`glasses`, `no-glasses`, `other`); an empty name takes the look's name.
    async fn start_enroll_look(
        &self,
        name: String,
        look: String,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<OwnedObjectPath> {
        let look = Look::parse(&look)
            .ok_or_else(|| fdo::Error::InvalidArgs(format!("unknown look {look}")))?;
        self.enroll_job(name, look, conn, hdr).await
    }

    async fn set_look(
        &self,
        id: String,
        look: String,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<()> {
        let look = Look::parse(&look)
            .ok_or_else(|| fdo::Error::InvalidArgs(format!("unknown look {look}")))?;
        let uid = self.authorize(conn, &hdr, ACTION_SELF).await?;
        self.core.set_look(uid, &id, look).map_err(failed)
    }

    /// Stream the camera with the live match to the caller (Frame and Progress signals) without saving anything.
    /// Ends with Done(matched, model id, error); cancel with CancelEnroll.
    async fn start_preview(
        &self,
        timeout_ms: u32,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<OwnedObjectPath> {
        let uid = self.authorize(conn, &hdr, ACTION_SELF).await?;
        let timeout = Duration::from_millis(timeout_ms.clamp(1000, 60_000) as u64);
        self.job(conn, &hdr, uid, move |core, cancel, job| {
            let r = core.preview(
                uid,
                timeout,
                cancel,
                &mut |h| job.progress(0, 0, h),
                &mut |f| job.frame(f),
            );
            eprintln!("g14d-faced: preview uid {uid}: {r:?}");
            match r {
                Ok(Some((_, id))) => (true, id, String::new()),
                Ok(None) => (false, String::new(), String::new()),
                Err(e) => (false, String::new(), e),
            }
        })
    }

    async fn cancel_enroll(
        &self,
        job: OwnedObjectPath,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<()> {
        let uid = self.caller(conn, &hdr).await?;
        match self.jobs.lock().unwrap().get(job.as_str()) {
            Some((owner, c)) if *owner == uid || uid == 0 => {
                c.store(true, Ordering::Relaxed);
                Ok(())
            }
            Some(_) => Err(fdo::Error::AccessDenied("not your job".into())),
            None => Err(failed("no such job")),
        }
    }

    async fn rename_model(
        &self,
        id: String,
        name: String,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<()> {
        let uid = self.authorize(conn, &hdr, ACTION_SELF).await?;
        self.core.rename(uid, &id, &name).map_err(failed)
    }

    async fn remove_model(
        &self,
        id: String,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<()> {
        let uid = self.authorize(conn, &hdr, ACTION_SELF).await?;
        self.core.remove(uid, &id).map_err(failed)
    }

    /// The caller's face attempts since the service started, newest first: (service, unix time, matched, score,
    /// face id or reason, elapsed ms). Service is the PAM service, `lock-screen` or `test`.
    async fn recent_attempts(
        &self,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<Vec<(String, u64, bool, f64, String, u32)>> {
        let uid = self.caller(conn, &hdr).await?;
        Ok(self
            .core
            .recent(uid)
            .into_iter()
            .take(20)
            .map(|a| (a.service, a.at, a.matched, a.score, a.detail, a.elapsed_ms))
            .collect())
    }

    /// (matched, score, model id, elapsed ms).
    async fn test(
        &self,
        timeout_ms: u32,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<(bool, f64, String, u32)> {
        let uid = self.authorize(conn, &hdr, ACTION_SELF).await?;
        let core = self.core.clone();
        let t = std::time::Instant::now();
        let out = blocking::unblock(move || {
            core.authenticate(
                uid,
                Duration::from_millis(timeout_ms.clamp(500, 10_000) as u64),
                &mut |_| {},
            )
        })
        .await;
        let ms = t.elapsed().as_millis() as u32;
        eprintln!("g14d-faced: test uid {uid}: {out:?} in {ms} ms");
        self.core.record(uid, "test", &out, t.elapsed());
        Ok(match out {
            Outcome::Match { score, model } => (true, score as f64, model, ms),
            Outcome::NoMatch { score } => (false, score as f64, String::new(), ms),
            Outcome::Unavail(r) => return Err(failed(r)),
        })
    }

    /// Keep `secret` (the caller's new login keyring password) sealed with the TPM, for face logins.
    async fn set_keyring_secret(
        &self,
        secret: Vec<u8>,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<()> {
        if self.user_mode {
            return Err(failed("the keyring secret needs the system service"));
        }
        let uid = self.authorize(conn, &hdr, ACTION_KEYRING).await?;
        let dir = self.core.cfg.state_dir.clone();
        let r = blocking::unblock(move || g14d_face::keyring::seal(&dir, uid, &secret)).await;
        eprintln!("g14d-faced: keyring secret sealed for uid {uid}: {r:?}");
        r.map_err(failed)
    }

    /// Show the caller their sealed login keyring password: the recovery key, to keep somewhere safe. If the TPM is
    /// cleared or the sealed file is lost, typing it at the keyring's unlock prompt opens the keyring.
    async fn get_keyring_secret(
        &self,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<Vec<u8>> {
        let uid = self.authorize(conn, &hdr, ACTION_KEYRING).await?;
        let dir = self.core.cfg.state_dir.clone();
        let r = blocking::unblock(move || g14d_face::keyring::unseal(&dir, uid)).await;
        eprintln!(
            "g14d-faced: keyring recovery key shown to uid {uid}: {}",
            r.is_ok()
        );
        r.map_err(failed)
    }

    /// Give the caller their sealed login keyring password (to move the keyring back to a password) and forget it.
    async fn take_keyring_secret(
        &self,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<Vec<u8>> {
        let uid = self.authorize(conn, &hdr, ACTION_KEYRING).await?;
        let dir = self.core.cfg.state_dir.clone();
        let secret = blocking::unblock(move || g14d_face::keyring::unseal(&dir, uid))
            .await
            .map_err(failed)?;
        g14d_face::keyring::remove(&self.core.cfg.state_dir, uid).map_err(failed)?;
        eprintln!("g14d-faced: keyring secret taken back by uid {uid}");
        Ok(secret)
    }

    async fn get_settings(&self) -> HashMap<String, OwnedValue> {
        let s = self.core.settings();
        HashMap::from([
            (
                "threshold".to_string(),
                Value::from(s.threshold).try_into().unwrap(),
            ),
            (
                "timeout_ms".to_string(),
                Value::from(s.timeout_ms).try_into().unwrap(),
            ),
            (
                "warm_minutes".to_string(),
                Value::from(s.warm_minutes).try_into().unwrap(),
            ),
            (
                "lock_screen".to_string(),
                Value::from(s.lock_screen).try_into().unwrap(),
            ),
        ])
    }

    async fn set_settings(
        &self,
        settings: HashMap<String, OwnedValue>,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: Header<'_>,
    ) -> fdo::Result<()> {
        self.authorize(conn, &hdr, ACTION_CONFIGURE).await?;
        let mut s: Settings = self.core.settings();
        for (k, v) in settings {
            let bad = || fdo::Error::InvalidArgs(format!("bad value for {k}"));
            match k.as_str() {
                "threshold" => s.threshold = f64::try_from(v).map_err(|_| bad())?,
                "timeout_ms" => s.timeout_ms = u32::try_from(v).map_err(|_| bad())?,
                "warm_minutes" => s.warm_minutes = u32::try_from(v).map_err(|_| bad())?,
                "lock_screen" => s.lock_screen = bool::try_from(v).map_err(|_| bad())?,
                _ => return Err(fdo::Error::InvalidArgs(format!("unknown setting {k}"))),
            }
        }
        self.core
            .store
            .save_settings(&s)
            .map_err(fdo::Error::InvalidArgs)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map(PathBuf::from)
    };
    let user_mode = args.iter().any(|a| a == "--user");
    let home = || PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    let (state_default, sock_default) = if user_mode {
        let rt = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        (home().join(".local/share/g14d/face"), rt.join("g14d-face"))
    } else {
        (
            PathBuf::from("/var/lib/g14d/face"),
            PathBuf::from("/run/g14d-face"),
        )
    };
    let state_dir = opt("--state-dir").unwrap_or(state_default);
    let cfg = Config {
        npu_dir: opt("--npu-dir").unwrap_or_else(|| state_dir.join("npu")),
        state_dir,
        models_dir: runtime::models_dir(),
    };
    let sock_dir = opt("--socket-dir").unwrap_or(sock_default);
    let core = Arc::new(Core::new(cfg).unwrap_or_else(|e| {
        eprintln!("g14d-faced: state directory: {e}");
        std::process::exit(1)
    }));

    for (l, root) in listeners(&sock_dir, user_mode).unwrap_or_else(|e| {
        eprintln!("g14d-faced: sockets in {}: {e}", sock_dir.display());
        std::process::exit(1)
    }) {
        let core = core.clone();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let core = core.clone();
                std::thread::spawn(move || serve_pam(&core, s, root));
            }
        });
    }
    eprintln!("g14d-faced: PAM sockets in {}", sock_dir.display());
    let reaper = core.clone();
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_secs(20));
            reaper.expire();
        }
    });

    if args.iter().any(|a| a == "--no-dbus") {
        loop {
            std::thread::park();
        }
    }
    let watch_core = core.clone();
    let face = Face {
        core,
        user_mode,
        jobs: Arc::default(),
        next_job: AtomicU32::new(1),
    };
    let served = zbus::block_on(async {
        let b = if user_mode {
            zbus::connection::Builder::session()
        } else {
            zbus::connection::Builder::system()
        };
        let c = b.name(BUS_NAME).serve_at(PATH, face).build().await?;
        // logind is on the system bus in both modes
        let sys = if user_mode {
            zbus::Connection::system().await?
        } else {
            c.clone()
        };
        let only_uid = user_mode.then(|| unsafe { libc::getuid() });
        g14d_face::lockwatch::spawn(sys, watch_core, only_uid, |m| eprintln!("g14d-faced: {m}"));
        eprintln!(
            "g14d-faced: serving {BUS_NAME} on the {} bus",
            if user_mode { "session" } else { "system" }
        );
        std::future::pending::<()>().await;
        Ok::<(), zbus::Error>(())
    });
    if let Err(e) = served {
        eprintln!("g14d-faced: D-Bus: {e}");
        std::process::exit(1);
    }
}
