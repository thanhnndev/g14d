//! Face unlock: the root `g14d-faced` service on the system bus, and the PAM lines the user installs.
//!
//! Planned API (docs/face-unlock.md §4 on the face-unlock branch, side-session note face-ui.md). The service does
//! not exist yet, so every caller must cope with [`Unavailable::NotRunning`].

use std::collections::HashMap;

use zbus::{Connection, MessageStream, proxy};
use zbus::{OwnedVariant as OwnedValue, Variant as Value};

use crate::dbus::Unavailable;

pub const SERVICE: &str = "dev.thanhnn.G14d.Face";

/// The service runs on the system bus; `G14D_FACE_BUS=session` talks to a test instance (`g14d-faced --user`).
fn on_session_bus() -> bool {
    std::env::var("G14D_FACE_BUS").is_ok_and(|v| v == "session")
}

/// The connection the face service is on.
pub fn bus(b: &crate::dbus::Buses) -> Connection {
    if on_session_bus() {
        b.session.clone()
    } else {
        b.system.clone()
    }
}

#[proxy(
    interface = "dev.thanhnn.G14d1.Face",
    default_service = "dev.thanhnn.G14d.Face",
    default_path = "/dev/thanhnn/G14d/Face"
)]
pub trait Face {
    fn status(&self) -> zbus::Result<HashMap<String, OwnedValue>>;
    /// (id, name, created unix time).
    fn list_models(&self) -> zbus::Result<Vec<(String, String, u64)>>;
    /// (id, name, look, created unix time, samples); look is `glasses`, `no-glasses` or `other`. Missing from
    /// services before 2026-12-14 (UnknownMethod): then [`Self::list_models`].
    fn list_faces(&self) -> zbus::Result<Vec<(String, String, String, u64, u32)>>;
    #[zbus(allow_interactive_auth)]
    fn start_enroll(&self, name: &str) -> zbus::Result<zbus::OwnedObjectPath>;
    /// Enroll a face of one look; an empty name takes the look's name.
    #[zbus(allow_interactive_auth)]
    fn start_enroll_look(&self, name: &str, look: &str) -> zbus::Result<zbus::OwnedObjectPath>;
    fn cancel_enroll(&self, job: &zbus::ObjectPath<'_>) -> zbus::Result<()>;
    /// A job that only shows the camera and the live match, saving nothing (asked of the face session, may be
    /// missing: UnknownMethod).
    #[zbus(allow_interactive_auth)]
    fn start_preview(&self, timeout_ms: u32) -> zbus::Result<zbus::OwnedObjectPath>;
    #[zbus(allow_interactive_auth)]
    fn rename_model(&self, id: &str, name: &str) -> zbus::Result<()>;
    #[zbus(allow_interactive_auth)]
    fn remove_model(&self, id: &str) -> zbus::Result<()>;
    /// (matched, score, model id, elapsed ms).
    #[zbus(allow_interactive_auth)]
    fn test(&self, timeout_ms: u32) -> zbus::Result<(bool, f64, String, u32)>;
    fn get_settings(&self) -> zbus::Result<HashMap<String, OwnedValue>>;
    /// (service, unix time, matched, score, face id or reason, elapsed ms), newest first.
    fn recent_attempts(&self) -> zbus::Result<Vec<(String, u64, bool, f64, String, u32)>>;
    /// The login keyring's sealed password (the recovery key).
    #[zbus(allow_interactive_auth)]
    fn get_keyring_secret(&self) -> zbus::Result<Vec<u8>>;
    /// The same, and the service forgets it.
    #[zbus(allow_interactive_auth)]
    fn take_keyring_secret(&self) -> zbus::Result<Vec<u8>>;
    /// Seal a new keyring password (16–256 printable ASCII, no spaces).
    #[zbus(allow_interactive_auth)]
    fn set_keyring_secret(&self, secret: &[u8]) -> zbus::Result<()>;
    #[zbus(allow_interactive_auth)]
    fn set_settings(&self, settings: HashMap<&str, Value<'_>>) -> zbus::Result<()>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub created: u64,
    pub look: Look,
    /// Embeddings kept (0 from an older service that does not say).
    pub samples: u32,
}

/// How a face looked while it was enrolled. Glasses on and off match each other worse (measured p50 0.61–0.67
/// against 0.69–0.80), so each look is its own face; matching takes the best of all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Look {
    Glasses,
    NoGlasses,
    #[default]
    Other,
}

impl Look {
    pub fn key(self) -> &'static str {
        match self {
            Look::Glasses => "glasses",
            Look::NoGlasses => "no-glasses",
            Look::Other => "other",
        }
    }
    pub fn from_key(k: &str) -> Look {
        match k {
            "glasses" => Look::Glasses,
            "no-glasses" => Look::NoGlasses,
            _ => Look::Other,
        }
    }
    /// What the page calls it.
    pub fn title(self) -> &'static str {
        match self {
            Look::Glasses => "With glasses",
            Look::NoGlasses => "Without glasses",
            Look::Other => "Other look",
        }
    }
    /// Default face name of the look.
    pub fn name(self) -> &'static str {
        match self {
            Look::Glasses => "Glasses",
            Look::NoGlasses => "No glasses",
            Look::Other => "",
        }
    }
    /// An older service has no looks: guess from the name, as the service does for its old files.
    pub fn from_name(name: &str) -> Look {
        let n = name.to_lowercase();
        // sunglasses change the face differently: their own look
        if n.contains("sunglass") || n.contains("kính râm") {
            return Look::Other;
        }
        let glasses = n.contains("glasses") || n.contains("kính") || n.contains("kinh");
        let without = ["no ", "no-", "without", "không", "khong", "w/o"]
            .iter()
            .any(|w| n.contains(w));
        match (glasses, without) {
            (true, true) => Look::NoGlasses,
            (true, false) => Look::Glasses,
            _ => Look::Other,
        }
    }
}

/// With exactly one of the two glasses looks enrolled, the other one: the face to suggest adding.
pub fn missing_look(models: &[Model]) -> Option<Look> {
    let has = |l| models.iter().any(|m| m.look == l);
    match (has(Look::Glasses), has(Look::NoGlasses)) {
        (true, false) => Some(Look::NoGlasses),
        (false, true) => Some(Look::Glasses),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Cosine similarity a face must reach. Higher is stricter.
    pub threshold: f64,
    pub timeout_ms: u32,
    pub warm_minutes: u32,
    /// Unlock the lock screen when it sees you; `None` when the service is too old to have the setting.
    pub lock_screen: Option<bool>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FaceState {
    pub version: String,
    pub camera: bool,
    pub npu: bool,
    pub models_ok: bool,
    /// Recognizer loaded now ("npu", "cpu"…); empty when it loads on first use.
    pub backend: String,
    /// The caller's login keyring is on face login; `None` from a service without the keyring feature.
    pub keyring: Option<bool>,
    pub models: Vec<Model>,
    pub settings: Option<Settings>,
    /// Face attempts since the service started, newest first (empty from an older service).
    pub recent: Vec<Attempt>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Attempt {
    /// PAM service (`sudo`, `polkit-1`, `greetd`), `lock-screen` or `test`.
    pub service: String,
    pub at: u64,
    pub matched: bool,
    pub score: f64,
    /// Face id when it matched, else why nothing was tried (may be empty).
    pub detail: String,
    pub elapsed_ms: u32,
}

impl Attempt {
    /// What the attempt was for, in words.
    pub fn what(&self) -> &str {
        match self.service.as_str() {
            "sudo" => "sudo",
            "polkit-1" => "Admin prompt",
            "greetd" | "login" => "Login",
            "lock-screen" => "Lock screen",
            "test" => "Test",
            s => s,
        }
    }
}

fn get<T>(map: &HashMap<String, OwnedValue>, key: &str) -> Option<T>
where
    T: TryFrom<OwnedValue>,
{
    map.get(key)
        .and_then(|v| v.try_clone().ok())
        .and_then(|v| T::try_from(v).ok())
}

pub async fn load(conn: Connection) -> Result<FaceState, Unavailable> {
    let f = FaceProxy::new(&conn).await?;
    let status = f.status().await?;
    let models = match f.list_faces().await {
        Ok(v) => v
            .into_iter()
            .map(|(id, name, look, created, samples)| Model {
                id,
                name,
                created,
                look: Look::from_key(&look),
                samples,
            })
            .collect(),
        Err(e) if Unavailable::from(e.clone()) == Unavailable::NotInstalled => f
            .list_models()
            .await?
            .into_iter()
            .map(|(id, name, created)| Model {
                look: Look::from_name(&name),
                id,
                name,
                created,
                samples: 0,
            })
            .collect(),
        Err(e) => return Err(e.into()),
    };
    let settings = f.get_settings().await.ok().map(|s| Settings {
        threshold: get(&s, "threshold").unwrap_or(0.5),
        timeout_ms: get(&s, "timeout_ms").unwrap_or(2500),
        warm_minutes: get(&s, "warm_minutes").unwrap_or(0),
        lock_screen: get(&s, "lock_screen"),
    });
    let recent = f
        .recent_attempts()
        .await
        .unwrap_or_default()
        .into_iter()
        .map(
            |(service, at, matched, score, detail, elapsed_ms)| Attempt {
                service,
                at,
                matched,
                score,
                detail,
                elapsed_ms,
            },
        )
        .collect();
    Ok(FaceState {
        version: get(&status, "version").unwrap_or_default(),
        camera: get(&status, "camera").unwrap_or(false),
        npu: get(&status, "npu").unwrap_or(false),
        models_ok: get(&status, "models_ok").unwrap_or(false),
        backend: get(&status, "backend").unwrap_or_default(),
        keyring: get(&status, "keyring"),
        models,
        settings,
        recent,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct TestResult {
    pub matched: bool,
    pub score: f64,
    pub model: String,
    pub elapsed_ms: u32,
}

#[derive(Debug, Clone)]
pub enum FaceCall {
    /// Name and look.
    StartEnroll(String, Look),
    Preview(u32),
    Cancel(String),
    Rename(String, String),
    Remove(String),
    Test(u32),
    Settings(Settings),
}

#[derive(Debug, Clone)]
pub enum FaceReply {
    Done,
    Job(String),
    Test(TestResult),
}

pub async fn call(conn: Connection, c: FaceCall) -> Result<FaceReply, Unavailable> {
    let f = FaceProxy::new(&conn).await?;
    Ok(match c {
        FaceCall::StartEnroll(name, look) => FaceReply::Job(
            match f.start_enroll_look(&name, look.key()).await {
                Err(e) if Unavailable::from(e.clone()) == Unavailable::NotInstalled => {
                    // an older service: the look goes by the name
                    let name = if name.is_empty() { look.name() } else { &name };
                    f.start_enroll(name).await?
                }
                r => r?,
            }
            .to_string(),
        ),
        FaceCall::Preview(ms) => FaceReply::Job(f.start_preview(ms).await?.to_string()),
        FaceCall::Cancel(job) => {
            let path = zbus::ObjectPath::try_from(job.as_str())
                .map_err(|e| Unavailable::Failed(e.to_string()))?;
            f.cancel_enroll(&path).await?;
            FaceReply::Done
        }
        FaceCall::Rename(id, name) => {
            f.rename_model(&id, &name).await?;
            FaceReply::Done
        }
        FaceCall::Remove(id) => {
            f.remove_model(&id).await?;
            FaceReply::Done
        }
        FaceCall::Test(timeout) => {
            let (matched, score, model, elapsed_ms) = f.test(timeout).await?;
            FaceReply::Test(TestResult {
                matched,
                score,
                model,
                elapsed_ms,
            })
        }
        FaceCall::Settings(s) => {
            let mut map = HashMap::from([
                ("threshold", Value::from(s.threshold)),
                ("timeout_ms", Value::from(s.timeout_ms)),
                ("warm_minutes", Value::from(s.warm_minutes)),
            ]);
            if let Some(on) = s.lock_screen {
                map.insert("lock_screen", Value::from(on));
            }
            f.set_settings(map).await?;
            FaceReply::Done
        }
    })
}

/// What an enrollment job reports.
#[derive(Debug, Clone, PartialEq)]
pub enum JobEvent {
    Progress {
        captured: u32,
        needed: u32,
        hint: String,
    },
    /// One camera picture: 8-bit grey, the face box in its pixels, the best match score (`None`: not computed).
    Frame(Frame),
    Done {
        ok: bool,
        model: String,
        error: String,
    },
    Lost(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub grey: Vec<u8>,
    /// x, y, width, height.
    pub face: Option<[u32; 4]>,
    pub score: Option<f64>,
}

impl Frame {
    /// RGBA for the image widget.
    pub fn rgba(&self) -> Vec<u8> {
        self.grey.iter().flat_map(|&g| [g, g, g, 255]).collect()
    }
}

/// Signals of one enrollment or preview job, in order. `conn` must be the connection that started the job.
pub async fn watch_job(conn: Connection, job: String, mut emit: impl FnMut(JobEvent)) {
    let lost = |e: &dyn std::fmt::Display| JobEvent::Lost(e.to_string());
    // The service sends a job's signals only to the connection that started it, from its unique name.
    let owner = async {
        let name = zbus::names::BusName::from_static_str(SERVICE)?;
        let owner = zbus::fdo::DBusProxy::new(&conn)
            .await?
            .get_name_owner(name)
            .await?;
        zbus::Result::Ok(owner.to_string())
    };
    let owner = match owner.await {
        Ok(o) => o,
        Err(e) => return emit(lost(&e)),
    };
    let rule = format!("type='signal',sender='{owner}',path='{job}'");
    let stream = match MessageStream::for_match_rule(rule.as_str(), &conn, None).await {
        Ok(s) => s,
        Err(e) => return emit(lost(&e)),
    };
    let mut stream = std::pin::pin!(stream);
    loop {
        let next = std::future::poll_fn(|cx| {
            zbus::export::futures_core::Stream::poll_next(stream.as_mut(), cx)
        })
        .await;
        let msg = match next {
            Some(Ok(m)) => m,
            Some(Err(e)) => return emit(lost(&e)),
            None => return emit(lost(&"the face service went away")),
        };
        let header = msg.header();
        let member = header.member().map(|m| m.as_str().to_owned());
        match member.as_deref() {
            Some("Progress") => {
                if let Ok((captured, needed, hint)) = msg.body().deserialize::<(u32, u32, String)>()
                {
                    emit(JobEvent::Progress {
                        captured,
                        needed,
                        hint,
                    });
                }
            }
            Some("Frame") => {
                type Body = (u32, u32, Vec<u8>, (u32, u32, u32, u32), f64);
                if let Ok((width, height, grey, (x, y, w, h), score)) =
                    msg.body().deserialize::<Body>()
                    && grey.len() == (width * height) as usize
                {
                    emit(JobEvent::Frame(Frame {
                        width,
                        height,
                        grey,
                        face: (w > 0 && h > 0).then_some([x, y, w, h]),
                        score: (score >= 0.0).then_some(score),
                    }));
                }
            }
            Some("Done") => {
                if let Ok((ok, model, error)) = msg.body().deserialize::<(bool, String, String)>() {
                    return emit(JobEvent::Done { ok, model, error });
                }
            }
            _ => {}
        }
    }
}

/// A place face unlock can be turned on. g14d never edits /etc/pam.d: it shows what to change and reads back
/// whether the module is in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Target {
    Sudo,
    Polkit,
    LockScreen,
    Greeter,
}

pub const MODULE: &str = "pam_g14face.so";
const LINE: &str = "auth       sufficient   pam_g14face.so";

impl Target {
    pub const ALL: [Target; 4] = [Self::Sudo, Self::Polkit, Self::LockScreen, Self::Greeter];

    pub fn name(self) -> &'static str {
        match self {
            Self::Sudo => "sudo",
            Self::Polkit => "Admin prompts (polkit)",
            Self::LockScreen => "Lock screen",
            Self::Greeter => "Login (greetd)",
        }
    }

    /// PAM service name.
    pub fn service(self) -> &'static str {
        match self {
            Self::Sudo => "sudo",
            Self::Polkit => "polkit-1",
            // noctalia-pam-helper (5.7) knows only the `login` service.
            Self::LockScreen => "login",
            Self::Greeter => "greetd",
        }
    }

    /// Where the user's change goes: /etc/pam.d, which overrides /usr/lib/pam.d.
    pub fn file(self) -> String {
        format!("/etc/pam.d/{}", self.service())
    }

    /// The file Linux-PAM reads for this service: /etc/pam.d first, then /usr/lib/pam.d.
    pub fn active_file(self) -> Option<String> {
        [self.file(), format!("/usr/lib/pam.d/{}", self.service())]
            .into_iter()
            .find(|f| std::path::Path::new(f).exists())
    }

    pub fn installed(self) -> bool {
        self.active_file()
            .and_then(|f| std::fs::read_to_string(f).ok())
            .is_some_and(|s| {
                s.lines()
                    .any(|l| !l.trim_start().starts_with('#') && l.contains(MODULE))
            })
    }

    /// What the user runs as root, ready to paste.
    pub fn instructions(self) -> String {
        match self {
            Self::Sudo => format!(
                "# Put this line above the first `auth` line of {}:\n{LINE}",
                self.file()
            ),
            Self::LockScreen => format!(
                "# Put this line above the first `auth` line of {} itself, not in system-local-login\n\
                 # (that one is shared with TTY logins and greetd):\n{LINE}",
                self.file()
            ),
            Self::Polkit => format!(
                "# /etc/pam.d/polkit-1 overrides /usr/lib/pam.d/polkit-1 once it exists.\n\
                 sudo cp /usr/lib/pam.d/polkit-1 /etc/pam.d/polkit-1\n\
                 # then put this line above its first `auth` line:\n{LINE}"
            ),
            Self::Greeter => format!(
                "# Replace /etc/pam.d/greetd with this (keep a backup: sudo cp /etc/pam.d/greetd /etc/pam.d/greetd.bak).\n\
                 # Face first; no face in time means the password as before. The keyring line opens the login\n\
                 # keyring after either, once it is on face login (Login keyring below).\n{}",
                crate::keyring::GREETD_PAM
            ),
        }
    }
}

/// Sample state for screenshots before the service exists (`G14D_GUI_DEMO`).
pub fn demo() -> FaceState {
    FaceState {
        version: "0.1.0".into(),
        camera: true,
        npu: true,
        models_ok: true,
        backend: "npu".into(),
        keyring: Some(true),
        models: vec![
            Model {
                id: "a1".into(),
                name: "No glasses".into(),
                created: 1_797_000_000,
                look: Look::NoGlasses,
                samples: 10,
            },
            Model {
                id: "b2".into(),
                name: "Glasses".into(),
                created: 1_797_100_000,
                look: Look::Glasses,
                samples: 10,
            },
        ],
        settings: Some(Settings {
            threshold: 0.5,
            timeout_ms: 2500,
            warm_minutes: 0,
            lock_screen: Some(true),
        }),
        recent: [
            ("sudo", 240, true, 0.76, "b2", 510),
            ("lock-screen", 600, true, 0.74, "b2", 640),
            ("greetd", 840, true, 0.67, "a1", 650),
            ("polkit-1", 14_820, false, 0.48, "", 2510),
        ]
        .into_iter()
        .map(|(s, ago, matched, score, d, ms)| Attempt {
            service: s.into(),
            at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs())
                - ago,
            matched,
            score,
            detail: d.into(),
            elapsed_ms: ms,
        })
        .collect(),
    }
}

/// A made-up camera picture for screenshots: a lit oval on a dark background.
pub fn demo_frame() -> Frame {
    let (width, height) = (320u32, 200u32);
    let grey = (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let dx = (x as f32 - 160.0) / 52.0;
                let dy = (y as f32 - 96.0) / 68.0;
                let d = dx * dx + dy * dy;
                if d < 1.0 {
                    (200.0 - 90.0 * d) as u8
                } else {
                    (30 + (y / 8) as u8).min(60)
                }
            })
        })
        .collect();
    Frame {
        width,
        height,
        grey,
        face: Some([104, 24, 112, 144]),
        score: Some(0.74),
    }
}
