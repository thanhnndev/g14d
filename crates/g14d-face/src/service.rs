//! The face service's work, without its transports (D-Bus, PAM sockets): load the recognizer when needed, run one
//! authentication attempt or one enrollment at a time on the IR camera.

use crate::camera::{self, Camera};
use crate::runtime::{self, Recognizer};
use crate::store::{self, Look, Model, Settings, Store};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

/// Detection score a face must reach to be used.
const MIN_SCORE: f32 = 0.8;
/// Smallest face width (pixels of the 640×400 frame) used; smaller means too far.
const MIN_FACE_W: f32 = 80.0;
/// A dark frame (emitter off) this bright is lit by the sun; it is then also searched for the face. Indoors and in the
/// dark, dark frames are near 0 (measured indoors 0–10, sunlight 73–115).
const SUNLIT_DARK_MEAN: f64 = 40.0;
pub const ENROLL_FRAMES: u32 = 10;
const ENROLL_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Match {
        score: f32,
        model: String,
    },
    /// A live face was seen and none matched.
    NoMatch {
        score: f32,
    },
    Unavail(String),
}

pub struct Config {
    pub state_dir: PathBuf,
    /// NPU artifacts (g14d-face-setup); missing → CPU.
    pub npu_dir: PathBuf,
    pub models_dir: Option<PathBuf>,
}

struct Loaded {
    rec: Box<dyn Recognizer>,
    last_used: Instant,
}

pub struct Core {
    pub store: Store,
    pub cfg: Config,
    /// The recognizer, loaded on demand; holding this lock also means owning the camera.
    busy: Mutex<Option<Loaded>>,
    /// The last attempts (newest last), in memory only: what the settings page shows as "Recent".
    recent: Mutex<std::collections::VecDeque<Attempt>>,
}

/// One face attempt, for the settings page.
#[derive(Debug, Clone)]
pub struct Attempt {
    pub uid: u32,
    /// PAM service (`sudo`, `polkit-1`, `greetd`), `lock-screen` or `test`.
    pub service: String,
    /// Unix seconds.
    pub at: u64,
    pub matched: bool,
    /// Best similarity seen (0 when no face was seen).
    pub score: f64,
    /// Matching face id, or the reason when nothing was tried ("no face seen", "the camera is busy").
    pub detail: String,
    pub elapsed_ms: u32,
}

/// Attempts kept per service run.
const RECENT: usize = 64;

/// What the settings page shows.
pub struct Status {
    pub camera: bool,
    pub npu: bool,
    pub models_ok: bool,
    pub backend: String,
}

impl Core {
    pub fn new(cfg: Config) -> std::io::Result<Core> {
        // Large buffers (weights, frames) always get their own mapping, so unloading returns them to the system.
        // Without a fixed threshold glibc raises it after the first free and later loads stay in a heap arena
        // (measured: 49 MB kept after unload).
        // SAFETY: mallopt has no preconditions.
        unsafe {
            libc::mallopt(libc::M_MMAP_THRESHOLD, 256 * 1024);
        }
        Ok(Core {
            store: Store::open(&cfg.state_dir)?,
            cfg,
            busy: Mutex::new(None),
            recent: Mutex::new(Default::default()),
        })
    }

    pub fn status(&self) -> Status {
        let npu = self.cfg.npu_dir.join("runtime.bin").is_file()
            && cfg!(feature = "npu")
            && std::path::Path::new("/dev/accel/accel0").exists();
        let backend = match self.busy.try_lock() {
            Ok(g) => g
                .as_ref()
                .map(|l| l.rec.name().to_string())
                .unwrap_or_default(),
            Err(_) => "busy".into(),
        };
        Status {
            camera: camera::find().is_some(),
            npu,
            models_ok: self.cfg.models_dir.is_some(),
            backend,
        }
    }

    /// Wait for the camera until `deadline`.
    fn lock(&self, deadline: Instant) -> Option<MutexGuard<'_, Option<Loaded>>> {
        loop {
            match self.busy.try_lock() {
                Ok(g) => return Some(g),
                Err(std::sync::TryLockError::Poisoned(p)) => return Some(p.into_inner()),
                Err(_) if Instant::now() >= deadline => return None,
                Err(_) => std::thread::sleep(Duration::from_millis(20)),
            }
        }
    }

    fn load(&self, slot: &mut Option<Loaded>) -> Result<(), String> {
        if slot.is_some() {
            return Ok(());
        }
        let t = Instant::now();
        let rec: Box<dyn Recognizer> = match self.load_npu() {
            Ok(r) => r,
            Err(e) => {
                if self.cfg.npu_dir.join("runtime.bin").is_file() {
                    eprintln!("g14d-faced: NPU not used ({e}); falling back to the CPU");
                }
                let m = self
                    .cfg
                    .models_dir
                    .as_ref()
                    .ok_or("face models are not installed")?;
                Box::new(runtime::Cpu::load(m)?)
            }
        };
        eprintln!(
            "g14d-faced: {} recognizer loaded in {:.0} ms",
            rec.name(),
            t.elapsed().as_secs_f64() * 1e3
        );
        *slot = Some(Loaded {
            rec,
            last_used: Instant::now(),
        });
        Ok(())
    }

    #[cfg(feature = "npu")]
    fn load_npu(&self) -> Result<Box<dyn Recognizer>, String> {
        Ok(Box::new(runtime::Npu::load(&self.cfg.npu_dir)?))
    }
    #[cfg(not(feature = "npu"))]
    fn load_npu(&self) -> Result<Box<dyn Recognizer>, String> {
        Err("built without NPU support".into())
    }

    fn done(&self, slot: &mut Option<Loaded>) {
        if self.store.settings().warm_minutes == 0 {
            *slot = None;
            give_back();
        } else if let Some(l) = slot {
            l.last_used = Instant::now();
        }
    }

    /// Unload the recognizer after `warm_minutes` without use (called now and then).
    pub fn expire(&self) {
        let warm = Duration::from_secs(self.store.settings().warm_minutes as u64 * 60);
        if let Ok(mut g) = self.busy.try_lock()
            && g.as_ref().is_some_and(|l| l.last_used.elapsed() >= warm)
        {
            *g = None;
            give_back();
        }
    }

    /// One authentication attempt for `uid`, at most `timeout`. `info` gets text to show the user.
    /// Remember an attempt for [`Self::recent`].
    pub fn record(&self, uid: u32, service: &str, out: &Outcome, elapsed: Duration) {
        let (matched, score, detail) = match out {
            Outcome::Match { score, model } => (true, *score as f64, model.clone()),
            Outcome::NoMatch { score } => (false, *score as f64, String::new()),
            Outcome::Unavail(r) => (false, 0.0, r.clone()),
        };
        let at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let mut r = self.recent.lock().unwrap();
        if r.len() == RECENT {
            r.pop_front();
        }
        r.push_back(Attempt {
            uid,
            service: service.into(),
            at,
            matched,
            score,
            detail,
            elapsed_ms: elapsed.as_millis().min(u32::MAX as u128) as u32,
        });
    }

    /// `uid`'s attempts since the service started, newest first.
    pub fn recent(&self, uid: u32) -> Vec<Attempt> {
        let r = self.recent.lock().unwrap();
        r.iter().rev().filter(|a| a.uid == uid).cloned().collect()
    }

    pub fn authenticate(&self, uid: u32, timeout: Duration, info: &mut dyn FnMut(&str)) -> Outcome {
        let deadline = Instant::now() + timeout;
        let models = match self.store.models(uid) {
            Ok(m) if m.is_empty() => return Outcome::Unavail("no face enrolled".into()),
            Ok(m) => m,
            Err(e) => return Outcome::Unavail(e),
        };
        if camera::lid_closed() {
            return Outcome::Unavail("the lid is closed".into());
        }
        let threshold = self.store.settings().threshold as f32;
        let Some(mut slot) = self.lock(deadline) else {
            return Outcome::Unavail("the camera is busy".into());
        };
        if let Err(e) = self.load(&mut slot) {
            return Outcome::Unavail(e);
        }
        let Some(path) = camera::find() else {
            return Outcome::Unavail("no IR camera".into());
        };
        let mut cam = match Camera::open(&path) {
            Ok(c) => c,
            Err(e) => return Outcome::Unavail(format!("camera: {e}")),
        };
        info("Looking for your face…");
        let rec = &mut slot.as_mut().unwrap().rec;
        let mut best: Option<f32> = None;
        let mut result = None;
        let mut err = None;
        let r = camera::pairs(&mut cam, deadline, |p| {
            // The lit frame first. In sunlight the lit face clips (measured 2026-12-19: 51–83 % of the face box
            // at ≥ 250) while the dark frame, lit by the sun alone, is well exposed: then try the dark frame too.
            // Either way the face box must show the emitter's light (lit − dark), so the liveness cue is the same.
            let frames: &[&[u8]] = if camera::mean_f(&p.dark) >= SUNLIT_DARK_MEAN {
                &[&p.lit, &p.dark]
            } else {
                &[&p.lit]
            };
            for frame in frames {
                match rec.analyse(frame, MIN_SCORE) {
                    Ok(Some(seen))
                        if seen.face.w >= MIN_FACE_W
                            && runtime::lit_by_emitter(&p.lit, &p.dark, &seen.face) =>
                    {
                        if let Some((score, model)) = store::best_match(&models, &seen.embedding) {
                            best = Some(best.map_or(score, |b: f32| b.max(score)));
                            if score >= threshold {
                                result = Some(Outcome::Match { score, model });
                                return false;
                            }
                        }
                    }
                    Ok(_) => {}
                    Err(e) => {
                        err = Some(e);
                        return false;
                    }
                }
            }
            true
        });
        drop(cam);
        self.done(&mut slot);
        if let Some(r) = result {
            return r;
        }
        if let Some(e) = err.or(r.err().map(|e| e.to_string())) {
            return Outcome::Unavail(e);
        }
        match best {
            Some(score) => Outcome::NoMatch { score },
            None => Outcome::Unavail("no face seen".into()),
        }
    }

    /// Capture a new face model for `uid`; `progress(captured, needed, hint)`, `frame` about 8 times a second.
    /// Returns the new model's id.
    pub fn enroll(
        &self,
        uid: u32,
        name: &str,
        look: Look,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(u32, u32, &str),
        frame: &mut dyn FnMut(&FrameView),
    ) -> Result<String, String> {
        let deadline = Instant::now() + ENROLL_TIMEOUT;
        if self.store.models(uid)?.len() >= store::MAX_MODELS {
            return Err(format!(
                "already {} faces enrolled: remove one first",
                store::MAX_MODELS
            ));
        }
        let mut slot = self
            .lock(Instant::now() + Duration::from_secs(5))
            .ok_or("the camera is busy")?;
        self.load(&mut slot)?;
        let path = camera::find().ok_or("no IR camera")?;
        let mut cam = Camera::open(&path).map_err(|e| format!("camera: {e}"))?;
        let rec = &mut slot.as_mut().unwrap().rec;
        let mut got: Vec<Vec<f32>> = Vec::new();
        let mut err = None;
        let mut last_hint = String::new();
        let mut n = 0;
        let mut pace = Pacer::default();
        progress(0, ENROLL_FRAMES, "Look at the camera");
        camera::pairs(&mut cam, deadline, |p| {
            n += 1;
            if cancel.load(Ordering::Relaxed) {
                return false;
            }
            if n <= 3 {
                return true; // auto exposure
            }
            let seen = rec.analyse(&p.lit, MIN_SCORE);
            if pace.due() {
                frame(&FrameView::new(
                    &p.lit,
                    seen.as_ref().ok().and_then(|s| s.as_ref()).map(|s| &s.face),
                    -1.0,
                ));
            }
            let hint = match seen {
                Err(e) => {
                    err = Some(e);
                    return false;
                }
                Ok(None) => "Look at the camera",
                Ok(Some(s)) if s.face.w < MIN_FACE_W => "Move closer",
                Ok(Some(s)) if !runtime::lit_by_emitter(&p.lit, &p.dark, &s.face) => {
                    "Face the camera"
                }
                Ok(Some(s)) => {
                    // skip near-duplicates so the model covers some head movement
                    if got
                        .last()
                        .is_none_or(|l| crate::sface::cosine(l, &s.embedding) < 0.98)
                    {
                        got.push(s.embedding);
                        progress(got.len() as u32, ENROLL_FRAMES, "Turn your head a little");
                    }
                    return (got.len() as u32) < ENROLL_FRAMES;
                }
            };
            if hint != last_hint {
                progress(got.len() as u32, ENROLL_FRAMES, hint);
                last_hint = hint.to_string();
            }
            true
        })
        .map_err(|e| format!("camera: {e}"))?;
        drop(cam);
        self.done(&mut slot);
        drop(slot);
        if let Some(e) = err {
            return Err(e);
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        if (got.len() as u32) < ENROLL_FRAMES {
            return Err(format!(
                "only {} of {ENROLL_FRAMES} good frames in {} s",
                got.len(),
                ENROLL_TIMEOUT.as_secs()
            ));
        }
        let mut models = self.store.models(uid)?;
        let id = new_id();
        let created = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let name = if name.trim().is_empty() {
            match look {
                Look::Other => format!("Face {}", models.len() + 1),
                l => l.label().to_string(),
            }
        } else {
            name.trim().chars().take(64).collect()
        };
        models.push(Model {
            id: id.clone(),
            name,
            created,
            look,
            embeddings: got,
        });
        self.store.save_models(uid, &models)?;
        Ok(id)
    }

    /// Show the camera and the live match without saving anything, until `timeout` or `cancel`.
    /// `hint` gets text such as "Move closer" or "Matches Glasses 0.81". Returns the best match seen, if any.
    pub fn preview(
        &self,
        uid: u32,
        timeout: Duration,
        cancel: &AtomicBool,
        hint: &mut dyn FnMut(&str),
        frame: &mut dyn FnMut(&FrameView),
    ) -> Result<Option<(f32, String)>, String> {
        let deadline = Instant::now() + timeout;
        let models = self.store.models(uid)?;
        let threshold = self.store.settings().threshold as f32;
        let mut slot = self
            .lock(Instant::now() + Duration::from_secs(5))
            .ok_or("the camera is busy")?;
        self.load(&mut slot)?;
        let path = camera::find().ok_or("no IR camera")?;
        let mut cam = Camera::open(&path).map_err(|e| format!("camera: {e}"))?;
        let rec = &mut slot.as_mut().unwrap().rec;
        let mut pace = Pacer::default();
        let mut best: Option<(f32, String)> = None;
        let mut last_hint = String::new();
        let mut err = None;
        let r = camera::pairs(&mut cam, deadline, |p| {
            if cancel.load(Ordering::Relaxed) {
                return false;
            }
            if !pace.due() {
                return true;
            }
            let seen = match rec.analyse(&p.lit, MIN_SCORE) {
                Ok(s) => s,
                Err(e) => {
                    err = Some(e);
                    return false;
                }
            };
            let mut score = -1.0;
            let h = match &seen {
                None => "Look at the camera".to_string(),
                Some(s) if s.face.w < MIN_FACE_W => "Move closer".into(),
                Some(s) if !runtime::lit_by_emitter(&p.lit, &p.dark, &s.face) => {
                    "Face the camera".into()
                }
                Some(s) => match store::best_match(&models, &s.embedding) {
                    None => "No face enrolled yet".into(),
                    Some((sc, id)) => {
                        score = sc as f64;
                        let name = models
                            .iter()
                            .find(|m| m.id == id)
                            .map_or("", |m| m.name.as_str());
                        if best.as_ref().is_none_or(|b| sc > b.0) && sc >= threshold {
                            best = Some((sc, id.clone()));
                        }
                        if sc >= threshold {
                            format!("Matches {name} {sc:.2}")
                        } else {
                            format!("No match {sc:.2}")
                        }
                    }
                },
            };
            frame(&FrameView::new(
                &p.lit,
                seen.as_ref().map(|s| &s.face),
                score,
            ));
            if h != last_hint {
                hint(&h);
                last_hint = h;
            }
            true
        });
        drop(cam);
        self.done(&mut slot);
        if let Some(e) = err.or(r.err().map(|e| e.to_string())) {
            return Err(e);
        }
        Ok(best)
    }

    pub fn rename(&self, uid: u32, id: &str, name: &str) -> Result<(), String> {
        let mut models = self.store.models(uid)?;
        let m = models
            .iter_mut()
            .find(|m| m.id == id)
            .ok_or("no such face model")?;
        m.name = name.trim().chars().take(64).collect();
        self.store.save_models(uid, &models)
    }

    /// Say which look a face was enrolled with (a version-1 face whose name did not tell).
    pub fn set_look(&self, uid: u32, id: &str, look: Look) -> Result<(), String> {
        let mut models = self.store.models(uid)?;
        models
            .iter_mut()
            .find(|m| m.id == id)
            .ok_or("no such face model")?
            .look = look;
        self.store.save_models(uid, &models)
    }

    pub fn remove(&self, uid: u32, id: &str) -> Result<(), String> {
        let mut models = self.store.models(uid)?;
        let before = models.len();
        models.retain(|m| m.id != id);
        if models.len() == before {
            return Err("no such face model".into());
        }
        self.store.save_models(uid, &models)
    }

    pub fn settings(&self) -> Settings {
        self.store.settings()
    }
}

fn new_id() -> String {
    let mut b = [0u8; 6];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        let _ = f.read_exact(&mut b);
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// A camera frame for the settings window: the lit IR frame halved (320×200 grey), the face box in that scale
/// (all 0 when no face), and the match score (−1 when not computed).
pub struct FrameView {
    pub width: u32,
    pub height: u32,
    pub grey: Vec<u8>,
    pub face: (u32, u32, u32, u32),
    pub score: f64,
}

impl FrameView {
    pub fn new(lit: &[u8], face: Option<&crate::yunet::Face>, score: f64) -> FrameView {
        let (w, h) = (camera::W / 2, camera::H / 2);
        let mut grey = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = 2 * y * camera::W + 2 * x;
                let sum = lit[i] as u32
                    + lit[i + 1] as u32
                    + lit[i + camera::W] as u32
                    + lit[i + camera::W + 1] as u32;
                grey[y * w + x] = (sum / 4) as u8;
            }
        }
        let face = face.map_or((0, 0, 0, 0), |f| {
            let c = |v: f32| (v.max(0.0) / 2.0) as u32;
            (c(f.x), c(f.y), c(f.w), c(f.h))
        });
        FrameView {
            width: w as u32,
            height: h as u32,
            grey,
            face,
            score,
        }
    }
}

/// About 8 frames a second.
#[derive(Default)]
struct Pacer(Option<Instant>);

impl Pacer {
    fn due(&mut self) -> bool {
        let now = Instant::now();
        if self
            .0
            .is_some_and(|t| now.duration_since(t) < Duration::from_millis(125))
        {
            return false;
        }
        self.0 = Some(now);
        true
    }
}

/// Return freed heap pages to the system after unloading.
fn give_back() {
    // SAFETY: malloc_trim has no preconditions.
    unsafe {
        libc::malloc_trim(0);
    }
}
