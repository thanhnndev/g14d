//! Enrolled faces and settings of the face service, under its state directory (`/var/lib/g14d/face`, root 0700).
//! A user's file `<uid>.tpl` (0600) holds only embeddings (128 floats each), never images.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Version 1: no look. Still read; every save writes version 2.
const MAGIC_V1: &[u8; 10] = b"G14FTPL1\n\0";
/// Version 2: one look byte per face after `created`.
const MAGIC: &[u8; 10] = b"G14FTPL2\n\0";
pub const DIM: usize = 128;
/// Faces one user may enroll (each look is one face).
pub const MAX_MODELS: usize = 5;

/// How the face looked while it was enrolled. A face enrolled with glasses matches a face without them worse
/// (measured 2026-12-14: p50 0.61–0.67 against 0.69–0.80), so each look is enrolled as its own face and matching
/// takes the best score over all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Look {
    #[default]
    Other,
    Glasses,
    NoGlasses,
}

impl Look {
    pub fn code(self) -> u8 {
        match self {
            Look::Other => 0,
            Look::Glasses => 1,
            Look::NoGlasses => 2,
        }
    }

    pub fn from_code(c: u8) -> Look {
        match c {
            1 => Look::Glasses,
            2 => Look::NoGlasses,
            _ => Look::Other,
        }
    }

    /// The word used on D-Bus and the command line: `glasses`, `no-glasses` or `other`.
    pub fn key(self) -> &'static str {
        match self {
            Look::Other => "other",
            Look::Glasses => "glasses",
            Look::NoGlasses => "no-glasses",
        }
    }

    pub fn parse(s: &str) -> Option<Look> {
        match s.trim().to_lowercase().replace([' ', '_'], "-").as_str() {
            "" | "other" => Some(Look::Other),
            "glasses" | "kinh" | "kính" => Some(Look::Glasses),
            "no-glasses" | "noglasses" | "without-glasses" | "khong-kinh" | "không-kính" => {
                Some(Look::NoGlasses)
            }
            _ => None,
        }
    }

    /// Default name of a face of this look.
    pub fn label(self) -> &'static str {
        match self {
            Look::Other => "Face",
            Look::Glasses => "Glasses",
            Look::NoGlasses => "No glasses",
        }
    }

    /// A version-1 face has no look: guess it from its name ("Glasses", "No glasses", "Không kính", …).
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

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub created: u64,
    pub look: Look,
    pub embeddings: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Cosine similarity a face must reach (SFace). Not yet measured against other people: see docs §6.
    pub threshold: f64,
    pub timeout_ms: u32,
    /// Keep the models loaded this long after the last attempt (0: unload at once).
    pub warm_minutes: u32,
    /// Unlock the lock screen (logind `Unlock`) when the session's owner is seen after a key press, touch or resume.
    pub lock_screen: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            threshold: 0.5,
            timeout_ms: 2500,
            warm_minutes: 0,
            lock_screen: true,
        }
    }
}

impl Settings {
    pub fn check(&self) -> Result<(), String> {
        if !(0.3..=0.95).contains(&self.threshold) {
            return Err("threshold must be within 0.3..0.95".into());
        }
        if !(500..=10_000).contains(&self.timeout_ms) {
            return Err("timeout_ms must be within 500..10000".into());
        }
        if self.warm_minutes > 120 {
            return Err("warm_minutes must be at most 120".into());
        }
        Ok(())
    }
}

pub struct Store {
    dir: PathBuf,
}

fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    let tmp = path.with_extension("tmp");
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    std::fs::rename(&tmp, path)
}

impl Store {
    pub fn open(dir: &Path) -> std::io::Result<Store> {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)?;
        Ok(Store {
            dir: dir.to_path_buf(),
        })
    }

    fn user_file(&self, uid: u32) -> PathBuf {
        self.dir.join(format!("{uid}.tpl"))
    }

    pub fn models(&self, uid: u32) -> Result<Vec<Model>, String> {
        let p = self.user_file(uid);
        let b = match std::fs::read(&p) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("{}: {e}", p.display())),
        };
        decode(&b).ok_or_else(|| format!("{} is damaged", p.display()))
    }

    pub fn save_models(&self, uid: u32, models: &[Model]) -> Result<(), String> {
        let p = self.user_file(uid);
        if models.is_empty() {
            return match std::fs::remove_file(&p) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
                _ => Ok(()),
            };
        }
        write_private(&p, &encode(models)).map_err(|e| format!("{}: {e}", p.display()))
    }

    pub fn settings(&self) -> Settings {
        let mut s = Settings::default();
        if let Ok(text) = std::fs::read_to_string(self.dir.join("settings")) {
            let kv: BTreeMap<&str, &str> = text
                .lines()
                .filter_map(|l| l.split_once('='))
                .map(|(k, v)| (k.trim(), v.trim()))
                .collect();
            if let Some(v) = kv.get("threshold").and_then(|v| v.parse().ok()) {
                s.threshold = v;
            }
            if let Some(v) = kv.get("timeout_ms").and_then(|v| v.parse().ok()) {
                s.timeout_ms = v;
            }
            if let Some(v) = kv.get("warm_minutes").and_then(|v| v.parse().ok()) {
                s.warm_minutes = v;
            }
            if let Some(v) = kv.get("lock_screen").and_then(|v| v.parse().ok()) {
                s.lock_screen = v;
            }
        }
        if s.check().is_err() {
            Settings::default()
        } else {
            s
        }
    }

    pub fn save_settings(&self, s: &Settings) -> Result<(), String> {
        s.check()?;
        let text = format!(
            "# written by g14d-faced\nthreshold = {}\ntimeout_ms = {}\nwarm_minutes = {}\nlock_screen = {}\n",
            s.threshold, s.timeout_ms, s.warm_minutes, s.lock_screen
        );
        write_private(&self.dir.join("settings"), text.as_bytes()).map_err(|e| e.to_string())
    }
}

/// Best cosine of `e` against every embedding of every model: (score, model id).
pub fn best_match(models: &[Model], e: &[f32]) -> Option<(f32, String)> {
    models
        .iter()
        .flat_map(|m| {
            m.embeddings
                .iter()
                .map(move |t| (crate::sface::cosine(t, e), m.id.clone()))
        })
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
}

fn put_str(v: &mut Vec<u8>, s: &str) {
    v.extend((s.len() as u32).to_le_bytes());
    v.extend(s.as_bytes());
}

fn encode(models: &[Model]) -> Vec<u8> {
    let mut v = MAGIC.to_vec();
    v.extend((models.len() as u32).to_le_bytes());
    for m in models {
        put_str(&mut v, &m.id);
        put_str(&mut v, &m.name);
        v.extend(m.created.to_le_bytes());
        v.push(m.look.code());
        v.extend((m.embeddings.len() as u32).to_le_bytes());
        for e in &m.embeddings {
            for x in e {
                v.extend(x.to_le_bytes());
            }
        }
    }
    v
}

fn decode(b: &[u8]) -> Option<Vec<Model>> {
    let (v2, mut r) = match b.strip_prefix(MAGIC.as_slice()) {
        Some(r) => (true, r),
        None => (false, b.strip_prefix(MAGIC_V1.as_slice())?),
    };
    let mut take = |n: usize| -> Option<&[u8]> {
        let (a, rest) = r.split_at_checked(n)?;
        r = rest;
        Some(a)
    };
    let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap()) as usize;
    let n = u32_(take(4)?);
    let mut out = Vec::new();
    for _ in 0..n {
        let l = u32_(take(4)?);
        let id = String::from_utf8(take(l)?.to_vec()).ok()?;
        let l = u32_(take(4)?);
        let name = String::from_utf8(take(l)?.to_vec()).ok()?;
        let created = u64::from_le_bytes(take(8)?.try_into().unwrap());
        let look = if v2 {
            Look::from_code(take(1)?[0])
        } else {
            Look::from_name(&name)
        };
        let k = u32_(take(4)?);
        let mut embeddings = Vec::new();
        for _ in 0..k {
            embeddings.push(
                take(DIM * 4)?
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            );
        }
        out.push(Model {
            id,
            name,
            created,
            look,
            embeddings,
        });
    }
    r.is_empty().then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_settings() {
        let dir = std::env::temp_dir().join(format!("g14face-store-{}", std::process::id()));
        let s = Store::open(&dir).unwrap();
        assert!(s.models(1000).unwrap().is_empty());
        let m = vec![Model {
            id: "a1".into(),
            name: "Kính".into(),
            created: 7,
            look: Look::Glasses,
            embeddings: vec![vec![0.5; DIM], vec![-1.0; DIM]],
        }];
        s.save_models(1000, &m).unwrap();
        assert_eq!(s.models(1000).unwrap(), m);
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(dir.join("1000.tpl"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        assert_eq!(best_match(&m, &vec![1.0; DIM]).unwrap().1, "a1");
        assert_eq!(s.settings(), Settings::default());
        let t = Settings {
            threshold: 0.6,
            timeout_ms: 3000,
            warm_minutes: 5,
            lock_screen: false,
        };
        s.save_settings(&t).unwrap();
        assert_eq!(s.settings(), t);
        assert!(
            s.save_settings(&Settings {
                threshold: 0.1,
                ..t
            })
            .is_err()
        );
        s.save_models(1000, &[]).unwrap();
        assert!(s.models(1000).unwrap().is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn version_1_files_still_load() {
        // a version-1 file as g14d-face 0.0.1 wrote it: no look byte, the look comes from the name
        let mut v = MAGIC_V1.to_vec();
        v.extend(2u32.to_le_bytes());
        for (id, name) in [("a1", "Glasses"), ("b2", "Không kính")] {
            put_str(&mut v, id);
            put_str(&mut v, name);
            v.extend(9u64.to_le_bytes());
            v.extend(1u32.to_le_bytes());
            v.extend([0u8; DIM * 4]);
        }
        let m = decode(&v).unwrap();
        assert_eq!(m[0].look, Look::Glasses);
        assert_eq!(m[1].look, Look::NoGlasses);
        assert_eq!(m[1].embeddings, vec![vec![0.0; DIM]]);
        // saved again as version 2, unchanged
        let e = encode(&m);
        assert!(e.starts_with(MAGIC));
        assert_eq!(decode(&e).unwrap(), m);
        // damaged: a truncated file or a stray byte is refused
        assert!(decode(&v[..v.len() - 1]).is_none());
        let mut extra = v.clone();
        extra.push(0);
        assert!(decode(&extra).is_none());
    }

    #[test]
    fn looks() {
        assert_eq!(Look::from_name("No glasses"), Look::NoGlasses);
        assert_eq!(Look::from_name("Face 1"), Look::Other);
        assert_eq!(Look::from_name("Sunglasses"), Look::Other);
        assert_eq!(Look::parse("no glasses"), Some(Look::NoGlasses));
        assert_eq!(Look::parse("bogus"), None);
        for l in [Look::Other, Look::Glasses, Look::NoGlasses] {
            assert_eq!(Look::from_code(l.code()), l);
            assert_eq!(Look::parse(l.key()), Some(l));
        }
        // the best score over both looks wins
        let mk = |id: &str, look, x: f32| Model {
            id: id.into(),
            name: String::new(),
            created: 0,
            look,
            embeddings: vec![(0..DIM).map(|i| if i == 0 { 1.0 } else { x }).collect()],
        };
        let m = vec![mk("g", Look::Glasses, 0.0), mk("n", Look::NoGlasses, 0.2)];
        let probe: Vec<f32> = (0..DIM).map(|i| if i == 0 { 1.0 } else { 0.2 }).collect();
        assert_eq!(best_match(&m, &probe).unwrap().1, "n");
    }
}
