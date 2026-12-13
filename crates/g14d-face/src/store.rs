//! Enrolled faces and settings of the face service, under its state directory (`/var/lib/g14d/face`, root 0700).
//! A user's file `<uid>.tpl` (0600) holds only embeddings (128 floats each), never images.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 10] = b"G14FTPL1\n\0";
pub const DIM: usize = 128;

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub created: u64,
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
    let mut r = b.strip_prefix(MAGIC.as_slice())?;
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
}
