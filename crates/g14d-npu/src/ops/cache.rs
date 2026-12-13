//! Build cache of NPU designs, shared by every execution mode: a design is built once (at install time, with the
//! toolchain) into `<root>/<key>/` and only loaded afterwards. The key is FNV-1a over the MLIR, every kernel object
//! (source, object name, defines), the kernel sources and the compiler flags: the same algorithm as
//! [`super::worker::Design::build_key`] (which keeps its own copy for now).
use std::path::{Path, PathBuf};

/// `$G14D_NPU_CACHE`, else `$XDG_DATA_HOME/g14d/npu/designs`, else `~/.local/share/g14d/npu/designs` (what the mic uses).
pub fn root() -> PathBuf {
    if let Some(p) = std::env::var_os("G14D_NPU_CACHE") {
        return PathBuf::from(p);
    }
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .unwrap_or_else(|| PathBuf::from("/nonexistent"))
        .join("g14d/npu/designs")
}

/// One kernel object of a design: compiled from `src` (a name in the sources) to `obj` with `defs`.
#[derive(Debug, Clone)]
pub struct Object {
    pub src: String,
    pub obj: String,
    pub defs: Vec<String>,
}

/// FNV-1a key over what a build produces from.
pub fn key(mlir: &str, objects: &[Object], sources: &[(&str, &str)], flags: &[&str]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |b: &[u8]| {
        for x in b {
            h = (h ^ *x as u64).wrapping_mul(0x100_0000_01b3);
        }
        h = (h ^ 0xff).wrapping_mul(0x100_0000_01b3);
    };
    eat(mlir.as_bytes());
    for o in objects {
        eat(o.src.as_bytes());
        eat(o.obj.as_bytes());
        for d in &o.defs {
            eat(d.as_bytes());
        }
    }
    for (name, text) in sources {
        eat(name.as_bytes());
        eat(text.as_bytes());
    }
    for f in flags {
        eat(f.as_bytes());
    }
    format!("{h:016x}")
}

/// `<root>/<key>/` holding `files`: reused when they are all there, else made by `build(tmp)` (`None`: an error
/// saying it is not built). The build runs in a temporary directory, renamed into place only when complete.
/// Builds a design into the directory it is given.
pub type BuildFn<'a> = &'a dyn Fn(&Path) -> Result<(), String>;

pub fn get(root: &Path, key: &str, files: &[&str], build: Option<BuildFn>) -> Result<PathBuf, String> {
    let dir = root.join(key);
    if files.iter().all(|f| dir.join(f).is_file()) {
        return Ok(dir);
    }
    let build = build.ok_or_else(|| format!("NPU design not built ({})", dir.display()))?;
    let tmp = root.join(format!("{key}.tmp{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    build(&tmp)?;
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    for f in files {
        std::fs::rename(tmp.join(f), dir.join(f)).map_err(|e| format!("{f}: {e}"))?;
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(dir)
}

#[cfg(test)]
mod tests {
    #[test]
    fn get_builds_once() {
        let root = std::env::temp_dir().join(format!("g14d-cache-test-{}", std::process::id()));
        let n = std::cell::Cell::new(0);
        let b = |d: &std::path::Path| {
            n.set(n.get() + 1);
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join("a"), "x").map_err(|e| e.to_string())
        };
        assert!(super::get(&root, "k", &["a"], None).is_err());
        super::get(&root, "k", &["a"], Some(&b)).unwrap();
        super::get(&root, "k", &["a"], Some(&b)).unwrap();
        super::get(&root, "k", &["a"], None).unwrap();
        assert_eq!(n.get(), 1);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
