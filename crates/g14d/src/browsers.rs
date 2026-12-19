//! "G14 Camera" first in Chromium-family browsers (Microsoft Edge, Chrome, Chromium, Brave, Vivaldi).
//!
//! Linux has no system-wide default camera. These browsers open V4L2 devices themselves and order the cameras a page
//! sees, and the one it gets without asking, by a per-profile list of camera names, `media.video_input.
//! user_preference_ranking` in the profile's `Preferences` (what edge://settings/content/camera sets). Without it the
//! real webcam comes first (measured with Edge 143 and Chrome: `ASUS FHD webcam`, then `G14 Camera`); with
//! `G14 Camera` first in it, G14 Camera does. The list is rewritten here with "G14 Camera" first and the rest kept in
//! order; the list before is saved in the daemon's state file and put back when the setting is turned off.
//!
//! A browser writes its `Preferences` from memory while it runs and on exit, so a profile is changed only while its
//! browser is closed: a running browser's profiles wait, and are written once it has quit (checked with the daemon's
//! watch tick, only while something waits). Only the one member changes; the rest of the file stays as written.

use g14d_core::json;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// The camera's name as the browsers show it (the v4l2loopback `card_label`).
pub const LABEL: &str = "G14 Camera";
const RANKING: [&str; 3] = ["media", "video_input", "user_preference_ranking"];

/// (user data directory under `~/.config`, name).
const BROWSERS: [(&str, &str); 9] = [
    ("microsoft-edge", "Microsoft Edge"),
    ("microsoft-edge-beta", "Microsoft Edge Beta"),
    ("microsoft-edge-dev", "Microsoft Edge Dev"),
    ("google-chrome", "Google Chrome"),
    ("google-chrome-beta", "Google Chrome Beta"),
    ("google-chrome-unstable", "Google Chrome Dev"),
    ("chromium", "Chromium"),
    ("BraveSoftware/Brave-Browser", "Brave"),
    ("vivaldi", "Vivaldi"),
];
/// Flatpak id → the user data directory inside `~/.var/app/<id>/config`.
const FLATPAKS: [(&str, &str); 4] = [
    ("com.microsoft.Edge", "microsoft-edge"),
    ("com.google.Chrome", "google-chrome"),
    ("org.chromium.Chromium", "chromium"),
    ("com.brave.Browser", "BraveSoftware/Brave-Browser"),
];

/// One browser profile.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Profile {
    /// The browser's user data directory (holds `SingletonLock` while it runs).
    pub root: PathBuf,
    /// The profile directory (holds `Preferences`).
    pub dir: PathBuf,
    pub browser: &'static str,
}

impl Profile {
    pub fn prefs(&self) -> PathBuf {
        self.dir.join("Preferences")
    }
}

/// Every profile of the browsers above under `config` (`~/.config`) and `home`'s Flatpak data.
pub fn profiles(home: &Path, config: &Path) -> Vec<Profile> {
    let mut roots: Vec<(PathBuf, &'static str)> =
        BROWSERS.iter().map(|(d, n)| (config.join(d), *n)).collect();
    for (id, d) in FLATPAKS {
        let name = BROWSERS
            .iter()
            .find(|(b, _)| *b == d)
            .map_or("Browser", |(_, n)| n);
        roots.push((home.join(".var/app").join(id).join("config").join(d), name));
    }
    let mut out = Vec::new();
    for (root, browser) in roots {
        let Ok(entries) = fs::read_dir(&root) else {
            continue;
        };
        for e in entries.flatten() {
            let dir = e.path();
            if dir.join("Preferences").is_file() {
                out.push(Profile {
                    root: root.clone(),
                    dir,
                    browser,
                });
            }
        }
    }
    out.sort();
    out
}

/// Whether the browser of `root` runs: its `SingletonLock` link (`<host>-<pid>`) names a live process.
pub fn running(root: &Path) -> bool {
    let Ok(target) = fs::read_link(root.join("SingletonLock")) else {
        return false;
    };
    let target = target.to_string_lossy();
    match target
        .rsplit_once('-')
        .and_then(|(_, p)| p.parse::<u32>().ok())
    {
        Some(pid) => Path::new(&format!("/proc/{pid}")).exists(),
        // a lock we cannot read: better wait than write under a running browser
        None => true,
    }
}

/// The camera list of a `Preferences` document, as written there (`None`: no list).
pub fn ranking(prefs: &str) -> Result<Option<String>, String> {
    Ok(json::member_text(prefs, &RANKING)?.map(str::to_string))
}

fn names(list: &str) -> Result<Vec<String>, String> {
    match json::parse(list)? {
        json::Value::Arr(a) => Ok(a
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect()),
        _ => Err("the camera list is not an array".into()),
    }
}

/// `prefs` with `LABEL` first in the camera list and the others after it in their order; `None` when it is first
/// already.
pub fn put_first(prefs: &str) -> Result<Option<String>, String> {
    let now = match ranking(prefs)? {
        Some(l) => names(&l)?,
        None => Vec::new(),
    };
    if now.first().is_some_and(|n| n == LABEL) {
        return Ok(None);
    }
    let list: Vec<String> = std::iter::once(LABEL.to_string())
        .chain(now.into_iter().filter(|n| n != LABEL))
        .map(|n| json::quote(&n))
        .collect();
    json::set_member(prefs, &RANKING, &format!("[{}]", list.join(","))).map(Some)
}

/// `prefs` with the camera list `previous` (as [`ranking`] gave it; `None`: there was none) back, if `LABEL` is still
/// first (else the user chose another camera since: that stays). `None` when nothing changes.
pub fn restore(prefs: &str, previous: Option<&str>) -> Result<Option<String>, String> {
    let now = match ranking(prefs)? {
        Some(l) => names(&l)?,
        None => return Ok(None),
    };
    if now.first().is_none_or(|n| n != LABEL) {
        return Ok(None);
    }
    json::set_member(prefs, &RANKING, previous.unwrap_or("[]")).map(Some)
}

/// Replace `path` with `text` atomically, keeping its permissions (browsers keep `Preferences` private).
pub fn write(path: &Path, text: &str) -> io::Result<()> {
    let perms = fs::metadata(path)?.permissions();
    let tmp = path.with_file_name(".Preferences.g14d");
    fs::write(&tmp, text)?;
    fs::set_permissions(&tmp, perms)?;
    fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EDGE: &str = r#"{"browser":{"x":13441623007879857},"media":{"audio_input":{"user_preference_ranking":["default","G14 Mic"]},"video_input":{"user_preference_ranking":["ASUS FHD webcam"]}},"z":0.0}"#;

    #[test]
    fn puts_g14_camera_first_and_back() {
        let on = put_first(EDGE).unwrap().unwrap();
        assert_eq!(
            ranking(&on).unwrap().as_deref(),
            Some(r#"["G14 Camera","ASUS FHD webcam"]"#)
        );
        // the rest as written (the big number is not rounded), the mic list untouched
        assert_eq!(
            on,
            EDGE.replace(
                r#"["ASUS FHD webcam"]"#,
                r#"["G14 Camera","ASUS FHD webcam"]"#
            )
        );
        assert_eq!(put_first(&on).unwrap(), None);
        let previous = ranking(EDGE).unwrap();
        assert_eq!(restore(&on, previous.as_deref()).unwrap().unwrap(), EDGE);
        // a list where G14 Camera was further down: moved up, not doubled
        let later = EDGE.replace(
            r#"["ASUS FHD webcam"]"#,
            r#"["ASUS FHD webcam","G14 Camera"]"#,
        );
        let on = put_first(&later).unwrap().unwrap();
        assert_eq!(
            ranking(&on).unwrap().as_deref(),
            Some(r#"["G14 Camera","ASUS FHD webcam"]"#)
        );
    }

    #[test]
    fn a_profile_without_a_list_gets_one_and_an_empty_one_back() {
        let fresh = r#"{"profile":{"name":"Person 1"}}"#;
        let on = put_first(fresh).unwrap().unwrap();
        assert_eq!(ranking(&on).unwrap().as_deref(), Some(r#"["G14 Camera"]"#));
        let off = restore(&on, None).unwrap().unwrap();
        assert_eq!(ranking(&off).unwrap().as_deref(), Some("[]"));
    }

    #[test]
    fn the_users_later_choice_stays() {
        let chose = EDGE.replace(
            r#"["ASUS FHD webcam"]"#,
            r#"["ASUS FHD webcam","G14 Camera"]"#,
        );
        assert_eq!(restore(&chose, Some("[]")).unwrap(), None);
        assert!(put_first("not json").is_err());
    }

    #[test]
    fn finds_profiles_and_running_browsers() {
        let t = std::env::temp_dir().join(format!("g14d-browsers-{}", std::process::id()));
        let config = t.join("config");
        let edge = config.join("microsoft-edge");
        for p in ["Default", "Profile 1", "Crashpad"] {
            fs::create_dir_all(edge.join(p)).unwrap();
        }
        fs::write(edge.join("Default/Preferences"), EDGE).unwrap();
        fs::write(edge.join("Profile 1/Preferences"), "{}").unwrap();
        let flat = t.join("home/.var/app/com.google.Chrome/config/google-chrome/Default");
        fs::create_dir_all(&flat).unwrap();
        fs::write(flat.join("Preferences"), "{}").unwrap();
        let found = profiles(&t.join("home"), &config);
        let names: Vec<_> = found
            .iter()
            .map(|p| {
                (
                    p.browser,
                    p.dir.file_name().unwrap().to_string_lossy().into_owned(),
                )
            })
            .collect();
        assert_eq!(
            names,
            [
                ("Microsoft Edge", "Default".to_string()),
                ("Microsoft Edge", "Profile 1".to_string()),
                ("Google Chrome", "Default".to_string())
            ]
        );
        assert!(!running(&edge));
        std::os::unix::fs::symlink(
            format!("host-{}", std::process::id()),
            edge.join("SingletonLock"),
        )
        .unwrap();
        assert!(running(&edge));
        fs::remove_file(edge.join("SingletonLock")).unwrap();
        std::os::unix::fs::symlink("host-999999999", edge.join("SingletonLock")).unwrap();
        assert!(!running(&edge));
        // written in place, private as before
        let prefs = edge.join("Default/Preferences");
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&prefs, fs::Permissions::from_mode(0o600)).unwrap();
        write(&prefs, &put_first(EDGE).unwrap().unwrap()).unwrap();
        assert_eq!(
            fs::metadata(&prefs).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(
            fs::read_to_string(&prefs)
                .unwrap()
                .contains(r#"["G14 Camera","ASUS FHD webcam"]"#)
        );
        fs::remove_dir_all(&t).unwrap();
    }
}
