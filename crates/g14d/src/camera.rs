//! "G14 Camera": a virtual webcam with background blur, automatic framing and portrait light,
//! the person found on the NPU. The work is done by a child process `g14d-camera`
//! (crate g14d-camera), which sleeps until an application reads the v4l2loopback device. Served on the bus as
//! `dev.thanhnn.G14d1.Camera`.
//!
//! Settings go to the child as `key=value` lines on its stdin (which is also how it notices that the daemon is gone);
//! it reports through `$XDG_RUNTIME_DIR/g14d/camera/status` and shows a live picture on the socket `preview` beside it.

use crate::browsers::{self, Profile};
use crate::config::{self, CameraSettings};
use crate::mic::parse_status;
use crate::speaker::die_with_parent;
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};
use zbus::{fdo, interface};

/// Name of the v4l2loopback device (`card_label`).
const DEVICE: &str = "G14 Camera";
pub const NO_DEVICE: &str = "no \"G14 Camera\" video device: the v4l2loopback kernel module is not loaded (docs/studio-effects.md)";

/// What the user chose (state file keys `camera.*`).
#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    pub blur: bool,
    /// 0–1.
    pub strength: f64,
    /// Without the NPU: blur the whole picture instead of showing it as it is.
    pub private: bool,
    /// Keep the head in the middle.
    pub framing: bool,
    /// Light the person, and how much (0–1).
    pub light: bool,
    pub light_strength: f64,
    /// Swap left and right.
    pub mirror: bool,
    /// `/dev/videoN` of the webcam; empty: the built-in colour camera.
    pub input: String,
}

impl Choice {
    pub fn from_state(m: &BTreeMap<String, String>) -> Self {
        let on = |k: &str, d: bool| m.get(k).map_or(d, |v| v == "true");
        let part = |k: &str| {
            m.get(k)
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .map_or(0.5, |v| v.clamp(0.0, 1.0))
        };
        Self {
            blur: on("camera.blur", true),
            strength: part("camera.strength"),
            framing: on("camera.framing", false),
            light: on("camera.light", false),
            light_strength: part("camera.light_strength"),
            mirror: on("camera.mirror", false),
            private: on("camera.private", false),
            input: m.get("camera.input_device").cloned().unwrap_or_default(),
        }
    }

    /// The child's settings, one per line.
    pub fn lines(&self) -> String {
        format!(
            "blur={}\nstrength={}\nframing={}\nlight={}\nlight_strength={}\nmirror={}\nfallback={}\ninput={}\n",
            self.blur,
            self.strength,
            self.framing,
            self.light,
            self.light_strength,
            self.mirror,
            if self.private { "blur" } else { "plain" },
            self.input
        )
    }
}

/// (device path, name) of the capture nodes that can be the input.
fn inputs(sys: &Path) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = fs::read_dir(sys)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let read = |f: &str| fs::read_to_string(e.path().join(f)).ok();
            let name = read("name")?.trim().to_string();
            let first = read("index")?.trim() == "0";
            let dev = format!("/dev/{}", e.file_name().to_string_lossy());
            (first && name != DEVICE && !name.contains("IR ")).then_some((dev, name))
        })
        .collect();
    v.sort();
    v
}

const SYS: &str = "/sys/class/video4linux";

fn output() -> Option<String> {
    fs::read_dir(SYS).ok()?.flatten().find_map(|e| {
        let name = fs::read_to_string(e.path().join("name")).ok()?;
        (name.trim() == DEVICE).then(|| format!("/dev/{}", e.file_name().to_string_lossy()))
    })
}

pub struct Camera {
    pub settings: CameraSettings,
    pub choice: Choice,
    child: Option<Child>,
    dir: PathBuf,
    state_path: PathBuf,
    last_error: String,
    /// "G14 Camera" first in the browsers (state `camera.make_default`).
    pub make_default: bool,
    /// Profile directory → its camera list before ("none": it had none), state `camera.default_previous.<dir>`.
    previous: BTreeMap<PathBuf, String>,
    /// Profiles whose browser was running: written once it has quit.
    waiting: Vec<Profile>,
    browser_error: String,
    /// (home, config home): where the browsers' profiles are.
    homes: (PathBuf, PathBuf),
}

const PREVIOUS: &str = "camera.default_previous.";

impl Camera {
    pub fn new(
        settings: CameraSettings,
        state: &BTreeMap<String, String>,
        runtime_dir: PathBuf,
        state_path: PathBuf,
    ) -> Self {
        Self {
            settings,
            choice: Choice::from_state(state),
            child: None,
            dir: runtime_dir.join("camera"),
            state_path,
            last_error: String::new(),
            make_default: state
                .get("camera.make_default")
                .is_some_and(|v| v == "true"),
            previous: state
                .iter()
                .filter_map(|(k, v)| Some((PathBuf::from(k.strip_prefix(PREVIOUS)?), v.clone())))
                .collect(),
            waiting: Vec::new(),
            browser_error: String::new(),
            homes: {
                let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
                let config = std::env::var_os("XDG_CONFIG_HOME")
                    .map_or_else(|| home.join(".config"), PathBuf::from);
                (home, config)
            },
        }
    }

    /// Put "G14 Camera" first in every browser profile (or the lists before back, when off); profiles of running
    /// browsers wait for them to quit.
    pub fn apply_browsers(&mut self) {
        self.waiting.clear();
        self.browser_error.clear();
        for p in browsers::profiles(&self.homes.0, &self.homes.1) {
            self.apply_profile(p);
        }
    }

    /// Write the profiles that waited and whose browser has quit since. Nothing to do (no file access) when none waits.
    pub fn retry_browsers(&mut self) {
        for p in std::mem::take(&mut self.waiting) {
            self.apply_profile(p);
        }
    }

    fn apply_profile(&mut self, p: Profile) {
        if !self.make_default && !self.previous.contains_key(&p.dir) {
            return;
        }
        if browsers::running(&p.root) {
            self.waiting.push(p);
            return;
        }
        if let Err(e) = self.write_profile(&p) {
            let e = format!("{} ({}): {e}", p.browser, p.dir.display());
            eprintln!("g14d: {e}");
            self.browser_error = e;
        }
    }

    fn write_profile(&mut self, p: &Profile) -> Result<(), String> {
        let text = fs::read_to_string(p.prefs()).map_err(|e| e.to_string())?;
        let key = format!("{PREVIOUS}{}", p.dir.display());
        let save = |e: io::Error| format!("saving {}: {e}", self.state_path.display());
        if self.make_default {
            let Some(new) = browsers::put_first(&text)? else {
                return Ok(());
            };
            if !self.previous.contains_key(&p.dir) {
                let before = browsers::ranking(&text)?.unwrap_or_else(|| "none".into());
                config::set_state(&self.state_path, &key, &before).map_err(save)?;
                self.previous.insert(p.dir.clone(), before);
            }
            browsers::write(&p.prefs(), &new).map_err(|e| e.to_string())?;
            eprintln!(
                "g14d: {DEVICE} first in {} ({})",
                p.browser,
                p.dir.display()
            );
        } else if let Some(before) = self.previous.get(&p.dir).cloned() {
            let before = (before != "none").then_some(before.as_str());
            if let Some(new) = browsers::restore(&text, before)? {
                browsers::write(&p.prefs(), &new).map_err(|e| e.to_string())?;
                eprintln!(
                    "g14d: camera order before g14d back in {} ({})",
                    p.browser,
                    p.dir.display()
                );
            }
            config::remove_state(&self.state_path, &key).map_err(save)?;
            self.previous.remove(&p.dir);
        }
        Ok(())
    }

    /// (browser, what it does now) for each browser found: `first`, `waiting` (runs: written when it quits), `own`
    /// (its own order), or an error.
    pub fn browser_status(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        for p in browsers::profiles(&self.homes.0, &self.homes.1) {
            let state = if self.waiting.contains(&p) {
                "waiting"
            } else if fs::read_to_string(p.prefs())
                .ok()
                .and_then(|t| browsers::ranking(&t).ok().flatten())
                .is_some_and(|l| {
                    l.starts_with(&format!("[{}", g14d_core::json::quote(browsers::LABEL)))
                })
            {
                "first"
            } else {
                "own"
            };
            match out.iter_mut().find(|(b, _)| b == p.browser) {
                // one profile still waiting, or not first, decides for the browser
                Some((_, s)) if s == "first" => *s = state.into(),
                Some(_) => {}
                None => out.push((p.browser.into(), state.into())),
            }
        }
        if !self.browser_error.is_empty() {
            out.push(("error".into(), self.browser_error.clone()));
        }
        out
    }

    fn running(&mut self) -> bool {
        self.child
            .as_mut()
            .is_some_and(|c| matches!(c.try_wait(), Ok(None)))
    }

    /// Start the child if it should run and does not; records the error otherwise.
    pub fn ensure_running(&mut self) {
        self.retry_browsers();
        if !self.settings.run || self.running() {
            return;
        }
        if self.child.take().is_some() {
            eprintln!("g14d: {DEVICE} stopped, restarting");
        }
        let error = match output() {
            None => NO_DEVICE.to_string(),
            Some(dev) => match self.start(&dev) {
                Ok(c) => {
                    eprintln!("g14d: {DEVICE} ready on {dev}");
                    self.child = Some(c);
                    String::new()
                }
                Err(e) => format!("{}: {e}", self.settings.program.display()),
            },
        };
        if !error.is_empty() && error != self.last_error {
            eprintln!("g14d: {error}");
        }
        self.last_error = error;
    }

    fn start(&self, dev: &str) -> io::Result<Child> {
        fs::create_dir_all(&self.dir)?;
        let status = self.dir.join("status");
        let _ = fs::remove_file(&status);
        let mut cmd = Command::new(&self.settings.program);
        cmd.args(["--output", dev, "--size", &self.settings.size, "--status"])
            .arg(&status)
            .arg("--preview")
            .arg(self.preview())
            .args(self.choice.lines().lines())
            .stdin(Stdio::piped())
            .stdout(Stdio::null());
        die_with_parent(&mut cmd);
        cmd.spawn()
    }

    fn preview(&self) -> PathBuf {
        self.dir.join("preview")
    }

    fn apply(&mut self) -> Result<(), String> {
        let lines = self.choice.lines();
        match self.child.as_mut().and_then(|c| c.stdin.as_mut()) {
            Some(i) => i
                .write_all(lines.as_bytes())
                .map_err(|e| format!("{DEVICE}: {e}")),
            None => Ok(()),
        }
    }

    fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        self.apply()?;
        config::set_state(&self.state_path, key, value)
            .map_err(|e| format!("saving {}: {e}", self.state_path.display()))
    }

    fn status(&mut self) -> BTreeMap<String, String> {
        if !self.running() {
            return BTreeMap::new();
        }
        fs::read_to_string(self.dir.join("status"))
            .map(|t| parse_status(&t))
            .unwrap_or_default()
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            // End of stdin asks it to stop.
            drop(c.stdin.take());
            let _ = c.wait();
        }
    }
}

/// `dev.thanhnn.G14d1.Camera`.
pub struct CameraIface(pub Arc<Mutex<Camera>>);

impl CameraIface {
    fn lock(&self) -> MutexGuard<'_, Camera> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }
}

#[interface(name = "dev.thanhnn.G14d1.Camera")]
impl CameraIface {
    /// (device path, name) of the webcams that can be the input.
    fn input_devices(&self) -> Vec<(String, String)> {
        inputs(Path::new(SYS))
    }

    /// Numbers of the last second the camera was on (`fps`, `lost`, `old_mask`, `added_ms_p50`, `npu_ms_p50` …);
    /// empty while it is off.
    fn stats(&self) -> BTreeMap<String, f64> {
        self.lock()
            .status()
            .into_iter()
            .filter_map(|(k, v)| Some((k, v.parse().ok()?)))
            .collect()
    }

    #[zbus(property)]
    fn blur(&self) -> bool {
        self.lock().choice.blur
    }

    #[zbus(property)]
    fn set_blur(&self, v: bool) -> fdo::Result<()> {
        let mut c = self.lock();
        c.choice.blur = v;
        c.set("camera.blur", &v.to_string())
            .map_err(fdo::Error::Failed)
    }

    /// 0–1.
    #[zbus(property)]
    fn strength(&self) -> f64 {
        self.lock().choice.strength
    }

    #[zbus(property)]
    fn set_strength(&self, v: f64) -> fdo::Result<()> {
        if !v.is_finite() {
            return Err(fdo::Error::InvalidArgs("strength must be a number".into()));
        }
        let mut c = self.lock();
        let v = v.clamp(0.0, 1.0);
        c.choice.strength = v;
        c.set("camera.strength", &v.to_string())
            .map_err(fdo::Error::Failed)
    }

    /// Keep the head in the middle of the picture (digital zoom and pan).
    #[zbus(property)]
    fn framing(&self) -> bool {
        self.lock().choice.framing
    }

    #[zbus(property)]
    fn set_framing(&self, v: bool) -> fdo::Result<()> {
        let mut c = self.lock();
        c.choice.framing = v;
        c.set("camera.framing", &v.to_string())
            .map_err(fdo::Error::Failed)
    }

    /// Portrait light: brighten the person.
    #[zbus(property)]
    fn light(&self) -> bool {
        self.lock().choice.light
    }

    #[zbus(property)]
    fn set_light(&self, v: bool) -> fdo::Result<()> {
        let mut c = self.lock();
        c.choice.light = v;
        c.set("camera.light", &v.to_string())
            .map_err(fdo::Error::Failed)
    }

    /// 0–1.
    #[zbus(property)]
    fn light_strength(&self) -> f64 {
        self.lock().choice.light_strength
    }

    #[zbus(property)]
    fn set_light_strength(&self, v: f64) -> fdo::Result<()> {
        if !v.is_finite() {
            return Err(fdo::Error::InvalidArgs("strength must be a number".into()));
        }
        let mut c = self.lock();
        let v = v.clamp(0.0, 1.0);
        c.choice.light_strength = v;
        c.set("camera.light_strength", &v.to_string())
            .map_err(fdo::Error::Failed)
    }

    /// Swap left and right, for the applications too.
    #[zbus(property)]
    fn mirror(&self) -> bool {
        self.lock().choice.mirror
    }

    #[zbus(property)]
    fn set_mirror(&self, v: bool) -> fdo::Result<()> {
        let mut c = self.lock();
        c.choice.mirror = v;
        c.set("camera.mirror", &v.to_string())
            .map_err(fdo::Error::Failed)
    }

    /// When the NPU cannot find the person: blur everything (true) or show the plain picture (false).
    #[zbus(property)]
    fn private(&self) -> bool {
        self.lock().choice.private
    }

    #[zbus(property)]
    fn set_private(&self, v: bool) -> fdo::Result<()> {
        let mut c = self.lock();
        c.choice.private = v;
        c.set("camera.private", &v.to_string())
            .map_err(fdo::Error::Failed)
    }

    /// Device path of the webcam; empty: the built-in colour camera.
    #[zbus(property)]
    fn input_device(&self) -> String {
        self.lock().choice.input.clone()
    }

    #[zbus(property)]
    fn set_input_device(&self, v: String) -> fdo::Result<()> {
        if !v.is_empty() && !inputs(Path::new(SYS)).iter().any(|i| i.0 == v) {
            return Err(fdo::Error::InvalidArgs(format!("no webcam `{v}`")));
        }
        let mut c = self.lock();
        c.choice.input = v.clone();
        c.set("camera.input_device", &v).map_err(fdo::Error::Failed)
    }

    /// Make "G14 Camera" the camera browsers (Edge, Chrome, Chromium, Brave, Vivaldi) pick first, in every profile;
    /// a running browser gets it when it is closed. Off: each profile's camera order before is back.
    #[zbus(property)]
    fn make_default(&self) -> bool {
        self.lock().make_default
    }

    #[zbus(property)]
    fn set_make_default(&self, v: bool) -> fdo::Result<()> {
        let mut c = self.lock();
        c.make_default = v;
        config::set_state(&c.state_path, "camera.make_default", &v.to_string())
            .map_err(|e| fdo::Error::Failed(format!("saving {}: {e}", c.state_path.display())))?;
        c.apply_browsers();
        Ok(())
    }

    /// (browser, `first` | `waiting` | `own`) for each browser found; a last (`error`, text) when writing failed.
    #[zbus(property(emits_changed_signal = "false"))]
    fn default_browsers(&self) -> Vec<(String, String)> {
        self.lock().browser_status()
    }

    /// `off` (not running), `idle` (the webcam is closed), `on`, `error`.
    #[zbus(property(emits_changed_signal = "false"))]
    fn state(&self) -> String {
        self.lock()
            .status()
            .remove("state")
            .unwrap_or_else(|| "off".into())
    }

    /// What finds the person now: `npu`, `starting`, `none` (the NPU failed) or `off`.
    #[zbus(property(emits_changed_signal = "false"))]
    fn active_engine(&self) -> String {
        self.lock()
            .status()
            .remove("engine")
            .unwrap_or_else(|| "off".into())
    }

    /// Unix socket with the live picture (g14d_camera::preview). The webcam is on while someone is connected.
    #[zbus(property(emits_changed_signal = "false"))]
    fn preview_socket(&self) -> String {
        let mut c = self.lock();
        if c.running() {
            c.preview().to_string_lossy().into_owned()
        } else {
            String::new()
        }
    }

    /// Starting the process, or the webcam's or the NPU's; empty when none.
    #[zbus(property(emits_changed_signal = "false"))]
    fn last_error(&self) -> String {
        let mut c = self.lock();
        if !c.last_error.is_empty() {
            return c.last_error.clone();
        }
        c.status().remove("error").unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On: each profile gets "G14 Camera" first and its list before is saved; a running browser waits until it quits.
    /// Off: the lists before are back and forgotten. Across a daemon restart the saved lists are read back.
    #[test]
    fn browsers_get_g14_camera_first_and_their_order_back() {
        let t = std::env::temp_dir().join(format!("g14d-camera-default-{}", std::process::id()));
        let _ = fs::remove_dir_all(&t);
        let edge = t.join("config/microsoft-edge");
        let chrome = t.join("config/google-chrome");
        let prefs_edge = edge.join("Profile 1/Preferences");
        let prefs_chrome = chrome.join("Default/Preferences");
        let edge_text =
            r#"{"media":{"video_input":{"user_preference_ranking":["ASUS FHD webcam"]}}}"#;
        let chrome_text = r#"{"profile":{}}"#;
        for (p, text) in [(&prefs_edge, edge_text), (&prefs_chrome, chrome_text)] {
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, text).unwrap();
        }
        // Chrome runs (this process holds its lock)
        std::os::unix::fs::symlink(
            format!("host-{}", std::process::id()),
            chrome.join("SingletonLock"),
        )
        .unwrap();
        let state_path = t.join("state");
        let settings = CameraSettings::from_map(&BTreeMap::new()).unwrap();
        let new = |state: &BTreeMap<String, String>| {
            let mut c = Camera::new(settings.clone(), state, t.join("run"), state_path.clone());
            c.homes = (t.join("home"), t.join("config"));
            c
        };
        let ranking = |p: &Path| browsers::ranking(&fs::read_to_string(p).unwrap()).unwrap();

        let mut c = new(&BTreeMap::new());
        c.make_default = true;
        c.apply_browsers();
        assert_eq!(
            ranking(&prefs_edge).as_deref(),
            Some(r#"["G14 Camera","ASUS FHD webcam"]"#)
        );
        assert_eq!(fs::read_to_string(&prefs_chrome).unwrap(), chrome_text);
        assert_eq!(
            c.browser_status(),
            [
                ("Google Chrome".to_string(), "waiting".to_string()),
                ("Microsoft Edge".to_string(), "first".to_string())
            ]
        );
        c.retry_browsers();
        assert_eq!(fs::read_to_string(&prefs_chrome).unwrap(), chrome_text);
        // Chrome quits: written at the next tick
        fs::remove_file(chrome.join("SingletonLock")).unwrap();
        c.retry_browsers();
        assert_eq!(ranking(&prefs_chrome).as_deref(), Some(r#"["G14 Camera"]"#));
        let saved = config::read(&state_path).unwrap();
        assert_eq!(
            saved[&format!("{PREVIOUS}{}", prefs_edge.parent().unwrap().display())],
            r#"["ASUS FHD webcam"]"#
        );
        assert_eq!(
            saved[&format!("{PREVIOUS}{}", prefs_chrome.parent().unwrap().display())],
            "none"
        );

        // a restarted daemon still knows the lists before; once more on changes nothing
        let mut c = new(&saved);
        c.make_default = true;
        c.apply_browsers();
        assert_eq!(config::read(&state_path).unwrap(), saved);
        c.make_default = false;
        c.apply_browsers();
        assert_eq!(fs::read_to_string(&prefs_edge).unwrap(), edge_text);
        assert_eq!(ranking(&prefs_chrome).as_deref(), Some("[]"));
        assert!(
            !config::read(&state_path)
                .unwrap()
                .keys()
                .any(|k| k.starts_with(PREVIOUS))
        );
        assert_eq!(c.browser_status().len(), 2);
        fs::remove_dir_all(&t).unwrap();
    }

    #[test]
    fn choice_from_state_and_lines() {
        let c = Choice::from_state(&BTreeMap::new());
        assert_eq!(
            c.lines(),
            "blur=true\nstrength=0.5\nframing=false\nlight=false\nlight_strength=0.5\nmirror=false\nfallback=plain\ninput=\n"
        );
        let m = config::parse(
            "camera.blur = false\ncamera.framing = true\ncamera.mirror = true\ncamera.strength = 9\ncamera.private = true\ncamera.input_device = /dev/video4",
        )
        .unwrap();
        assert_eq!(
            Choice::from_state(&m).lines(),
            "blur=false\nstrength=1\nframing=true\nlight=false\nlight_strength=0.5\nmirror=true\nfallback=blur\ninput=/dev/video4\n"
        );
    }

    #[test]
    fn lists_colour_cameras_only() {
        let d = std::env::temp_dir().join(format!("g14d-camera-test-{}", std::process::id()));
        for (n, name, index) in [
            ("video0", "USB webcam", "0"),
            ("video1", "USB webcam", "1"),
            ("video2", "ASUS IR camera", "0"),
            ("video20", DEVICE, "0"),
        ] {
            fs::create_dir_all(d.join(n)).unwrap();
            fs::write(d.join(n).join("name"), format!("{name}\n")).unwrap();
            fs::write(d.join(n).join("index"), format!("{index}\n")).unwrap();
        }
        assert_eq!(inputs(&d), [("/dev/video0".into(), "USB webcam".into())]);
        fs::remove_dir_all(d).unwrap();
    }
}
