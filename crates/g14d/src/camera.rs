//! "G14 Camera": a virtual webcam with background blur, automatic framing and portrait light,
//! the person found on the NPU. The work is done by a child process `g14d-camera`
//! (crate g14d-camera), which sleeps until an application reads the v4l2loopback device. Served on the bus as
//! `dev.thanhnn.G14d1.Camera`.
//!
//! Settings go to the child as `key=value` lines on its stdin (which is also how it notices that the daemon is gone);
//! it reports through `$XDG_RUNTIME_DIR/g14d/camera/status` and shows a live picture on the socket `preview` beside it.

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
}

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
        }
    }

    fn running(&mut self) -> bool {
        self.child
            .as_mut()
            .is_some_and(|c| matches!(c.try_wait(), Ok(None)))
    }

    /// Start the child if it should run and does not; records the error otherwise.
    pub fn ensure_running(&mut self) {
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
