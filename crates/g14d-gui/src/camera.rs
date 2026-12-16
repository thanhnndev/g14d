//! G14 Camera in the g14d daemon (session bus), and its live picture.
//!
//! Served by the daemon (crates/g14d/src/camera.rs); an older daemon without it gives [`Unavailable::NotInstalled`].

use std::collections::BTreeMap;
use std::io::Read;
use std::os::unix::net::UnixStream;
use std::time::Duration;

use zbus::{Connection, proxy};

use crate::dbus::Unavailable;

#[proxy(
    interface = "dev.thanhnn.G14d1.Camera",
    default_service = "dev.thanhnn.G14d",
    default_path = "/dev/thanhnn/G14d"
)]
trait Camera {
    fn input_devices(&self) -> zbus::Result<Vec<(String, String)>>;
    fn stats(&self) -> zbus::Result<BTreeMap<String, f64>>;
    #[zbus(property)]
    fn blur(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_blur(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn strength(&self) -> zbus::Result<f64>;
    #[zbus(property)]
    fn set_strength(&self, v: f64) -> zbus::Result<()>;
    #[zbus(property)]
    fn framing(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_framing(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn light(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_light(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn light_strength(&self) -> zbus::Result<f64>;
    #[zbus(property)]
    fn set_light_strength(&self, v: f64) -> zbus::Result<()>;
    #[zbus(property)]
    fn mirror(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_mirror(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn private(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_private(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn input_device(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn set_input_device(&self, v: &str) -> zbus::Result<()>;
    #[zbus(property)]
    fn state(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn active_engine(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn preview_socket(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn last_error(&self) -> zbus::Result<String>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct CameraState {
    pub blur: bool,
    /// 0–1.
    pub strength: f64,
    pub framing: bool,
    pub light: bool,
    /// 0–1.
    pub light_strength: f64,
    /// Left and right swapped.
    pub mirror: bool,
    /// Blur everything when the NPU cannot find the person.
    pub private: bool,
    /// Device path; empty: the built-in camera.
    pub input_device: String,
    pub devices: Vec<(String, String)>,
    /// `off`, `idle`, `on`, `error`.
    pub state: String,
    /// `npu`, `starting`, `none`, `off`.
    pub engine: String,
    /// Where the live picture is; empty while the camera process does not run.
    pub socket: String,
    pub error: String,
    pub stats: BTreeMap<String, f64>,
}

impl CameraState {
    /// Can applications use G14 Camera at all?
    pub fn ready(&self) -> bool {
        self.state != "off"
    }
    pub fn summary(&self) -> String {
        match self.state.as_str() {
            "on" => format!("On · {:.0} fps", self.stats.get("fps").unwrap_or(&0.0)),
            "idle" => "Off until an app opens it".into(),
            "error" => "Webcam problem".into(),
            _ => "Not set up".into(),
        }
    }
}

pub async fn load(conn: Connection) -> Result<CameraState, Unavailable> {
    let c = CameraProxy::new(&conn).await.map_err(Unavailable::from)?;
    let f = Unavailable::from;
    Ok(CameraState {
        blur: c.blur().await.map_err(f)?,
        strength: c.strength().await.map_err(f)?,
        framing: c.framing().await.map_err(f)?,
        light: c.light().await.map_err(f)?,
        light_strength: c.light_strength().await.map_err(f)?,
        mirror: c.mirror().await.map_err(f)?,
        private: c.private().await.map_err(f)?,
        input_device: c.input_device().await.map_err(f)?,
        devices: c.input_devices().await.map_err(f)?,
        state: c.state().await.map_err(f)?,
        engine: c.active_engine().await.map_err(f)?,
        socket: c.preview_socket().await.map_err(f)?,
        error: c.last_error().await.map_err(f)?,
        stats: c.stats().await.map_err(f)?,
    })
}

#[derive(Debug, Clone)]
pub enum CameraWrite {
    Blur(bool),
    Strength(f64),
    Framing(bool),
    Light(bool),
    LightStrength(f64),
    Mirror(bool),
    Private(bool),
    InputDevice(String),
}

pub async fn apply(conn: Connection, w: CameraWrite) -> Result<(), String> {
    let c = CameraProxy::new(&conn).await.map_err(|e| e.to_string())?;
    match w {
        CameraWrite::Blur(v) => c.set_blur(v).await,
        CameraWrite::Strength(v) => c.set_strength(v.clamp(0.0, 1.0)).await,
        CameraWrite::Framing(v) => c.set_framing(v).await,
        CameraWrite::Light(v) => c.set_light(v).await,
        CameraWrite::LightStrength(v) => c.set_light_strength(v.clamp(0.0, 1.0)).await,
        CameraWrite::Mirror(v) => c.set_mirror(v).await,
        CameraWrite::Private(v) => c.set_private(v).await,
        CameraWrite::InputDevice(v) => c.set_input_device(&v).await,
    }
    .map_err(|e| format!("Camera: {e}"))
}

/// One picture of the live view.
#[derive(Debug, Clone)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Read pictures from the preview socket until it ends or `show` returns false. The webcam is on meanwhile.
pub fn watch(socket: &str, mut show: impl FnMut(Frame) -> bool) -> std::io::Result<()> {
    let mut s = UnixStream::connect(socket)?;
    // The webcam takes up to a second to start; longer than this without a picture is a failure.
    s.set_read_timeout(Some(Duration::from_secs(5)))?;
    loop {
        let mut head = [0u8; 8];
        s.read_exact(&mut head)?;
        let n = |i: usize| u32::from_le_bytes(head[i..i + 4].try_into().unwrap());
        let (width, height) = (n(0), n(4));
        if width == 0 || height == 0 || width > 4096 || height > 4096 {
            return Err(std::io::Error::other("bad preview picture"));
        }
        let mut rgba = vec![0; width as usize * height as usize * 4];
        s.read_exact(&mut rgba)?;
        let f = Frame {
            width,
            height,
            rgba,
        };
        if !show(f) {
            return Ok(());
        }
    }
}

/// Sample state for screenshots (`G14D_GUI_DEMO`).
pub fn demo() -> CameraState {
    CameraState {
        blur: true,
        strength: 0.5,
        framing: true,
        light: true,
        light_strength: 0.5,
        mirror: false,
        private: false,
        input_device: String::new(),
        devices: vec![("/dev/video0".into(), "ASUS FHD webcam".into())],
        state: "on".into(),
        engine: "npu".into(),
        socket: String::new(),
        error: String::new(),
        stats: [
            ("fps", 30.0),
            ("added_ms_p50", 11.9),
            ("npu_ms_p50", 3.2),
            ("lost", 0.0),
        ]
        .map(|(k, v)| (k.to_string(), v))
        .into(),
    }
}

/// A made-up picture for the demo: a figure in front of a soft gradient.
pub fn demo_frame() -> Frame {
    let (w, h) = (640u32, 360u32);
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let head = (x - 320).pow(2) + (y - 150).pow(2) < 62 * 62;
            let body = (x - 320).pow(2) / 4 + (y - 360).pow(2) < 105 * 105;
            rgba.extend(if head {
                [196, 160, 140, 255]
            } else if body {
                [54, 60, 78, 255]
            } else {
                [(70 + x / 8) as u8, (80 + y / 6) as u8, 110, 255]
            });
        }
    }
    Frame {
        width: w,
        height: h,
        rgba,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn reads_pictures_until_told_to_stop() {
        let path = std::env::temp_dir().join(format!("g14d-gui-camera-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let l = std::os::unix::net::UnixListener::bind(&path).unwrap();
        let t = std::thread::spawn(move || {
            let (mut c, _) = l.accept().unwrap();
            for v in [7u8, 9] {
                let _ = c.write_all(&[1, 0, 0, 0, 1, 0, 0, 0, v, v, v, 255]);
            }
        });
        let mut seen = Vec::new();
        watch(path.to_str().unwrap(), |f| {
            seen.push(f.rgba[0]);
            seen.len() < 2
        })
        .unwrap();
        assert_eq!(seen, [7, 9]);
        t.join().unwrap();
        std::fs::remove_file(path).unwrap();
    }
}
