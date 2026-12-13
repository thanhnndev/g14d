//! Microphone noise suppression in the g14d daemon (session bus).
//!
//! Draft API agreed with the mic session (side-session note mic-ui.md); the daemon does not serve it yet, so
//! every caller must cope with [`Unavailable::NotInstalled`].

use zbus::{Connection, proxy};

use crate::dbus::Unavailable;

#[proxy(
    interface = "dev.thanhnn.G14d1.Mic",
    default_service = "dev.thanhnn.G14d",
    default_path = "/dev/thanhnn/G14d"
)]
pub trait Mic {
    /// (id, available, reason when not available).
    fn available_engines(&self) -> zbus::Result<Vec<(String, bool, String)>>;
    /// (PipeWire node name, description) of the capture devices that can be processed.
    fn input_devices(&self) -> zbus::Result<Vec<(String, String)>>;
    /// (before, after) suppression, dBFS.
    fn get_levels(&self) -> zbus::Result<(f64, f64)>;
    #[zbus(property)]
    fn enabled(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_enabled(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn engine(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn set_engine(&self, v: &str) -> zbus::Result<()>;
    #[zbus(property)]
    fn strength(&self) -> zbus::Result<f64>;
    #[zbus(property)]
    fn set_strength(&self, v: f64) -> zbus::Result<()>;
    #[zbus(property)]
    fn input_device(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn set_input_device(&self, v: &str) -> zbus::Result<()>;
    #[zbus(property)]
    fn active_engine(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn latency_ms(&self) -> zbus::Result<f64>;
    #[zbus(property)]
    fn cpu_percent(&self) -> zbus::Result<f64>;
    #[zbus(property)]
    fn npu_available(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn fallback_count(&self) -> zbus::Result<u64>;
    #[zbus(property)]
    fn last_error(&self) -> zbus::Result<String>;
}

/// An engine as the page lists it: what the daemon reports, plus the measured cost to show next to it.
#[derive(Debug, Clone, PartialEq)]
pub struct Engine {
    pub id: String,
    pub available: bool,
    pub reason: String,
}

impl Engine {
    pub fn name(&self) -> &str {
        engine_name(&self.id)
    }
}

pub fn engine_name(id: &str) -> &str {
    match id {
        "auto" => "Automatic",
        "npu-dtln" => "DTLN on the NPU",
        "cpu-dtln" => "DTLN on the CPU",
        "rnnoise" => "RNNoise",
        "webrtc" => "WebRTC",
        other => other,
    }
}

/// Measured on this machine (live-paced, one core, 48 kHz end to end), from the mic session's benchmarks.
pub fn engine_cost(id: &str) -> Option<&'static str> {
    Some(match id {
        "auto" => "NPU DTLN when the NPU is free, otherwise RNNoise",
        "npu-dtln" => "adds ~40 ms · 1.9 % CPU · voice only (cuts above 7.6 kHz)",
        "cpu-dtln" => "adds ~32 ms · 6.9 % CPU · voice only (cuts above 7.6 kHz)",
        "rnnoise" => "adds ~20 ms · 1.8 % CPU",
        "webrtc" => "adds ~7 ms · 0.8 % CPU · lightest, least suppression",
        _ => return None,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct MicState {
    pub enabled: bool,
    pub engine: String,
    /// 0–1, wet/dry mix.
    pub strength: f64,
    pub input_device: String,
    pub engines: Vec<Engine>,
    pub devices: Vec<(String, String)>,
    pub active_engine: String,
    pub latency_ms: f64,
    pub cpu_percent: f64,
    pub npu_available: bool,
    pub fallback_count: u64,
    pub error: String,
}

pub async fn load(conn: Connection) -> Result<MicState, Unavailable> {
    let m = MicProxy::new(&conn).await.map_err(Unavailable::from)?;
    let engines = m.available_engines().await.map_err(Unavailable::from)?;
    let f = Unavailable::from;
    Ok(MicState {
        enabled: m.enabled().await.map_err(f)?,
        engine: m.engine().await.map_err(f)?,
        strength: m.strength().await.map_err(f)?,
        input_device: m.input_device().await.map_err(f)?,
        engines: engines
            .into_iter()
            .map(|(id, available, reason)| Engine {
                id,
                available,
                reason,
            })
            .collect(),
        // Optional in the draft: an older daemon without it still gets a page.
        devices: m.input_devices().await.unwrap_or_default(),
        active_engine: m.active_engine().await.map_err(f)?,
        latency_ms: m.latency_ms().await.map_err(f)?,
        cpu_percent: m.cpu_percent().await.map_err(f)?,
        npu_available: m.npu_available().await.map_err(f)?,
        fallback_count: m.fallback_count().await.map_err(f)?,
        error: m.last_error().await.map_err(f)?,
    })
}

pub async fn levels(conn: Connection) -> Option<(f64, f64)> {
    MicProxy::new(&conn).await.ok()?.get_levels().await.ok()
}

#[derive(Debug, Clone)]
pub enum MicWrite {
    Enabled(bool),
    Engine(String),
    Strength(f64),
    InputDevice(String),
}

pub async fn apply(conn: Connection, w: MicWrite) -> Result<(), String> {
    let m = MicProxy::new(&conn).await.map_err(|e| e.to_string())?;
    match w {
        MicWrite::Enabled(v) => m.set_enabled(v).await,
        MicWrite::Engine(v) => m.set_engine(&v).await,
        MicWrite::Strength(v) => m.set_strength(v.clamp(0.0, 1.0)).await,
        MicWrite::InputDevice(v) => m.set_input_device(&v).await,
    }
    .map_err(|e| format!("Microphone: {e}"))
}

/// Sample state for screenshots of the page before the daemon serves the API (`G14D_GUI_DEMO`).
pub fn demo() -> MicState {
    let engine = |id: &str, available: bool, reason: &str| Engine {
        id: id.into(),
        available,
        reason: reason.into(),
    };
    MicState {
        enabled: true,
        engine: "auto".into(),
        strength: 0.8,
        input_device: "alsa_input.pci-0000_65_00.6.analog-stereo".into(),
        engines: vec![
            engine("auto", true, ""),
            engine("npu-dtln", true, ""),
            engine("cpu-dtln", true, ""),
            engine("rnnoise", true, ""),
            engine(
                "webrtc",
                false,
                "WebRTC audio processing library not installed",
            ),
        ],
        devices: vec![
            (
                "alsa_input.pci-0000_65_00.6.analog-stereo".into(),
                "Internal microphone array".into(),
            ),
            ("bluez_input.headset".into(), "Headset microphone".into()),
        ],
        active_engine: "npu-dtln".into(),
        latency_ms: 39.6,
        cpu_percent: 1.9,
        npu_available: true,
        fallback_count: 3,
        error: String::new(),
    }
}
