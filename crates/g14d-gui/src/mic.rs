//! Microphone noise suppression in the g14d daemon (session bus).
//!
//! Served by the daemon (crates/g14d/src/mic.rs); an older daemon without it gives [`Unavailable::NotInstalled`].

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
    fn monitor(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_monitor(&self, v: bool) -> zbus::Result<()>;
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
        "npu-dpdfnet2" => "DPDFNet2 on the NPU",
        "cpu-dpdfnet2" => "DPDFNet2 on the CPU",
        other => other,
    }
}

/// Measured on this machine through PipeWire (tools/verify/mic-daemon.sh; CPU is the whole filter-chain process
/// while recording, in % of one core; delay at a 256-sample quantum, more at larger ones).
pub fn engine_cost(id: &str) -> Option<&'static str> {
    Some(match id {
        "auto" => "the NPU when its designs are built, otherwise the CPU",
        "npu-dpdfnet2" => "adds ~80 ms · ~6 % CPU · full band",
        "cpu-dpdfnet2" => "adds ~80 ms · ~22 % CPU · full band",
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
    /// G14 Mic is played to the default output ("listen live").
    pub monitor: bool,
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
        // newer than the first daemon API: off when missing
        monitor: m.monitor().await.unwrap_or(false),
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
    Monitor(bool),
}

pub async fn apply(conn: Connection, w: MicWrite) -> Result<(), String> {
    let m = MicProxy::new(&conn).await.map_err(|e| e.to_string())?;
    match w {
        MicWrite::Enabled(v) => m.set_enabled(v).await,
        MicWrite::Engine(v) => m.set_engine(&v).await,
        MicWrite::Strength(v) => m.set_strength(v.clamp(0.0, 1.0)).await,
        MicWrite::InputDevice(v) => m.set_input_device(&v).await,
        MicWrite::Monitor(v) => m.set_monitor(v).await,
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
            engine("npu-dpdfnet2", true, ""),
            engine("cpu-dpdfnet2", true, ""),
        ],
        devices: vec![
            (
                "alsa_input.pci-0000_65_00.6.analog-stereo".into(),
                "Internal microphone array".into(),
            ),
            ("bluez_input.headset".into(), "Headset microphone".into()),
        ],
        active_engine: "npu-dpdfnet2".into(),
        latency_ms: 70.0,
        cpu_percent: 5.6,
        npu_available: true,
        fallback_count: 2,
        error: String::new(),
        monitor: true,
    }
}
