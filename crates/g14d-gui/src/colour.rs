//! Per-app colour profiles in the g14d daemon (session bus): factory ICC and HDR mode per focused app, applied
//! through the Umbriel compositor.
//!
//! Served by the daemon (crates/g14d/src/display.rs); an older daemon without it gives [`Unavailable::NotInstalled`].

use zbus::{Connection, proxy};

use crate::dbus::Unavailable;

#[proxy(
    interface = "dev.thanhnn.G14d1.Display",
    default_service = "dev.thanhnn.G14d",
    default_path = "/dev/thanhnn/G14d"
)]
pub trait Display {
    /// (id, name, file present).
    fn icc_profiles(&self) -> zbus::Result<Vec<(String, String, bool)>>;
    #[zbus(property)]
    fn rules(&self) -> zbus::Result<Vec<(String, String, String)>>;
    #[zbus(property)]
    fn set_rules(&self, v: Vec<(String, String, String)>) -> zbus::Result<()>;
    #[zbus(property)]
    fn enabled(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_enabled(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn focused_app(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn open_apps(&self) -> zbus::Result<Vec<String>>;
    #[zbus(property)]
    fn active_rule(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn applied(&self) -> zbus::Result<(String, String)>;
    #[zbus(property)]
    fn connected(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn last_error(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn hold_ms(&self) -> zbus::Result<u32>;
    #[zbus(property)]
    fn icc_dir(&self) -> zbus::Result<String>;
}

/// One rule: app id pattern, ICC id or "" (leave), HDR mode or "" (leave).
pub type RuleParts = (String, String, String);

#[derive(Debug, Clone, PartialEq)]
pub struct ColourState {
    pub enabled: bool,
    pub rules: Vec<RuleParts>,
    /// (id, name, file present).
    pub icc: Vec<(String, String, bool)>,
    pub focused_app: String,
    pub open_apps: Vec<String>,
    pub active_rule: String,
    /// (ICC id, HDR mode) applied now; "" = the compositor config.
    pub applied: (String, String),
    pub connected: bool,
    pub error: String,
    pub hold_ms: u32,
    pub icc_dir: String,
}

impl ColourState {
    pub fn icc_name(&self, id: &str) -> String {
        if id.is_empty() {
            return LEAVE.into();
        }
        self.icc
            .iter()
            .find(|i| i.0 == id)
            .map_or_else(|| id.to_string(), |i| i.1.clone())
    }

    /// "sRGB, HDR off" for what a rule or the applied state sets; "as configured" for nothing.
    pub fn describe(&self, icc: &str, hdr: &str) -> String {
        match (icc.is_empty(), hdr.is_empty()) {
            (true, true) => "as configured".into(),
            (false, true) => self.icc_name(icc),
            (true, false) => format!("HDR {hdr}"),
            (false, false) => format!("{}, HDR {hdr}", self.icc_name(icc)),
        }
    }
}

/// The pick-list entry for "do not change this part".
pub const LEAVE: &str = "As configured";

/// HDR modes as the page lists them: (id, name); "" is [`LEAVE`].
pub const HDR_MODES: [(&str, &str); 5] = [
    ("", LEAVE),
    ("off", "Off"),
    ("on", "On"),
    ("auto", "Auto (when an app asks)"),
    ("fullscreen", "Fullscreen apps"),
];

pub fn hdr_name(id: &str) -> &'static str {
    HDR_MODES.iter().find(|m| m.0 == id).map_or(LEAVE, |m| m.1)
}

pub async fn load(conn: Connection) -> Result<ColourState, Unavailable> {
    let d = DisplayProxy::new(&conn).await.map_err(Unavailable::from)?;
    let f = Unavailable::from;
    Ok(ColourState {
        icc: d.icc_profiles().await.map_err(f)?,
        enabled: d.enabled().await.map_err(f)?,
        rules: d.rules().await.map_err(f)?,
        focused_app: d.focused_app().await.map_err(f)?,
        open_apps: d.open_apps().await.map_err(f)?,
        active_rule: d.active_rule().await.map_err(f)?,
        applied: d.applied().await.map_err(f)?,
        connected: d.connected().await.map_err(f)?,
        error: d.last_error().await.map_err(f)?,
        hold_ms: d.hold_ms().await.map_err(f)?,
        icc_dir: d.icc_dir().await.map_err(f)?,
    })
}

#[derive(Debug, Clone)]
pub enum ColourWrite {
    Enabled(bool),
    Rules(Vec<RuleParts>),
}

pub async fn apply(conn: Connection, w: ColourWrite) -> Result<(), String> {
    let d = DisplayProxy::new(&conn).await.map_err(|e| e.to_string())?;
    match w {
        ColourWrite::Enabled(v) => d.set_enabled(v).await,
        ColourWrite::Rules(v) => d.set_rules(v).await,
    }
    .map_err(|e| format!("Display: {e}"))
}

/// Sample state for screenshots (`G14D_GUI_DEMO`).
pub fn demo() -> ColourState {
    let icc = |id: &str, name: &str| (id.to_string(), name.to_string(), true);
    let rule = |a: &str, i: &str, h: &str| (a.to_string(), i.to_string(), h.to_string());
    ColourState {
        enabled: true,
        rules: vec![
            rule("mpv", "dci-p3", "off"),
            rule("org.darktable*", "srgb", "off"),
            rule("steam_app_*", "", "on"),
        ],
        icc: vec![
            icc("srgb", "sRGB"),
            icc("dci-p3", "DCI-P3"),
            icc("display-p3", "Display P3"),
            icc("panel", "Native (panel calibration)"),
        ],
        focused_app: "mpv".into(),
        open_apps: vec!["firefox".into(), "kitty".into(), "mpv".into()],
        active_rule: "mpv".into(),
        applied: ("dci-p3".into(), "off".into()),
        connected: true,
        error: String::new(),
        hold_ms: 1000,
        icc_dir: "~/.local/share/g14d/icc".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn describes_rules() {
        let s = demo();
        assert_eq!(s.describe("srgb", "off"), "sRGB, HDR off");
        assert_eq!(s.describe("", "on"), "HDR on");
        assert_eq!(s.describe("dci-p3", ""), "DCI-P3");
        assert_eq!(s.describe("", ""), "as configured");
        assert_eq!(s.icc_name("missing"), "missing");
        assert_eq!(hdr_name("auto"), "Auto (when an app asks)");
        assert_eq!(hdr_name("x"), LEAVE);
    }
}
