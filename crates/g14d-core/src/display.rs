//! Per-app display profiles: which factory ICC and HDR mode to apply when an app is focused, and how that maps to
//! Umbriel's runtime config overrides. No I/O: the daemon (crates/g14d/src/display.rs) talks to the compositor.
//!
//! What Umbriel 1.0 does at runtime (measured on the GA403WM OLED, 2026-12-14, ROADMAP phase 3):
//! - `config-set output.<name>.color_profile "<icc path>"` takes an ICC file in ~40 ms without blanking, but the
//!   compositor maps colours through it only while HDR is off **and** `sdr_gamut = "srgb"` (`umbriel color` then shows
//!   `mapping staged: yes`). With HDR on, the profile is read and ignored.
//! - `config-set output.<name>.hdr "on" | "off"` is a modeset: about 1.2 s with the panel blank. `"auto"` from SDR
//!   took 30 ms (it stays SDR until an HDR surface asks for it).
//! - `config-unset` drops an override, so the user's own config.toml value applies again.
//! - Focus: `subscribe` with events `["windows"]` sends the whole window list (app id, output, `focused`) at once and
//!   again on every change.

use crate::json::{self, Value};
use std::time::{Duration, Instant};

/// Factory ICC profiles from the GameVisual backup (kept outside the repo).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactoryIcc {
    /// Per-panel calibration for the AMD iGPU path.
    PanelAmd,
    /// Per-panel calibration for the NVIDIA path.
    PanelNvidia,
    PanelAmdCmdef,
    PanelNvidiaCmdef,
    Srgb,
    DciP3,
    DisplayP3,
    Monochrome,
}

impl FactoryIcc {
    pub const ALL: [FactoryIcc; 8] = [
        FactoryIcc::Srgb,
        FactoryIcc::DciP3,
        FactoryIcc::DisplayP3,
        FactoryIcc::PanelAmd,
        FactoryIcc::PanelAmdCmdef,
        FactoryIcc::PanelNvidia,
        FactoryIcc::PanelNvidiaCmdef,
        FactoryIcc::Monochrome,
    ];

    pub fn file_name(self) -> &'static str {
        match self {
            FactoryIcc::PanelAmd => "GA403WM_1002_834C419C.icm",
            FactoryIcc::PanelNvidia => "GA403WM_10DE_834C419C.icm",
            FactoryIcc::PanelAmdCmdef => "GA403WM_1002_834C419C_CMDEF.icm",
            FactoryIcc::PanelNvidiaCmdef => "GA403WM_10DE_834C419C_CMDEF.icm",
            FactoryIcc::Srgb => "ASUS_sRGB.icm",
            FactoryIcc::DciP3 => "ASUS_DCIP3.icm",
            FactoryIcc::DisplayP3 => "ASUS_DisplayP3.icm",
            FactoryIcc::Monochrome => "Asus_Monochrome.icm",
        }
    }

    /// Stable id for the config, the state file and D-Bus.
    pub fn id(self) -> &'static str {
        match self {
            FactoryIcc::PanelAmd => "panel",
            FactoryIcc::PanelNvidia => "panel-nvidia",
            FactoryIcc::PanelAmdCmdef => "panel-cmdef",
            FactoryIcc::PanelNvidiaCmdef => "panel-nvidia-cmdef",
            FactoryIcc::Srgb => "srgb",
            FactoryIcc::DciP3 => "dci-p3",
            FactoryIcc::DisplayP3 => "display-p3",
            FactoryIcc::Monochrome => "monochrome",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            FactoryIcc::PanelAmd => "Native (panel calibration)",
            FactoryIcc::PanelNvidia => "Native, NVIDIA calibration",
            FactoryIcc::PanelAmdCmdef => "Native, CMDEF",
            FactoryIcc::PanelNvidiaCmdef => "Native, NVIDIA CMDEF",
            FactoryIcc::Srgb => "sRGB",
            FactoryIcc::DciP3 => "DCI-P3",
            FactoryIcc::DisplayP3 => "Display P3",
            FactoryIcc::Monochrome => "Monochrome",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|i| i.id() == id)
    }
}

/// HDR mode values accepted by Umbriel's per-output `hdr` setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HdrMode {
    Off,
    On,
    Auto,
    Fullscreen,
}

impl HdrMode {
    pub const ALL: [HdrMode; 4] = [
        HdrMode::Off,
        HdrMode::On,
        HdrMode::Auto,
        HdrMode::Fullscreen,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            HdrMode::Off => "off",
            HdrMode::On => "on",
            HdrMode::Auto => "auto",
            HdrMode::Fullscreen => "fullscreen",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.as_str() == id)
    }
}

/// What a rule changes; `None` leaves that part as the user's own compositor config has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DisplayProfile {
    pub icc: Option<FactoryIcc>,
    pub hdr: Option<HdrMode>,
}

impl DisplayProfile {
    /// Change nothing: the compositor config applies.
    pub const LEAVE: DisplayProfile = DisplayProfile {
        icc: None,
        hdr: None,
    };
}

/// App id pattern: exact match, or prefix match when it ends with `*`. Case-insensitive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppPattern(String);

impl AppPattern {
    pub fn new(pattern: &str) -> Self {
        Self(pattern.trim().to_ascii_lowercase())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn matches(&self, app_id: &str) -> bool {
        let id = app_id.to_ascii_lowercase();
        match self.0.strip_suffix('*') {
            Some(prefix) => id.starts_with(prefix),
            None => id == self.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rule {
    pub app: AppPattern,
    pub profile: DisplayProfile,
}

impl Rule {
    /// A rule from its parts as D-Bus and the state file carry them: app pattern, ICC id or empty, HDR mode or empty.
    pub fn from_parts(app: &str, icc: &str, hdr: &str) -> Result<Self, String> {
        let app = app.trim();
        if app.is_empty() || app == "*" {
            return Err("an app id is needed (a trailing * matches a prefix)".into());
        }
        if app.contains([';', ':', '\n']) {
            return Err(format!("app id `{app}` contains `;` or `:`"));
        }
        let icc = match icc.trim() {
            "" | "-" => None,
            id => {
                Some(FactoryIcc::from_id(id).ok_or_else(|| format!("unknown ICC profile `{id}`"))?)
            }
        };
        let hdr = match hdr.trim() {
            "" | "-" => None,
            id => Some(HdrMode::from_id(id).ok_or_else(|| format!("unknown HDR mode `{id}`"))?),
        };
        if icc.is_none() && hdr.is_none() {
            return Err(format!("the rule for `{app}` changes nothing"));
        }
        Ok(Rule {
            app: AppPattern::new(app),
            profile: DisplayProfile { icc, hdr },
        })
    }

    /// (app, ICC id or "", HDR mode or "").
    pub fn parts(&self) -> (String, String, String) {
        (
            self.app.as_str().to_string(),
            self.profile.icc.map_or("", FactoryIcc::id).to_string(),
            self.profile.hdr.map_or("", HdrMode::as_str).to_string(),
        )
    }
}

/// Ordered rules with a default; the first matching rule wins.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Rules {
    pub default: DisplayProfile,
    pub rules: Vec<Rule>,
}

impl Rules {
    pub fn matching(&self, app_id: Option<&str>) -> Option<&Rule> {
        app_id.and_then(|id| self.rules.iter().find(|r| r.app.matches(id)))
    }

    pub fn resolve(&self, app_id: Option<&str>) -> DisplayProfile {
        self.matching(app_id).map_or(self.default, |r| r.profile)
    }
}

/// Rules as one state-file value: `app:icc:hdr` items joined by `;`, `-` for a part left alone.
pub fn encode_rules(rules: &[Rule]) -> String {
    rules
        .iter()
        .map(|r| {
            let (app, icc, hdr) = r.parts();
            let dash = |s: String| if s.is_empty() { "-".to_string() } else { s };
            format!("{app}:{}:{}", dash(icc), dash(hdr))
        })
        .collect::<Vec<_>>()
        .join(";")
}

pub fn parse_rules(text: &str) -> Result<Vec<Rule>, String> {
    text.split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|item| {
            let mut p = item.split(':');
            match (p.next(), p.next(), p.next(), p.next()) {
                (Some(app), Some(icc), Some(hdr), None) => Rule::from_parts(app, icc, hdr),
                _ => Err(format!("expected `app:icc:hdr`, got `{item}`")),
            }
        })
        .collect()
}

/// Holds back profile changes until the focus has been stable for `hold`, so a quick Alt-Tab does not blank the
/// OLED (an SDR ↔ HDR switch blanks the screen for about 1.2 s).
#[derive(Debug)]
pub struct Debouncer {
    hold: Duration,
    applied: Option<DisplayProfile>,
    pending: Option<(DisplayProfile, Instant)>,
}

impl Debouncer {
    pub fn new(hold: Duration) -> Self {
        Self {
            hold,
            applied: None,
            pending: None,
        }
    }

    /// Report the wanted profile at time `now`; returns a profile to apply now, if any.
    pub fn update(&mut self, wanted: DisplayProfile, now: Instant) -> Option<DisplayProfile> {
        if self.applied == Some(wanted) {
            self.pending = None;
            return None;
        }
        match self.pending {
            Some((p, since)) if p == wanted => {
                if now.duration_since(since) >= self.hold {
                    self.applied = Some(wanted);
                    self.pending = None;
                    Some(wanted)
                } else {
                    None
                }
            }
            _ => {
                if self.applied.is_none() {
                    // First profile ever: apply at once.
                    self.applied = Some(wanted);
                    return Some(wanted);
                }
                self.pending = Some((wanted, now));
                None
            }
        }
    }

    /// When the pending change becomes due, if any (for scheduling a timer).
    pub fn due_at(&self) -> Option<Instant> {
        self.pending.map(|(_, since)| since + self.hold)
    }

    /// Forget what was applied (the compositor restarted, or g14d restored the config): the next update applies.
    pub fn reset(&mut self) {
        self.applied = None;
        self.pending = None;
    }
}

/// The per-output Umbriel keys g14d overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    ColorProfile,
    SdrGamut,
    Hdr,
}

impl Key {
    /// In the order changes are sent: the cheap ICC mapping first, the HDR modeset last.
    pub const ALL: [Key; 3] = [Key::ColorProfile, Key::SdrGamut, Key::Hdr];

    pub fn config_key(self, output: &str) -> String {
        let leaf = match self {
            Key::ColorProfile => "color_profile",
            Key::SdrGamut => "sdr_gamut",
            Key::Hdr => "hdr",
        };
        format!("output.{output}.{leaf}")
    }
}

/// A runtime override per [`Key::ALL`] entry, as a TOML literal; `None` = no override (the config file applies).
pub type Overrides = [Option<String>; 3];

/// The overrides that show `profile`. A part the profile leaves alone gets `original`, the override that was there
/// before g14d touched it (usually none). An ICC needs `sdr_gamut = "srgb"`, or Umbriel does not map through it.
pub fn wanted_overrides(
    profile: DisplayProfile,
    original: &Overrides,
    icc_path: impl Fn(FactoryIcc) -> String,
) -> Overrides {
    let [orig_icc, orig_gamut, orig_hdr] = original.clone();
    match profile.icc {
        Some(icc) => [
            Some(json::quote(&icc_path(icc))),
            Some(json::quote("srgb")),
            profile.hdr.map(|h| json::quote(h.as_str())).or(orig_hdr),
        ],
        None => [
            orig_icc,
            orig_gamut,
            profile.hdr.map(|h| json::quote(h.as_str())).or(orig_hdr),
        ],
    }
}

/// The `config-set` (`Some`) and `config-unset` (`None`) calls that turn `current` into `wanted`, in send order.
pub fn changes(current: &Overrides, wanted: &Overrides) -> Vec<(Key, Option<String>)> {
    Key::ALL
        .iter()
        .zip(current.iter().zip(wanted))
        .filter(|(_, (c, w))| c != w)
        .map(|(k, (_, w))| (*k, w.clone()))
        .collect()
}

/// One window from Umbriel's `windows` event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    pub id: String,
    pub app_id: String,
    pub output: String,
    pub focused: bool,
}

/// The window list of a `{"event":"windows","data":[...]}` line; `None` for any other line.
pub fn parse_windows_event(line: &str) -> Option<Vec<Window>> {
    let v = json::parse(line).ok()?;
    if v.get("event")?.as_str()? != "windows" {
        return None;
    }
    let s = |w: &Value, k: &str| {
        w.get(k)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    Some(
        v.get("data")?
            .as_array()?
            .iter()
            .map(|w| Window {
                id: s(w, "id"),
                app_id: s(w, "app_id"),
                output: s(w, "output"),
                focused: w.get("focused").and_then(Value::as_bool).unwrap_or(false),
            })
            .collect(),
    )
}

/// Which app the rules see. A launcher, the lock screen or a notification takes keyboard focus away from every
/// window for a moment; the last focused window counts until it closes, so they do not flip the profile.
#[derive(Debug, Default)]
pub struct FocusTracker {
    last: Option<Window>,
}

impl FocusTracker {
    /// The app id that counts on `output` after this window list, if any.
    pub fn update(&mut self, windows: &[Window], output: &str) -> Option<String> {
        if let Some(w) = windows.iter().find(|w| w.focused) {
            self.last = Some(w.clone());
        } else if let Some(last) = &self.last {
            match windows.iter().find(|w| w.id == last.id) {
                // Same window, maybe moved to another output.
                Some(w) => {
                    self.last = Some(Window {
                        focused: false,
                        ..w.clone()
                    })
                }
                None => self.last = None,
            }
        }
        self.last
            .as_ref()
            .filter(|w| w.output == output && !w.app_id.is_empty())
            .map(|w| w.app_id.clone())
    }

    pub fn reset(&mut self) {
        self.last = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NATIVE: DisplayProfile = DisplayProfile::LEAVE;
    const VIDEO: DisplayProfile = DisplayProfile {
        icc: Some(FactoryIcc::DciP3),
        hdr: Some(HdrMode::Auto),
    };
    const PHOTO: DisplayProfile = DisplayProfile {
        icc: Some(FactoryIcc::Srgb),
        hdr: Some(HdrMode::Off),
    };

    fn rules() -> Rules {
        Rules {
            default: NATIVE,
            rules: vec![
                Rule {
                    app: AppPattern::new("mpv"),
                    profile: VIDEO,
                },
                Rule {
                    app: AppPattern::new("org.darktable*"),
                    profile: PHOTO,
                },
                Rule {
                    app: AppPattern::new("darktable"),
                    profile: PHOTO,
                },
            ],
        }
    }

    #[test]
    fn resolves_first_match_or_default() {
        let r = rules();
        assert_eq!(r.resolve(Some("mpv")), VIDEO);
        assert_eq!(r.resolve(Some("MPV")), VIDEO);
        assert_eq!(r.resolve(Some("org.darktable.darktable")), PHOTO);
        assert_eq!(r.resolve(Some("mpvx")), NATIVE);
        assert_eq!(r.resolve(Some("firefox")), NATIVE);
        assert_eq!(r.resolve(None), NATIVE);
    }

    #[test]
    fn debouncer_ignores_quick_switches() {
        let t0 = Instant::now();
        let ms = |n| t0 + Duration::from_millis(n);
        let mut d = Debouncer::new(Duration::from_millis(400));
        assert_eq!(d.update(NATIVE, ms(0)), Some(NATIVE));
        // Alt-Tab to mpv and back within the hold time: nothing applied.
        assert_eq!(d.update(VIDEO, ms(100)), None);
        assert_eq!(d.update(NATIVE, ms(200)), None);
        assert_eq!(d.due_at(), None);
        // Stay on mpv: applied once the hold time has passed.
        assert_eq!(d.update(VIDEO, ms(1000)), None);
        assert_eq!(d.due_at(), Some(ms(1400)));
        assert_eq!(d.update(VIDEO, ms(1399)), None);
        assert_eq!(d.update(VIDEO, ms(1400)), Some(VIDEO));
        assert_eq!(d.update(VIDEO, ms(2000)), None);
        d.reset();
        assert_eq!(d.update(VIDEO, ms(2100)), Some(VIDEO));
    }

    #[test]
    fn icc_file_names_match_backup() {
        assert_eq!(
            FactoryIcc::PanelAmd.file_name(),
            "GA403WM_1002_834C419C.icm"
        );
        assert_eq!(FactoryIcc::DciP3.file_name(), "ASUS_DCIP3.icm");
        for i in FactoryIcc::ALL {
            assert_eq!(FactoryIcc::from_id(i.id()), Some(i));
        }
    }

    #[test]
    fn rules_round_trip_through_text() {
        let text = "mpv:dci-p3:auto; org.darktable*:srgb:off ;steam_app_*:-:on";
        let r = parse_rules(text).unwrap();
        assert_eq!(r.len(), 3);
        assert_eq!(r[0].profile, VIDEO);
        assert_eq!(
            r[2].profile,
            DisplayProfile {
                icc: None,
                hdr: Some(HdrMode::On)
            }
        );
        assert_eq!(parse_rules(&encode_rules(&r)).unwrap(), r);
        assert_eq!(parse_rules("").unwrap(), vec![]);
        for bad in [
            "mpv:x:off",
            "mpv:srgb",
            "mpv:-:-",
            ":srgb:off",
            "mpv:srgb:dim",
            "a:b:c:d",
        ] {
            assert!(parse_rules(bad).is_err(), "{bad} parsed");
        }
    }

    fn path(i: FactoryIcc) -> String {
        format!("/icc/{}", i.file_name())
    }

    #[test]
    fn overrides_for_icc_set_the_srgb_gamut_and_leave_hdr() {
        let none: Overrides = [None, None, None];
        let icc_only = DisplayProfile {
            icc: Some(FactoryIcc::Srgb),
            hdr: None,
        };
        assert_eq!(
            wanted_overrides(icc_only, &none, path),
            [
                Some("\"/icc/ASUS_sRGB.icm\"".into()),
                Some("\"srgb\"".into()),
                None
            ]
        );
        assert_eq!(
            wanted_overrides(PHOTO, &none, path)[2],
            Some("\"off\"".into())
        );
        // Leaving everything restores what was there before g14d.
        let before: Overrides = [None, None, Some("\"auto\"".into())];
        assert_eq!(wanted_overrides(NATIVE, &before, path), before);
        assert_eq!(
            wanted_overrides(icc_only, &before, path)[2],
            Some("\"auto\"".into())
        );
    }

    #[test]
    fn changes_send_only_differences_icc_before_hdr() {
        let none: Overrides = [None, None, None];
        let photo = wanted_overrides(PHOTO, &none, path);
        let c = changes(&none, &photo);
        assert_eq!(c.iter().map(|(k, _)| *k).collect::<Vec<_>>(), Key::ALL);
        assert!(changes(&photo, &photo).is_empty());
        // Back to the default: three unsets.
        assert!(changes(&photo, &none).iter().all(|(_, v)| v.is_none()));
        let video = wanted_overrides(VIDEO, &none, path);
        let c = changes(&photo, &video);
        assert_eq!(c.len(), 2);
        assert_eq!(
            c[0],
            (Key::ColorProfile, Some("\"/icc/ASUS_DCIP3.icm\"".into()))
        );
        assert_eq!(c[1], (Key::Hdr, Some("\"auto\"".into())));
        assert_eq!(Key::Hdr.config_key("eDP-1"), "output.eDP-1.hdr");
    }

    const EVENT: &str = r#"{"data":[{"active":true,"app_id":"mpv","border_effect":{"name":""},"focused":true,"id":"a7","output":"eDP-1","region":null,"title":"x","x":10},{"app_id":"microsoft-edge","focused":false,"id":"fe","output":"eDP-1","title":"Edge​"}],"event":"windows"}"#;

    #[test]
    fn reads_the_focused_window_from_an_event() {
        let w = parse_windows_event(EVENT).unwrap();
        assert_eq!(w.len(), 2);
        assert_eq!((w[0].app_id.as_str(), w[0].focused), ("mpv", true));
        assert_eq!(w[1].output, "eDP-1");
        assert_eq!(
            parse_windows_event(r#"{"data":[],"event":"outputs"}"#),
            None
        );
        assert_eq!(parse_windows_event("not json"), None);
    }

    #[test]
    fn focus_survives_a_launcher_but_not_a_close() {
        let win = |id: &str, app: &str, out: &str, focused| Window {
            id: id.into(),
            app_id: app.into(),
            output: out.into(),
            focused,
        };
        let mut t = FocusTracker::default();
        assert_eq!(
            t.update(
                &[
                    win("1", "mpv", "eDP-1", true),
                    win("2", "edge", "eDP-1", false)
                ],
                "eDP-1"
            ),
            Some("mpv".into())
        );
        // Launcher open: no window focused, mpv still there.
        assert_eq!(
            t.update(
                &[
                    win("1", "mpv", "eDP-1", false),
                    win("2", "edge", "eDP-1", false)
                ],
                "eDP-1"
            ),
            Some("mpv".into())
        );
        // mpv closed, nothing focused.
        assert_eq!(t.update(&[win("2", "edge", "eDP-1", false)], "eDP-1"), None);
        // An app on another output does not count for the panel.
        assert_eq!(t.update(&[win("3", "mpv", "DP-1", true)], "eDP-1"), None);
    }
}
