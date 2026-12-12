//! Per-app display profiles: which factory ICC and HDR mode to apply when an app is focused.
//!
//! Whether Umbriel can switch ICC/HDR at runtime is not verified yet (ROADMAP phase 3); this module only decides
//! *what* to apply, so it can be tested without a compositor.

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
    pub fn as_str(self) -> &'static str {
        match self {
            HdrMode::Off => "off",
            HdrMode::On => "on",
            HdrMode::Auto => "auto",
            HdrMode::Fullscreen => "fullscreen",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisplayProfile {
    pub icc: FactoryIcc,
    pub hdr: HdrMode,
}

/// App id pattern: exact match, or prefix match when it ends with `*`. Case-insensitive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppPattern(String);

impl AppPattern {
    pub fn new(pattern: &str) -> Self {
        Self(pattern.to_ascii_lowercase())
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

/// Ordered rules with a default; the first matching rule wins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rules {
    pub default: DisplayProfile,
    pub rules: Vec<Rule>,
}

impl Rules {
    pub fn resolve(&self, app_id: Option<&str>) -> DisplayProfile {
        app_id
            .and_then(|id| self.rules.iter().find(|r| r.app.matches(id)))
            .map_or(self.default, |r| r.profile)
    }
}

/// Holds back profile changes until the focus has been stable for `hold`, so a quick Alt-Tab does not blank the
/// OLED (an SDR ↔ HDR switch blanks the screen briefly).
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
}

#[cfg(test)]
mod tests {
    use super::*;

    const NATIVE: DisplayProfile = DisplayProfile {
        icc: FactoryIcc::PanelAmd,
        hdr: HdrMode::Off,
    };
    const VIDEO: DisplayProfile = DisplayProfile {
        icc: FactoryIcc::DciP3,
        hdr: HdrMode::Auto,
    };
    const PHOTO: DisplayProfile = DisplayProfile {
        icc: FactoryIcc::Srgb,
        hdr: HdrMode::Off,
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
    }

    #[test]
    fn icc_file_names_match_backup() {
        assert_eq!(
            FactoryIcc::PanelAmd.file_name(),
            "GA403WM_1002_834C419C.icm"
        );
        assert_eq!(FactoryIcc::DciP3.file_name(), "ASUS_DCIP3.icm");
    }
}
