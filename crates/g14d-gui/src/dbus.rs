//! D-Bus clients: asusd (system bus) for every ASUS control, g14d (session bus) for audio.
//!
//! The GUI never touches hardware itself: asusd stays the backend for ASUS features, the g14d daemon for speakers.

use zbus::{Connection, proxy};

pub const ASUSD: &str = "xyz.ljones.Asusd";
const ARMOURY_ROOT: &str = "/xyz/ljones/asus_armoury";

#[proxy(
    interface = "xyz.ljones.Platform",
    default_service = "xyz.ljones.Asusd",
    default_path = "/xyz/ljones"
)]
pub trait Platform {
    fn one_shot_full_charge(&self) -> zbus::Result<()>;
    #[zbus(property)]
    fn version(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn platform_profile(&self) -> zbus::Result<u32>;
    #[zbus(property)]
    fn set_platform_profile(&self, v: u32) -> zbus::Result<()>;
    #[zbus(property)]
    fn platform_profile_on_ac(&self) -> zbus::Result<u32>;
    #[zbus(property)]
    fn set_platform_profile_on_ac(&self, v: u32) -> zbus::Result<()>;
    #[zbus(property)]
    fn platform_profile_on_battery(&self) -> zbus::Result<u32>;
    #[zbus(property)]
    fn set_platform_profile_on_battery(&self, v: u32) -> zbus::Result<()>;
    #[zbus(property)]
    fn charge_control_end_threshold(&self) -> zbus::Result<u8>;
    #[zbus(property)]
    fn set_charge_control_end_threshold(&self, v: u8) -> zbus::Result<()>;
}

/// One fan curve as asusd sends it: fan name, 8 PWM values (0–255), 8 temperatures (°C), enabled.
pub type RawCurve = (
    String,
    (u8, u8, u8, u8, u8, u8, u8, u8),
    (u8, u8, u8, u8, u8, u8, u8, u8),
    bool,
);

#[proxy(
    interface = "xyz.ljones.FanCurves",
    default_service = "xyz.ljones.Asusd",
    default_path = "/xyz/ljones"
)]
pub trait FanCurves {
    fn fan_curve_data(&self, profile: u32) -> zbus::Result<Vec<RawCurve>>;
    fn set_fan_curve(&self, profile: u32, curve: RawCurve) -> zbus::Result<()>;
    fn set_curves_to_defaults(&self, profile: u32) -> zbus::Result<()>;
    fn set_fan_curves_enabled(&self, profile: u32, enabled: bool) -> zbus::Result<()>;
}

#[proxy(
    interface = "xyz.ljones.AsusArmoury",
    default_service = "xyz.ljones.Asusd"
)]
pub trait Armoury {
    fn restore_default(&self) -> zbus::Result<()>;
    #[zbus(property)]
    fn name(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn current_value(&self) -> zbus::Result<i32>;
    #[zbus(property)]
    fn set_current_value(&self, v: i32) -> zbus::Result<()>;
    #[zbus(property)]
    fn min_value(&self) -> zbus::Result<i32>;
    #[zbus(property)]
    fn max_value(&self) -> zbus::Result<i32>;
    #[zbus(property)]
    fn default_value(&self) -> zbus::Result<i32>;
    #[zbus(property)]
    fn possible_values(&self) -> zbus::Result<Vec<i32>>;
}

/// LED mode data: mode, zone, colour 1, colour 2, speed, direction.
pub type LedModeData = (u32, u32, (u8, u8, u8), (u8, u8, u8), String, String);

#[proxy(interface = "xyz.ljones.Aura", default_service = "xyz.ljones.Asusd")]
pub trait Aura {
    #[zbus(property)]
    fn brightness(&self) -> zbus::Result<u32>;
    #[zbus(property)]
    fn set_brightness(&self, v: u32) -> zbus::Result<()>;
    #[zbus(property)]
    fn led_mode_data(&self) -> zbus::Result<LedModeData>;
    #[zbus(property)]
    fn set_led_mode_data(&self, v: LedModeData) -> zbus::Result<()>;
    #[zbus(property)]
    fn supported_basic_modes(&self) -> zbus::Result<Vec<u32>>;
}

#[proxy(interface = "xyz.ljones.Slash", default_service = "xyz.ljones.Asusd")]
pub trait Slash {
    #[zbus(property)]
    fn enabled(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_enabled(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn brightness(&self) -> zbus::Result<u8>;
    #[zbus(property)]
    fn set_brightness(&self, v: u8) -> zbus::Result<()>;
    #[zbus(property)]
    fn mode(&self) -> zbus::Result<u8>;
    #[zbus(property)]
    fn set_mode(&self, v: u8) -> zbus::Result<()>;
    #[zbus(property)]
    fn interval(&self) -> zbus::Result<u8>;
    #[zbus(property)]
    fn set_interval(&self, v: u8) -> zbus::Result<()>;
    #[zbus(property)]
    fn show_on_boot(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_show_on_boot(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn show_on_shutdown(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_show_on_shutdown(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn show_on_sleep(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_show_on_sleep(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn show_on_battery(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_show_on_battery(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn show_on_lid_closed(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_show_on_lid_closed(&self, v: bool) -> zbus::Result<()>;
    #[zbus(property)]
    fn show_battery_warning(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn set_show_battery_warning(&self, v: bool) -> zbus::Result<()>;
}

/// Slash animations: asusd's numeric Mode and asusctl's name (read back from `asusctl slash set --mode` on the
/// GA403WM).
pub const SLASH_MODES: [(u8, &str); 16] = [
    (6, "Static"),
    (16, "Bounce"),
    (18, "Slash"),
    (19, "Loading"),
    (29, "BitStream"),
    (26, "Transmission"),
    (25, "Flow"),
    (37, "Flux"),
    (36, "Phantom"),
    (38, "Spectrum"),
    (50, "Hazard"),
    (51, "Interfacing"),
    (52, "Ramp"),
    (66, "GameOver"),
    (67, "Start"),
    (68, "Buzzer"),
];

pub fn slash_mode_name(mode: u8) -> String {
    SLASH_MODES
        .iter()
        .find(|m| m.0 == mode)
        .map_or_else(|| format!("Mode {mode}"), |m| m.1.to_string())
}

/// When the Slash bar plays on its own, in [`Slash::show`] order.
pub const SLASH_SHOW: [&str; 6] = [
    "Boot",
    "Shutdown",
    "Sleep",
    "On battery",
    "Lid closed",
    "Low battery warning",
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slash {
    pub enabled: bool,
    pub brightness: u8,
    pub mode: u8,
    /// 0–5, pause between repeats of the animation.
    pub interval: u8,
    pub show: [bool; 6],
}

async fn load_slash(s: &SlashProxy<'_>) -> zbus::Result<Slash> {
    Ok(Slash {
        enabled: s.enabled().await?,
        brightness: s.brightness().await?,
        mode: s.mode().await?,
        interval: s.interval().await?,
        show: [
            s.show_on_boot().await?,
            s.show_on_shutdown().await?,
            s.show_on_sleep().await?,
            s.show_on_battery().await?,
            s.show_on_lid_closed().await?,
            s.show_battery_warning().await?,
        ],
    })
}

#[proxy(
    interface = "dev.thanhnn.G14d1.Speaker",
    default_service = "dev.thanhnn.G14d",
    default_path = "/dev/thanhnn/G14d"
)]
pub trait Speaker {
    fn list_presets(&self) -> zbus::Result<Vec<(String, String, String)>>;
    fn set_preset(&self, id: &str) -> zbus::Result<()>;
    #[zbus(property)]
    fn preset(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn running(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn last_error(&self) -> zbus::Result<String>;
}

/// asusd platform profile values (`PlatformProfile*` properties).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Quiet,
    Balanced,
    Performance,
}

impl Profile {
    pub const ALL: [Profile; 3] = [Profile::Quiet, Profile::Balanced, Profile::Performance];

    pub fn to_u32(self) -> u32 {
        match self {
            Profile::Balanced => 0,
            Profile::Performance => 1,
            Profile::Quiet => 2,
        }
    }

    /// asusd also knows LowPower (3); it is shown as Quiet.
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Profile::Balanced,
            1 => Profile::Performance,
            _ => Profile::Quiet,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Profile::Quiet => "Quiet",
            Profile::Balanced => "Balanced",
            Profile::Performance => "Performance",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FanCurve {
    pub fan: String,
    pub pwm: [u8; 8],
    pub temp: [u8; 8],
    pub enabled: bool,
}

impl FanCurve {
    fn from_raw((fan, p, t, enabled): RawCurve) -> Self {
        Self {
            fan,
            pwm: [p.0, p.1, p.2, p.3, p.4, p.5, p.6, p.7],
            temp: [t.0, t.1, t.2, t.3, t.4, t.5, t.6, t.7],
            enabled,
        }
    }

    fn to_raw(&self) -> RawCurve {
        let p = self.pwm;
        let t = self.temp;
        (
            self.fan.clone(),
            (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]),
            (t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]),
            self.enabled,
        )
    }
}

/// An asus-armoury firmware attribute (`/xyz/ljones/asus_armoury/<key>`).
#[derive(Debug, Clone, PartialEq)]
pub struct Attr {
    pub key: String,
    pub value: i32,
    pub min: i32,
    pub max: i32,
    pub default: i32,
    pub possible: Vec<i32>,
}

#[derive(Debug, Clone)]
pub struct Aura {
    pub path: String,
    pub brightness: u32,
    pub data: LedModeData,
    pub modes: Vec<u32>,
    pub slash: Option<Slash>,
}

/// Everything the settings window shows from asusd.
#[derive(Debug, Clone)]
pub struct Asus {
    pub version: String,
    pub profile: Profile,
    pub on_ac: Profile,
    pub on_battery: Profile,
    pub charge_limit: u8,
    pub attrs: Vec<Attr>,
    pub aura: Option<Aura>,
}

impl Asus {
    pub fn attr(&self, key: &str) -> Option<&Attr> {
        self.attrs.iter().find(|a| a.key == key)
    }
}

#[derive(Debug, Clone)]
pub struct SpeakerState {
    /// (id, profile, name) in the daemon's order.
    pub presets: Vec<(String, String, String)>,
    pub current: String,
    pub running: bool,
    pub error: String,
}

#[derive(Debug, Clone)]
pub struct Buses {
    pub system: Connection,
    pub session: Connection,
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Why a g14d service could not be read: the pages show each case differently.
#[derive(Debug, Clone, PartialEq)]
pub enum Unavailable {
    /// Nobody owns the bus name: the daemon or service is not running (or not installed at all).
    NotRunning,
    /// The service runs but does not serve this interface yet.
    NotInstalled,
    Denied(String),
    Failed(String),
}

impl From<zbus::Error> for Unavailable {
    fn from(e: zbus::Error) -> Self {
        use zbus::fdo::Error as F;
        match &e {
            zbus::Error::FDO(f) => match **f {
                F::ServiceUnknown(_) | F::NameHasNoOwner(_) => Self::NotRunning,
                F::UnknownMethod(_)
                | F::UnknownObject(_)
                | F::UnknownInterface(_)
                | F::UnknownProperty(_) => Self::NotInstalled,
                F::AccessDenied(_) | F::AuthFailed(_) | F::InteractiveAuthorizationRequired(_) => {
                    Self::Denied(e.to_string())
                }
                _ => Self::Failed(e.to_string()),
            },
            zbus::Error::InterfaceNotFound => Self::NotInstalled,
            zbus::Error::MethodError(name, ..)
                if name.as_str().ends_with(".UnknownMethod")
                    || name.as_str().ends_with(".UnknownInterface")
                    || name.as_str().ends_with(".UnknownProperty") =>
            {
                Self::NotInstalled
            }
            _ => Self::Failed(e.to_string()),
        }
    }
}

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotRunning => f.write_str("not running"),
            Self::NotInstalled => f.write_str("not installed"),
            Self::Denied(e) => write!(f, "not allowed: {e}"),
            Self::Failed(e) => f.write_str(e),
        }
    }
}

pub async fn connect() -> Result<Buses, String> {
    Ok(Buses {
        system: Connection::system().await.map_err(err)?,
        session: Connection::session().await.map_err(err)?,
    })
}

/// Object paths below `root`, from the standard introspection XML.
async fn children(conn: &Connection, root: &str) -> Result<Vec<String>, String> {
    let proxy = zbus::fdo::IntrospectableProxy::builder(conn)
        .destination(ASUSD)
        .path(root.to_owned())
        .build()
        .await
        .map_err(err)?;
    let xml = proxy.introspect().await.map_err(err)?;
    Ok(xml
        .split("<node name=\"")
        .skip(1)
        .filter_map(|s| s.split('"').next())
        .filter(|n| !n.is_empty())
        .map(|n| format!("{root}/{n}"))
        .collect())
}

async fn armoury(conn: &Connection, key: &str) -> Result<ArmouryProxy<'static>, String> {
    ArmouryProxy::builder(conn)
        .path(format!("{ARMOURY_ROOT}/{key}"))
        .build()
        .await
        .map_err(err)
}

pub async fn load_asus(conn: Connection) -> Result<Asus, String> {
    let p = PlatformProxy::new(&conn).await.map_err(err)?;
    let mut attrs = Vec::new();
    for path in children(&conn, ARMOURY_ROOT).await.unwrap_or_default() {
        let key = path.rsplit('/').next().unwrap_or_default().to_owned();
        let a = armoury(&conn, &key).await?;
        attrs.push(Attr {
            value: a.current_value().await.map_err(err)?,
            min: a.min_value().await.unwrap_or(-1),
            max: a.max_value().await.unwrap_or(-1),
            default: a.default_value().await.unwrap_or(-1),
            possible: a.possible_values().await.unwrap_or_default(),
            key,
        });
    }
    let aura = match children(&conn, "/xyz/ljones/aura")
        .await?
        .into_iter()
        .next()
    {
        Some(path) => {
            let a = AuraProxy::builder(&conn)
                .path(path.clone())
                .build()
                .await
                .map_err(err)?;
            let s = SlashProxy::builder(&conn)
                .path(path.clone())
                .build()
                .await
                .map_err(err)?;
            let slash = load_slash(&s).await.ok();
            Some(Aura {
                brightness: a.brightness().await.map_err(err)?,
                data: a.led_mode_data().await.map_err(err)?,
                modes: a.supported_basic_modes().await.unwrap_or_default(),
                slash,
                path,
            })
        }
        None => None,
    };
    Ok(Asus {
        version: p.version().await.map_err(err)?,
        profile: Profile::from_u32(p.platform_profile().await.map_err(err)?),
        on_ac: Profile::from_u32(p.platform_profile_on_ac().await.map_err(err)?),
        on_battery: Profile::from_u32(p.platform_profile_on_battery().await.map_err(err)?),
        charge_limit: p.charge_control_end_threshold().await.map_err(err)?,
        attrs,
        aura,
    })
}

pub async fn load_curves(conn: Connection, profile: Profile) -> Result<Vec<FanCurve>, String> {
    let f = FanCurvesProxy::new(&conn).await.map_err(err)?;
    Ok(f.fan_curve_data(profile.to_u32())
        .await
        .map_err(err)?
        .into_iter()
        .map(FanCurve::from_raw)
        .collect())
}

pub async fn load_speaker(conn: Connection) -> Result<SpeakerState, String> {
    let s = SpeakerProxy::new(&conn).await.map_err(err)?;
    let presets = s.list_presets().await.map_err(|e| match e {
        zbus::Error::MethodError(name, _, _) if name.as_str().ends_with("ServiceUnknown") => {
            "The g14d daemon isn't running.".to_string()
        }
        e => format!("Can't reach the g14d daemon: {e}"),
    })?;
    Ok(SpeakerState {
        presets,
        current: s.preset().await.map_err(err)?,
        running: s.running().await.map_err(err)?,
        error: s.last_error().await.map_err(err)?,
    })
}

/// A change requested from the GUI.
#[derive(Debug, Clone)]
pub enum Write {
    ProfileOnAc(Profile),
    ProfileOnBattery(Profile),
    /// Switch now and remember it for the current power source (`true` = on battery).
    ProfileNow(Profile, bool),
    ChargeLimit(u8),
    FullChargeOnce,
    Attr(String, i32),
    AttrDefault(String),
    FanCurve(Profile, FanCurve),
    FanDefaults(Profile),
    FansEnabled(Profile, bool),
    AuraBrightness(String, u32),
    AuraMode(String, LedModeData),
    SlashEnabled(String, bool),
    SlashBrightness(String, u8),
    SlashMode(String, u8),
    SlashInterval(String, u8),
    /// Index into [`SLASH_SHOW`].
    SlashShow(String, usize, bool),
    SpeakerPreset(String),
}

async fn slash(sys: &Connection, path: String) -> Result<SlashProxy<'_>, String> {
    SlashProxy::builder(sys)
        .path(path)
        .build()
        .await
        .map_err(err)
}

pub async fn apply(buses: Buses, w: Write) -> Result<(), String> {
    let sys = &buses.system;
    match w {
        Write::ProfileOnAc(p) => {
            let px = PlatformProxy::new(sys).await.map_err(err)?;
            px.set_platform_profile_on_ac(p.to_u32()).await
        }
        Write::ProfileOnBattery(p) => {
            let px = PlatformProxy::new(sys).await.map_err(err)?;
            px.set_platform_profile_on_battery(p.to_u32()).await
        }
        Write::ProfileNow(p, on_battery) => {
            let px = PlatformProxy::new(sys).await.map_err(err)?;
            if on_battery {
                px.set_platform_profile_on_battery(p.to_u32()).await
            } else {
                px.set_platform_profile_on_ac(p.to_u32()).await
            }
            .map_err(err)?;
            px.set_platform_profile(p.to_u32()).await
        }
        Write::ChargeLimit(v) => {
            let px = PlatformProxy::new(sys).await.map_err(err)?;
            px.set_charge_control_end_threshold(v).await
        }
        Write::FullChargeOnce => {
            let px = PlatformProxy::new(sys).await.map_err(err)?;
            px.one_shot_full_charge().await
        }
        Write::Attr(key, v) => armoury(sys, &key).await?.set_current_value(v).await,
        Write::AttrDefault(key) => armoury(sys, &key).await?.restore_default().await,
        Write::FanCurve(p, c) => {
            let px = FanCurvesProxy::new(sys).await.map_err(err)?;
            px.set_fan_curve(p.to_u32(), c.to_raw()).await
        }
        Write::FanDefaults(p) => {
            let px = FanCurvesProxy::new(sys).await.map_err(err)?;
            px.set_curves_to_defaults(p.to_u32()).await
        }
        Write::FansEnabled(p, on) => {
            let px = FanCurvesProxy::new(sys).await.map_err(err)?;
            px.set_fan_curves_enabled(p.to_u32(), on).await
        }
        Write::AuraBrightness(path, v) => {
            let px = AuraProxy::builder(sys)
                .path(path)
                .build()
                .await
                .map_err(err)?;
            px.set_brightness(v).await
        }
        Write::SlashMode(path, v) => slash(sys, path).await?.set_mode(v).await,
        Write::SlashInterval(path, v) => slash(sys, path).await?.set_interval(v.min(5)).await,
        Write::SlashShow(path, i, v) => {
            let px = slash(sys, path).await?;
            match i {
                0 => px.set_show_on_boot(v).await,
                1 => px.set_show_on_shutdown(v).await,
                2 => px.set_show_on_sleep(v).await,
                3 => px.set_show_on_battery(v).await,
                4 => px.set_show_on_lid_closed(v).await,
                _ => px.set_show_battery_warning(v).await,
            }
        }
        Write::AuraMode(path, d) => {
            let px = AuraProxy::builder(sys)
                .path(path)
                .build()
                .await
                .map_err(err)?;
            px.set_led_mode_data(d).await
        }
        Write::SlashEnabled(path, v) => {
            let px = SlashProxy::builder(sys)
                .path(path)
                .build()
                .await
                .map_err(err)?;
            px.set_enabled(v).await
        }
        Write::SlashBrightness(path, v) => {
            let px = SlashProxy::builder(sys)
                .path(path)
                .build()
                .await
                .map_err(err)?;
            px.set_brightness(v).await
        }
        Write::SpeakerPreset(id) => {
            let px = SpeakerProxy::new(&buses.session).await.map_err(err)?;
            px.set_preset(&id).await
        }
    }
    .map_err(|e| match e {
        zbus::Error::MethodError(name, Some(msg), _) => format!("{name}: {msg}"),
        e => e.to_string(),
    })
}

/// Battery level and whether the charger is plugged in, from sysfs.
#[derive(Debug, Clone, Copy, Default)]
pub struct Power {
    pub percent: Option<u8>,
    pub on_ac: Option<bool>,
}

pub fn read_power() -> Power {
    let read = |p: &str| std::fs::read_to_string(p).ok().map(|s| s.trim().to_owned());
    let mut power = Power::default();
    if let Ok(dir) = std::fs::read_dir("/sys/class/power_supply") {
        for e in dir.flatten() {
            let path = e.path();
            let p = path.display();
            match read(&format!("{p}/type")).as_deref() {
                Some("Battery") => {
                    power.percent = read(&format!("{p}/capacity")).and_then(|s| s.parse().ok())
                }
                Some("Mains") => power.on_ac = read(&format!("{p}/online")).map(|s| s == "1"),
                _ => {}
            }
        }
    }
    power
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_values_match_asusd() {
        // asusctl reports PlatformProfileOnAc = 1 as Performance and OnBattery = 2 as Quiet on this laptop.
        assert_eq!(Profile::from_u32(1), Profile::Performance);
        assert_eq!(Profile::from_u32(2), Profile::Quiet);
        assert_eq!(Profile::from_u32(0), Profile::Balanced);
        for p in Profile::ALL {
            assert_eq!(Profile::from_u32(p.to_u32()), p);
        }
    }

    #[test]
    fn fan_curve_round_trips() {
        let raw: RawCurve = (
            "CPU".into(),
            (33, 45, 81, 99, 135, 147, 183, 219),
            (64, 66, 68, 70, 72, 74, 76, 78),
            false,
        );
        let c = FanCurve::from_raw(raw.clone());
        assert_eq!(c.pwm[7], 219);
        assert_eq!(c.temp[0], 64);
        assert_eq!(c.to_raw(), raw);
    }

    /// Writes to the real asusd: sets keyboard brightness one step up, reads it back, restores it.
    /// Run with `cargo test -p g14d-gui -- --ignored`.
    #[test]
    #[ignore = "changes keyboard brightness on the running laptop"]
    fn writes_keyboard_brightness_through_asusd() {
        zbus::block_on(async {
            let buses = connect().await.unwrap();
            let asus = load_asus(buses.system.clone()).await.unwrap();
            let aura = asus.aura.expect("keyboard lighting");
            let before = aura.brightness;
            let wanted = (before + 1) % 4;
            apply(
                buses.clone(),
                Write::AuraBrightness(aura.path.clone(), wanted),
            )
            .await
            .unwrap();
            let after = load_asus(buses.system.clone())
                .await
                .unwrap()
                .aura
                .unwrap()
                .brightness;
            apply(
                buses.clone(),
                Write::AuraBrightness(aura.path.clone(), before),
            )
            .await
            .unwrap();
            let restored = load_asus(buses.system.clone())
                .await
                .unwrap()
                .aura
                .unwrap()
                .brightness;
            println!("brightness {before} -> {after} -> {restored}");
            assert_eq!(after, wanted);
            assert_eq!(restored, before);
        });
    }
}
