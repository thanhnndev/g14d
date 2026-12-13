//! g14d-shell: bridge for shell plugins (Noctalia), which can run commands but cannot call D-Bus.
//!
//!   g14d-shell state                 print the state once
//!   g14d-shell watch                 print the state, then again on every change (D-Bus signals, no polling)
//!   g14d-shell set profile <quiet|balanced|performance>
//!   g14d-shell set speaker <preset id>
//!   g14d-shell set keyboard <0-3>
//!   g14d-shell set charge-once
//!   g14d-shell set charge-limit <20-100>
//!   g14d-shell set gpu-mode <hybrid|discrete>    (after a reboot)
//!   g14d-shell set rtx <on|off>
//!   g14d-shell set slash <on|off> | slash-mode <name> | slash-brightness <0-255> | slash-interval <0-5>
//!   g14d-shell set output|input <device name>
//!   g14d-shell set volume|mic-volume <0-150>
//!   g14d-shell set mute|mic-mute|noise <on|off>
//!
//! State format, one block per state: `key=value` lines, `preset=<id>|<profile>|<name>` lines,
//! `output=`/`input=<name>|<label>|<volume>|<mute>` lines, then `end`.
//! Line based so a Luau plugin can parse it without a JSON library.

use std::process::ExitCode;
use std::sync::mpsc;
use std::time::Duration;

use g14d_gui::audio::{self, AudioWrite};
use g14d_gui::dbus::{self, Buses, Profile, Write};
use g14d_gui::mic::{self, MicWrite};
use zbus::{Connection, MessageStream};

/// Signals that change what the panel shows.
const SYSTEM_RULES: [&str; 2] = [
    "type='signal',sender='xyz.ljones.Asusd',interface='org.freedesktop.DBus.Properties',member='PropertiesChanged'",
    "type='signal',sender='org.freedesktop.UPower',interface='org.freedesktop.DBus.Properties',member='PropertiesChanged'",
];
const SESSION_RULES: [&str; 1] = [
    "type='signal',sender='dev.thanhnn.G14d',interface='org.freedesktop.DBus.Properties',member='PropertiesChanged'",
];
/// Several properties change together (a profile switch moves PPT values too); print once per burst.
const SETTLE: Duration = Duration::from_millis(150);

fn clean(s: &str) -> String {
    s.replace(['\n', '|'], " ")
}

fn kv(out: &mut String, k: &str, v: impl AsRef<str>) {
    out.push_str(k);
    out.push('=');
    out.push_str(&clean(v.as_ref()));
    out.push('\n');
}

/// The GPU mode in effect since boot: which driver owns the connected internal panel. asusd reports the mode set
/// for the next boot, so the two differ until a restart.
fn active_mux() -> Option<&'static str> {
    for entry in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.contains("-eDP-") {
            continue;
        }
        let status = std::fs::read_to_string(entry.path().join("status")).unwrap_or_default();
        if status.trim() != "connected" {
            continue;
        }
        let card = name.split('-').next()?;
        let driver = std::fs::read_link(format!("/sys/class/drm/{card}/device/driver")).ok()?;
        return match driver.file_name()?.to_str()? {
            "nvidia" | "nouveau" => Some("discrete"),
            _ => Some("hybrid"),
        };
    }
    None
}

async fn render(buses: &Buses) -> String {
    let mut out = String::new();
    let power = dbus::read_power();
    kv(
        &mut out,
        "battery",
        power.percent.map(|p| p.to_string()).unwrap_or_default(),
    );
    kv(
        &mut out,
        "on_battery",
        (power.on_ac == Some(false)).to_string(),
    );
    match dbus::load_asus(buses.system.clone()).await {
        Ok(a) => {
            kv(&mut out, "asusd", a.version.clone());
            kv(&mut out, "profile", a.profile.name().to_lowercase());
            kv(&mut out, "profile_ac", a.on_ac.name().to_lowercase());
            kv(
                &mut out,
                "profile_battery",
                a.on_battery.name().to_lowercase(),
            );
            kv(&mut out, "charge_limit", a.charge_limit.to_string());
            if let Some(m) = a.attr("gpu_mux_mode") {
                kv(
                    &mut out,
                    "gpu_mux",
                    if m.value == 0 { "discrete" } else { "hybrid" },
                );
            }
            if let Some(active) = active_mux() {
                kv(&mut out, "gpu_active", active);
            }
            if let Some(d) = a.attr("dgpu_disable") {
                kv(&mut out, "dgpu", if d.value == 1 { "off" } else { "on" });
            }
            if let Some(aura) = &a.aura {
                kv(&mut out, "keyboard", aura.brightness.to_string());
                if let Some(sl) = aura.slash {
                    kv(&mut out, "slash", if sl.enabled { "on" } else { "off" });
                    kv(&mut out, "slash_brightness", sl.brightness.to_string());
                    kv(&mut out, "slash_mode", dbus::slash_mode_name(sl.mode));
                    kv(&mut out, "slash_interval", sl.interval.to_string());
                    let names: Vec<&str> = dbus::SLASH_MODES.iter().map(|m| m.1).collect();
                    kv(&mut out, "slash_modes", names.join(","));
                }
            }
        }
        Err(e) => kv(&mut out, "asusd_error", e),
    }
    match dbus::load_speaker(buses.session.clone()).await {
        Ok(s) => {
            kv(&mut out, "speaker", s.current.clone());
            kv(&mut out, "speaker_running", s.running.to_string());
            kv(&mut out, "speaker_error", s.error.clone());
            for (id, profile, name) in &s.presets {
                out.push_str(&format!(
                    "preset={}|{}|{}\n",
                    clean(id),
                    clean(profile),
                    clean(name)
                ));
            }
        }
        Err(e) => kv(&mut out, "speaker_error", e),
    }
    kv(
        &mut out,
        "noise",
        match mic::load(buses.session.clone()).await {
            Ok(m) if m.enabled => "on".into(),
            Ok(_) => "off".into(),
            Err(e) => format!("missing {e}"),
        },
    );
    match audio::load() {
        Ok(a) => {
            kv(&mut out, "default_output", a.default_output);
            kv(&mut out, "default_input", a.default_input);
            for (key, list) in [("output", a.outputs), ("input", a.inputs)] {
                for d in list {
                    out.push_str(&format!(
                        "{key}={}|{}|{}|{}\n",
                        clean(&d.name),
                        clean(&d.label),
                        d.volume,
                        d.mute
                    ));
                }
            }
        }
        Err(e) => kv(&mut out, "audio_error", e),
    }
    out.push_str("end\n");
    out
}

/// Forward every message matching `rules` on `conn` as a tick; reconnect-free: the bus outlives us.
fn listen(conn: Connection, rules: &'static [&'static str], tx: mpsc::Sender<()>) {
    for rule in rules {
        let conn = conn.clone();
        let tx = tx.clone();
        std::thread::spawn(move || {
            zbus::block_on(async move {
                let Ok(stream) = MessageStream::for_match_rule(*rule, &conn, None).await else {
                    eprintln!("g14d-shell: cannot watch {rule}");
                    return;
                };
                let mut stream = std::pin::pin!(stream);
                while std::future::poll_fn(|cx| {
                    zbus::export::futures_core::Stream::poll_next(stream.as_mut(), cx)
                })
                .await
                .is_some()
                {
                    if tx.send(()).is_err() {
                        return;
                    }
                }
            });
        });
    }
}

/// Device, default and volume changes from the sound server. Stream events (sink-input, source-output) are
/// ignored: they come with every app that plays or records.
fn listen_audio(tx: mpsc::Sender<()>) {
    std::thread::spawn(move || {
        use std::io::BufRead as _;
        let Ok(mut child) = std::process::Command::new("pactl")
            .arg("subscribe")
            .env("LC_ALL", "C")
            .stdout(std::process::Stdio::piped())
            .spawn()
        else {
            eprintln!("g14d-shell: cannot run `pactl subscribe`");
            return;
        };
        let Some(stdout) = child.stdout.take() else {
            return;
        };
        for line in std::io::BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            let relevant = [" on sink #", " on source #", " on server", " on card #"]
                .iter()
                .any(|k| line.contains(k));
            if relevant && tx.send(()).is_err() {
                break;
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    });
}

fn watch(buses: Buses) -> ExitCode {
    let (tx, rx) = mpsc::channel();
    listen_audio(tx.clone());
    listen(buses.system.clone(), &SYSTEM_RULES, tx.clone());
    listen(buses.session.clone(), &SESSION_RULES, tx);
    let mut last = String::new();
    loop {
        let state = zbus::block_on(render(&buses));
        if state != last {
            print!("{state}");
            use std::io::Write as _;
            if std::io::stdout().flush().is_err() {
                return ExitCode::SUCCESS; // the plugin went away
            }
            last = state;
        }
        if rx.recv().is_err() {
            return ExitCode::FAILURE;
        }
        while rx.recv_timeout(SETTLE).is_ok() {}
    }
}

fn on_off(v: &str) -> Result<bool, String> {
    match v {
        "on" | "true" | "1" => Ok(true),
        "off" | "false" | "0" => Ok(false),
        _ => Err(format!("expected on or off, got `{v}`")),
    }
}

fn percent(v: &str) -> Result<u32, String> {
    v.parse::<f64>()
        .map(|p| p.round().clamp(0.0, 150.0) as u32)
        .map_err(|_| format!("bad volume `{v}`"))
}

fn aura_path(buses: &Buses) -> Result<String, String> {
    Ok(zbus::block_on(dbus::load_asus(buses.system.clone()))?
        .aura
        .ok_or("no keyboard lighting")?
        .path)
}

fn set(buses: Buses, what: &str, value: Option<&str>) -> Result<(), String> {
    let sound = match (what, value) {
        ("output", Some(v)) => Some(AudioWrite::Output(v.into())),
        ("input", Some(v)) => Some(AudioWrite::Input(v.into())),
        ("volume", Some(v)) => Some(AudioWrite::OutputVolume(percent(v)?)),
        ("mic-volume", Some(v)) => Some(AudioWrite::InputVolume(percent(v)?)),
        ("mute", Some(v)) => Some(AudioWrite::OutputMute(on_off(v)?)),
        ("mic-mute", Some(v)) => Some(AudioWrite::InputMute(on_off(v)?)),
        _ => None,
    };
    if let Some(w) = sound {
        return audio::apply(w);
    }
    if let ("noise", Some(v)) = (what, value) {
        return zbus::block_on(mic::apply(buses.session, MicWrite::Enabled(on_off(v)?)));
    }
    let w = match (what, value) {
        ("profile", Some(v)) => {
            let p = Profile::ALL
                .into_iter()
                .find(|p| p.name().eq_ignore_ascii_case(v))
                .ok_or_else(|| format!("unknown profile `{v}`"))?;
            Write::ProfileNow(p, dbus::read_power().on_ac == Some(false))
        }
        ("speaker", Some(id)) => Write::SpeakerPreset(id.to_string()),
        ("slash", Some(v)) => Write::SlashEnabled(aura_path(&buses)?, on_off(v)?),
        ("slash-brightness", Some(v)) => Write::SlashBrightness(
            aura_path(&buses)?,
            v.parse().map_err(|_| format!("bad brightness `{v}`"))?,
        ),
        ("slash-mode", Some(v)) => {
            let mode = dbus::SLASH_MODES
                .iter()
                .find(|m| m.1.eq_ignore_ascii_case(v))
                .ok_or_else(|| format!("unknown animation `{v}`"))?
                .0;
            Write::SlashMode(aura_path(&buses)?, mode)
        }
        ("slash-interval", Some(v)) => Write::SlashInterval(
            aura_path(&buses)?,
            v.parse().map_err(|_| format!("bad interval `{v}`"))?,
        ),
        ("keyboard", Some(v)) => {
            let level: u32 = v.parse().map_err(|_| format!("bad level `{v}`"))?;
            let path = zbus::block_on(dbus::load_asus(buses.system.clone()))?
                .aura
                .ok_or("no keyboard lighting")?
                .path;
            Write::AuraBrightness(path, level.min(3))
        }
        ("charge-once", None) => Write::FullChargeOnce,
        ("gpu-mode", Some(v)) => Write::Attr(
            "gpu_mux_mode".into(),
            match v {
                "hybrid" => 1,
                "discrete" => 0,
                _ => return Err(format!("unknown GPU mode `{v}`")),
            },
        ),
        ("rtx", Some(v)) => Write::Attr("dgpu_disable".into(), i32::from(!on_off(v)?)),
        ("charge-limit", Some(v)) => {
            let pct: u8 = v.parse().map_err(|_| format!("bad charge limit `{v}`"))?;
            Write::ChargeLimit(pct.clamp(20, 100))
        }
        _ => return Err(format!("unknown setting `{what}`")),
    };
    zbus::block_on(dbus::apply(buses, w))
}

const USAGE: &str = "usage: g14d-shell state | watch | set profile <quiet|balanced|performance> | \
set speaker <id> | set keyboard <0-3> | set charge-once | set charge-limit <20-100> | set gpu-mode <hybrid|discrete> | set rtx <on|off> | set slash <on|off> | set slash-mode <name> | set slash-brightness <0-255> | \
set slash-interval <0-5> | set output|input <device> | \
set volume|mic-volume <0-150> | set mute|mic-mute|noise <on|off>";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let buses = match zbus::block_on(dbus::connect()) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("g14d-shell: D-Bus: {e}");
            return ExitCode::FAILURE;
        }
    };
    match args.as_slice() {
        ["state"] => {
            print!("{}", zbus::block_on(render(&buses)));
            ExitCode::SUCCESS
        }
        ["watch"] => watch(buses),
        ["set", what, rest @ ..] => match set(buses, what, rest.first().copied()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("g14d-shell: {e}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
