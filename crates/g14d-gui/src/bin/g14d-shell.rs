//! g14d-shell: bridge for shell plugins (Noctalia), which can run commands but cannot call D-Bus.
//!
//!   g14d-shell state                 print the state once
//!   g14d-shell watch                 print the state, then again on every change (D-Bus signals, no polling)
//!   g14d-shell set profile <quiet|balanced|performance>
//!   g14d-shell set speaker <preset id>
//!   g14d-shell set keyboard <0-3>
//!   g14d-shell set charge-once
//!
//! State format, one block per state: `key=value` lines, `preset=<id>|<profile>|<name>` lines, then `end`.
//! Line based so a Luau plugin can parse it without a JSON library.

use std::process::ExitCode;
use std::sync::mpsc;
use std::time::Duration;

use g14d_gui::dbus::{self, Buses, Profile, Write};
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

async fn render(buses: &Buses) -> String {
    let mut out = String::new();
    let mut kv = |k: &str, v: String| {
        out.push_str(k);
        out.push('=');
        out.push_str(&clean(&v));
        out.push('\n');
    };
    let power = dbus::read_power();
    kv(
        "battery",
        power.percent.map(|p| p.to_string()).unwrap_or_default(),
    );
    kv("on_battery", (power.on_ac == Some(false)).to_string());
    match dbus::load_asus(buses.system.clone()).await {
        Ok(a) => {
            kv("asusd", a.version.clone());
            kv("profile", a.profile.name().to_lowercase());
            kv("profile_ac", a.on_ac.name().to_lowercase());
            kv("profile_battery", a.on_battery.name().to_lowercase());
            kv("charge_limit", a.charge_limit.to_string());
            if let Some(m) = a.attr("gpu_mux_mode") {
                kv(
                    "gpu_mux",
                    if m.value == 0 { "discrete" } else { "hybrid" }.into(),
                );
            }
            if let Some(d) = a.attr("dgpu_disable") {
                kv("dgpu", if d.value == 1 { "off" } else { "on" }.into());
            }
            if let Some(aura) = &a.aura {
                kv("keyboard", aura.brightness.to_string());
            }
        }
        Err(e) => kv("asusd_error", e),
    }
    match dbus::load_speaker(buses.session.clone()).await {
        Ok(s) => {
            kv("speaker", s.current.clone());
            kv("speaker_running", s.running.to_string());
            kv("speaker_error", s.error.clone());
            for (id, profile, name) in &s.presets {
                out.push_str(&format!(
                    "preset={}|{}|{}\n",
                    clean(id),
                    clean(profile),
                    clean(name)
                ));
            }
        }
        Err(e) => kv("speaker_error", e),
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

fn watch(buses: Buses) -> ExitCode {
    let (tx, rx) = mpsc::channel();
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

fn set(buses: Buses, what: &str, value: Option<&str>) -> Result<(), String> {
    let w = match (what, value) {
        ("profile", Some(v)) => {
            let p = Profile::ALL
                .into_iter()
                .find(|p| p.name().eq_ignore_ascii_case(v))
                .ok_or_else(|| format!("unknown profile `{v}`"))?;
            Write::ProfileNow(p, dbus::read_power().on_ac == Some(false))
        }
        ("speaker", Some(id)) => Write::SpeakerPreset(id.to_string()),
        ("keyboard", Some(v)) => {
            let level: u32 = v.parse().map_err(|_| format!("bad level `{v}`"))?;
            let path = zbus::block_on(dbus::load_asus(buses.system.clone()))?
                .aura
                .ok_or("no keyboard lighting")?
                .path;
            Write::AuraBrightness(path, level.min(3))
        }
        ("charge-once", None) => Write::FullChargeOnce,
        _ => return Err(format!("unknown setting `{what}`")),
    };
    zbus::block_on(dbus::apply(buses, w))
}

const USAGE: &str = "usage: g14d-shell state | watch | set profile <quiet|balanced|performance> | \
set speaker <id> | set keyboard <0-3> | set charge-once";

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
