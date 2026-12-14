//! `g14 setup`: the per-user steps after the files are installed (by `install.sh` or a package), and `--undo`.
//!
//! 1. Check the model: the speaker presets are measured on the GA403WM only; elsewhere the speaker part is disabled
//!    in `~/.config/g14d/config` (unless `--force`).
//! 2. `systemctl --user enable --now g14d.service`, wait for the "G14 Speakers" sink.
//! 3. Make it the default sink without a jump in loudness: the virtual sink takes the speakers' current volume and
//!    the speakers go to 100 % (the volume now acts after the processing). The previous default and volume are saved in
//!    `~/.local/state/g14d/setup` for `--undo`.
//! 4. The internal mic's capture level to 35 % (on the GA403WM): higher clips its ADC (measured: 45 % and 100 % clip),
//!    and G14 Mic works on this raw level. The previous level is saved for `--undo`.
//! 5. Without Noctalia (which has the g14d panel), enable the tray: `g14d-tray.service`.
//!
//! Every step prints what it does; nothing needs root.

use g14d_core::filter_chain::Target;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::thread::sleep;
use std::time::{Duration, Instant};

const MODEL: &str = "GA403WM";
const SINK_WAIT: Duration = Duration::from_secs(10);
/// Capture level of the internal mic: the highest that does not clip the ALSA ADC on the GA403WM.
pub const MIC_PERCENT: u32 = 35;

fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
}

fn xdg(var: &str, fallback: &str) -> PathBuf {
    std::env::var_os(var)
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(fallback))
}

fn config_path() -> PathBuf {
    xdg("XDG_CONFIG_HOME", ".config").join("g14d/config")
}

fn backup_path() -> PathBuf {
    xdg("XDG_STATE_HOME", ".local/state").join("g14d/setup")
}

fn run(cmd: &str, args: &[&str]) -> Result<String, String> {
    let out = Command::new(cmd)
        .args(args)
        .output()
        .map_err(|e| format!("{cmd}: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        Err(format!(
            "{cmd} {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ))
    }
}

fn have(cmd: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {cmd} >/dev/null")])
        .status()
        .is_ok_and(|s| s.success())
}

fn board() -> String {
    fs::read_to_string("/sys/class/dmi/id/board_name")
        .unwrap_or_default()
        .trim()
        .to_string()
}

/// First percentage in `pactl get-sink-volume` output, e.g. `Volume: front-left: 6553 /  10% / -60,00 dB, ...` → 10.
pub fn parse_volume_percent(out: &str) -> Option<u32> {
    out.split('/')
        .nth(1)?
        .trim()
        .strip_suffix('%')?
        .trim()
        .parse()
        .ok()
}

fn volume(sink: &str) -> Option<u32> {
    parse_volume_percent(&run("pactl", &["get-sink-volume", sink]).ok()?)
}

/// The internal mic: the ALSA source whose active port is the internal mic, in `pactl list sources` output.
pub fn internal_mic(list: &str) -> Option<String> {
    let mut name = None;
    for line in list.lines().map(str::trim) {
        if let Some(n) = line.strip_prefix("Name: ") {
            name = Some(n.to_string());
        } else if let Some(port) = line.strip_prefix("Active Port: ")
            && port.contains("internal-mic")
            && name
                .as_deref()
                .is_some_and(|n| n.starts_with("alsa_input."))
        {
            return name;
        }
    }
    None
}

fn sink_exists(sink: &str) -> bool {
    run("pactl", &["list", "short", "sinks"])
        .is_ok_and(|o| o.lines().any(|l| l.split('\t').nth(1) == Some(sink)))
}

fn read_kv(path: &PathBuf) -> BTreeMap<String, String> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            l.split_once('=')
                .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
        })
        .filter(|(k, _)| !k.starts_with('#'))
        .collect()
}

fn write_kv(path: &PathBuf, header: &str, kv: &BTreeMap<String, String>) -> Result<(), String> {
    if let Some(d) = path.parent() {
        fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let mut text = format!("# {header}\n");
    for (k, v) in kv {
        text.push_str(&format!("{k} = {v}\n"));
    }
    fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn step(msg: &str) {
    println!("==> {msg}");
}

pub fn setup(force: bool, tray: Option<bool>) -> Result<(), String> {
    for cmd in ["systemctl", "pactl"] {
        if !have(cmd) {
            return Err(format!(
                "`{cmd}` not found (pactl comes with pipewire-pulse / libpulse)"
            ));
        }
    }
    let target = Target::ga403wm_speakers();
    let virtual_sink = format!("{}.input", target.node_prefix);

    let board = board();
    let speakers = board == MODEL || force;
    let cfg = config_path();
    if speakers {
        step(&format!("model {board}: speaker processing on"));
    } else {
        step(&format!(
            "model `{board}` is not the {MODEL}: the speaker presets are measured on the {MODEL} only"
        ));
        let mut kv = read_kv(&cfg);
        kv.insert("speaker.enabled".into(), "false".into());
        write_kv(
            &cfg,
            "g14d config (key = value); speaker processing off: not a GA403WM",
            &kv,
        )?;
        println!(
            "    wrote speaker.enabled = false to {} (rerun with --force to use them anyway)",
            cfg.display()
        );
    }

    step("enable and start g14d.service (systemd --user)");
    run("systemctl", &["--user", "daemon-reload"])?;
    run("systemctl", &["--user", "enable", "--now", "g14d.service"])?;

    if speakers {
        step(&format!("wait for the \"{}\" sink", target.description));
        let deadline = Instant::now() + SINK_WAIT;
        while !sink_exists(&virtual_sink) {
            if Instant::now() > deadline {
                return Err(format!(
                    "{virtual_sink} did not appear; see `journalctl --user -u g14d` and `g14 speaker get`"
                ));
            }
            sleep(Duration::from_millis(200));
        }

        let previous = run("pactl", &["get-default-sink"]).unwrap_or_default();
        if previous == virtual_sink {
            step("already the default sink, volumes left as they are");
        } else {
            let hw_volume = volume(&target.sink).unwrap_or(30);
            let mut backup = read_kv(&backup_path());
            backup.insert("previous_default_sink".to_string(), previous.clone());
            backup.insert("speaker_volume_percent".to_string(), hw_volume.to_string());
            write_kv(
                &backup_path(),
                "written by `g14 setup`, read by `g14 setup --undo`",
                &backup,
            )?;
            step(&format!(
                "make \"{}\" the default sink at {hw_volume} % (the speakers' volume until now), speakers to 100 %",
                target.description
            ));
            run(
                "pactl",
                &["set-sink-volume", &virtual_sink, &format!("{hw_volume}%")],
            )?;
            run("pactl", &["set-default-sink", &virtual_sink])?;
            run("pactl", &["set-sink-volume", &target.sink, "100%"])?;
            println!("    previous default `{previous}` saved for `g14 setup --undo`");
        }
    }

    if speakers {
        set_mic_level()?;
    }

    let want_tray = tray.unwrap_or_else(|| !have("noctalia"));
    if want_tray {
        step("enable the tray (g14d-tray.service)");
        if let Err(e) = run(
            "systemctl",
            &["--user", "enable", "--now", "g14d-tray.service"],
        ) {
            println!("    tray not started: {e}");
        }
    } else {
        let bar = fs::read_to_string(xdg("XDG_CONFIG_HOME", ".config").join("noctalia/bar.toml"))
            .unwrap_or_default();
        if bar.contains("thanhnn/g14d") {
            step("Noctalia found, the g14d widget is already on the bar");
        } else {
            step("Noctalia found: add the g14d widget instead of the tray");
            println!(
                "    Noctalia settings → Bar → add \"g14d\", or add \"thanhnn/g14d:button\" to a section in bar.toml"
            );
        }
    }
    step("done. Try: g14 speaker list; g14 speaker set music; g14d-gui");
    Ok(())
}

/// Internal mic to [`MIC_PERCENT`]; the level before the first `g14 setup` is kept for `--undo`.
fn set_mic_level() -> Result<(), String> {
    let Some(mic) = run("pactl", &["list", "sources"])
        .ok()
        .as_deref()
        .and_then(internal_mic)
    else {
        step(
            "internal mic not found (no ALSA source on the internal-mic port), capture level left as it is",
        );
        return Ok(());
    };
    let now = run("pactl", &["get-source-volume", &mic])
        .ok()
        .as_deref()
        .and_then(parse_volume_percent);
    let mut backup = read_kv(&backup_path());
    if !backup.contains_key("mic_volume_percent")
        && let Some(v) = now
    {
        backup.insert("mic_source".into(), mic.clone());
        backup.insert("mic_volume_percent".into(), v.to_string());
        write_kv(
            &backup_path(),
            "written by `g14 setup`, read by `g14 setup --undo`",
            &backup,
        )?;
    }
    if now == Some(MIC_PERCENT) {
        step(&format!("internal mic already at {MIC_PERCENT} %"));
        return Ok(());
    }
    step(&format!(
        "internal mic capture level to {MIC_PERCENT} % (was {}): higher clips the mic",
        now.map_or("unknown".to_string(), |v| format!("{v} %"))
    ));
    run(
        "pactl",
        &["set-source-volume", &mic, &format!("{MIC_PERCENT}%")],
    )?;
    Ok(())
}

pub fn undo() -> Result<(), String> {
    let target = Target::ga403wm_speakers();
    let virtual_sink = format!("{}.input", target.node_prefix);
    let backup = read_kv(&backup_path());

    if have("pactl") && run("pactl", &["get-default-sink"]).is_ok_and(|d| d == virtual_sink) {
        // Keep the loudness: the speakers take the volume the virtual sink had.
        let v = volume(&virtual_sink)
            .or_else(|| {
                backup
                    .get("speaker_volume_percent")
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(30);
        let previous = backup
            .get("previous_default_sink")
            .filter(|s| !s.is_empty() && *s != &virtual_sink && sink_exists(s))
            .cloned()
            .unwrap_or_else(|| target.sink.clone());
        step(&format!(
            "default sink back to `{previous}`, speakers at {v} %"
        ));
        let _ = run(
            "pactl",
            &["set-sink-volume", &target.sink, &format!("{v}%")],
        );
        run("pactl", &["set-default-sink", &previous])?;
    }
    if let (Some(mic), Some(v)) = (backup.get("mic_source"), backup.get("mic_volume_percent"))
        && have("pactl")
    {
        step(&format!("internal mic capture level back to {v} %"));
        let _ = run("pactl", &["set-source-volume", mic, &format!("{v}%")]);
    }
    if have("systemctl") {
        step("stop and disable g14d.service and g14d-tray.service");
        for unit in ["g14d-tray.service", "g14d.service"] {
            let _ = run("systemctl", &["--user", "disable", "--now", unit]);
        }
    }
    let _ = fs::remove_file(backup_path());
    step("done (config in ~/.config/g14d and the saved preset in ~/.local/state/g14d are kept)");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pactl_volume() {
        let out = "Volume: front-left: 6553 /  10% / -60,00 dB,   front-right: 6553 /  10% / -60,00 dB\n        balance 0,00";
        assert_eq!(parse_volume_percent(out), Some(10));
        assert_eq!(
            parse_volume_percent("Volume: front-left: 65536 / 100% / 0,00 dB"),
            Some(100)
        );
        assert_eq!(parse_volume_percent("garbage"), None);
    }

    #[test]
    fn finds_the_internal_mic() {
        let list = "Source #49\n\tName: alsa_output.pci-0000_65_00.6.analog-stereo.monitor\n\tActive Port: analog-output-speaker\n\nSource #51\n\tName: alsa_input.pci-0000_65_00.6.analog-stereo\n\tActive Port: analog-input-internal-mic\n\nSource #90\n\tName: g14d.mic\n";
        assert_eq!(
            internal_mic(list).as_deref(),
            Some("alsa_input.pci-0000_65_00.6.analog-stereo")
        );
        let headset = list.replace("analog-input-internal-mic", "analog-input-headset-mic");
        assert_eq!(internal_mic(&headset), None);
    }
}
