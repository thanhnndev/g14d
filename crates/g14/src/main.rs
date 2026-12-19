//! g14: command-line client for g14d. `get`/`set` talk to the running daemon over the session bus; the other speaker
//! commands work offline.

use g14d_core::SpeakerPreset;
use g14d_core::filter_chain::{Target, controls, props_json, render, switch_steps};
use std::process::ExitCode;
use zbus::proxy;

mod camera;
mod defaults;
mod display;
mod face;

mod setup;

#[proxy(
    interface = "dev.thanhnn.G14d1.Speaker",
    default_service = "dev.thanhnn.G14d",
    default_path = "/dev/thanhnn/G14d"
)]
trait Speaker {
    fn set_preset(&self, id: &str) -> zbus::Result<()>;
    #[zbus(property)]
    fn preset(&self) -> zbus::Result<String>;
    #[zbus(property)]
    fn running(&self) -> zbus::Result<bool>;
    #[zbus(property)]
    fn last_error(&self) -> zbus::Result<String>;
}

/// Run `f` against the daemon's speaker interface.
fn with_daemon<T>(f: impl AsyncFnOnce(&SpeakerProxy<'_>) -> zbus::Result<T>) -> Result<T, String> {
    zbus::block_on(async {
        let conn = zbus::Connection::session().await?;
        let proxy = SpeakerProxy::new(&conn).await?;
        f(&proxy).await
    })
    .map_err(|e| match e {
        zbus::Error::MethodError(name, Some(msg), _) => format!("{name}: {msg}"),
        e => format!(
            "g14d is not reachable on the session bus ({}): {e}",
            g14d_core::dbus::NAME
        ),
    })
}

/// `g14 about` / `g14 --version`.
const ABOUT: &str = concat!(
    "g14 ",
    env!("CARGO_PKG_VERSION"),
    " (g14d, MIT license)\nby thanhnndev  https://github.com/thanhnndev\nsource         https://github.com/thanhnndev/g14d\nsponsor        https://github.com/sponsors/thanhnndev\nko-fi          https://ko-fi.com/thanhnndev"
);

const USAGE: &str = "usage:
  g14 about | --version          version, author and where to support g14d
  g14 setup [--force] [--tray|--no-tray]  per-user setup after install: start g14d, make \"G14 Speakers\" the default
  g14 setup --undo               undo it: previous default sink and volume back, services disabled
  g14 speaker get                show the daemon's preset and whether its filter-chain runs
  g14 speaker set <preset>       switch the daemon to a preset (click-free) and remember it
  g14 speaker list               list speaker presets: id, measured state, name
  g14 speaker render <preset>    print the PipeWire filter-chain config for a preset
  g14 speaker controls <preset>  print the Props JSON that switches a running filter to a preset (48 kHz)
  g14 speaker switch <preset>    print the click-free switch: lines of <wait ms> <Props JSON> (48 kHz)
  g14 speaker measured <preset>  print the measured 1 kHz gain per input level (dBFS gain_dB)";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["about" | "--version" | "-V"] => {
            println!("{ABOUT}");
            ExitCode::SUCCESS
        }
        ["face", rest @ ..] => match face::run(rest) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("g14: {e}");
                ExitCode::FAILURE
            }
        },

        ["camera", rest @ ..] => match camera::run(rest) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) if e.starts_with("usage:") => {
                eprintln!("{e}");
                ExitCode::from(2)
            }
            Err(e) => {
                eprintln!("g14: {e}");
                ExitCode::FAILURE
            }
        },

        ["defaults", rest @ ..] => match defaults::run(rest) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) if e.starts_with("usage:") => {
                eprintln!("{e}");
                ExitCode::from(2)
            }
            Err(e) => {
                eprintln!("g14: {e}");
                ExitCode::FAILURE
            }
        },

        ["display", rest @ ..] => match display::run(rest) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) if e.starts_with("usage:") => {
                eprintln!("{e}");
                ExitCode::from(2)
            }
            Err(e) => {
                eprintln!("g14: {e}");
                ExitCode::FAILURE
            }
        },

        ["setup", "--undo"] => match setup::undo() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("g14 setup --undo: {e}");
                ExitCode::FAILURE
            }
        },
        ["setup", flags @ ..] => {
            let mut force = false;
            let mut tray = None;
            for f in flags {
                match *f {
                    "--force" => force = true,
                    "--tray" => tray = Some(true),
                    "--no-tray" => tray = Some(false),
                    _ => {
                        eprintln!("{USAGE}");
                        return ExitCode::from(2);
                    }
                }
            }
            match setup::setup(force, tray) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("g14 setup: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        ["speaker", "get"] => {
            match with_daemon(async |p| {
                Ok((p.preset().await?, p.running().await?, p.last_error().await?))
            }) {
                Ok((preset, running, err)) => {
                    let name = SpeakerPreset::from_id(&preset).map_or(String::new(), |p| p.name());
                    println!("preset  {preset} ({name})");
                    println!("running {}", if running { "yes" } else { "no" });
                    if !err.is_empty() {
                        println!("error   {err}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("{e}");
                    ExitCode::FAILURE
                }
            }
        }
        ["speaker", "set", id] => {
            if SpeakerPreset::from_id(id).is_none() {
                eprintln!("unknown preset `{id}` (see `g14 speaker list`)");
                return ExitCode::from(2);
            }
            match with_daemon(async |p| p.set_preset(id).await) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("{e}");
                    ExitCode::FAILURE
                }
            }
        }
        ["speaker", "list"] => {
            // Columns: id, measured state (`-` for off), name. tools/verify reads the first two.
            for p in SpeakerPreset::ALL {
                let state = p.state_label().unwrap_or_else(|| "-".into());
                println!("{:<32} {state:<18} {}", p.id(), p.name());
            }
            ExitCode::SUCCESS
        }
        ["speaker", "render", id] => match SpeakerPreset::from_id(id) {
            Some(p) => {
                print!(
                    "{}",
                    render(&p.chain_or_flat(), &Target::ga403wm_speakers())
                );
                ExitCode::SUCCESS
            }
            None => {
                eprintln!("unknown preset `{id}`\n{USAGE}");
                ExitCode::FAILURE
            }
        },
        ["speaker", "controls", id] => match SpeakerPreset::from_id(id) {
            Some(p) => {
                println!("{}", props_json(&controls(&p.chain_or_flat(), 48_000.0)));
                ExitCode::SUCCESS
            }
            None => {
                eprintln!("unknown preset `{id}`\n{USAGE}");
                ExitCode::FAILURE
            }
        },
        ["speaker", "switch", id] => match SpeakerPreset::from_id(id) {
            Some(p) => {
                for step in switch_steps(&p.chain_or_flat(), 48_000.0) {
                    println!("{} {}", step.wait_ms, props_json(&step.controls));
                }
                ExitCode::SUCCESS
            }
            None => {
                eprintln!("unknown preset `{id}`\n{USAGE}");
                ExitCode::FAILURE
            }
        },
        ["speaker", "measured", id] => {
            match SpeakerPreset::from_id(id).and_then(|p| p.measured()) {
                Some(m) => {
                    for (level, gain) in g14d_core::measured::LEVELS_DBFS.iter().zip(m.gain_db) {
                        println!("{level} {gain}");
                    }
                    ExitCode::SUCCESS
                }
                None => {
                    eprintln!("no measurement for preset `{id}`\n{USAGE}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!(
                "{USAGE}{}{}{}{}",
                face::USAGE,
                display::USAGE,
                camera::USAGE,
                defaults::USAGE
            );
            ExitCode::from(2)
        }
    }
}
