//! g14: command-line client for g14d. Only offline commands exist so far; see ROADMAP.md.

use g14d_core::SpeakerPreset;
use g14d_core::filter_chain::{Target, controls, props_json, render, switch_steps};
use std::process::ExitCode;

const USAGE: &str = "usage:
  g14 speaker list               list speaker presets
  g14 speaker render <preset>    print the PipeWire filter-chain config for a preset
  g14 speaker controls <preset>  print the Props JSON that switches a running filter to a preset (48 kHz)
  g14 speaker switch <preset>    print the click-free switch: lines of <wait ms> <Props JSON> (48 kHz)
  g14 speaker measured <preset>  print the measured 1 kHz gain per input level (dBFS gain_dB)";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["speaker", "list"] => {
            for p in SpeakerPreset::ALL {
                let source = p.measured().map_or("no processing", |m| m.label);
                println!("{:<18} {source}", p.id());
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
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
