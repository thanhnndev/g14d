//! g14: command-line client for g14d. Only offline commands exist so far; see ROADMAP.md.

use g14d_core::SpeakerPreset;
use g14d_core::filter_chain::{Target, render};
use std::process::ExitCode;

const USAGE: &str = "usage:
  g14 speaker list               list speaker presets
  g14 speaker render <preset>    print the PipeWire filter-chain config for a preset";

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
            Some(p) => match p.chain() {
                Some(chain) => {
                    print!("{}", render(&chain, &Target::ga403wm_speakers()));
                    ExitCode::SUCCESS
                }
                None => {
                    eprintln!("preset `{id}` has no processing chain");
                    ExitCode::FAILURE
                }
            },
            None => {
                eprintln!("unknown preset `{id}`\n{USAGE}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
