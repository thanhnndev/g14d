//! Audio devices (outputs and inputs), volume and mute, through `pactl` (pipewire-pulse).
//!
//! The g14d daemon only owns the speaker processing; picking a device is the sound server's job, so this asks it
//! the same way any desktop does.

use std::process::Command;

/// The g14d speaker processing's virtual sink: sound modes only apply when this is the output.
pub const G14D_SINK: &str = "g14d.speaker.input";

#[derive(Debug, Clone, PartialEq)]
pub struct Device {
    pub name: String,
    /// What a person calls it.
    pub label: String,
    /// 0–150, the average of the channels.
    pub volume: u32,
    pub mute: bool,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Audio {
    pub outputs: Vec<Device>,
    pub inputs: Vec<Device>,
    pub default_output: String,
    pub default_input: String,
}

fn pactl(args: &[&str]) -> Result<String, String> {
    let out = Command::new("pactl")
        .args(args)
        .env("LC_ALL", "C")
        .output()
        .map_err(|e| format!("pactl: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "pactl {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Name a device the way it is used: the ALSA card says "Ryzen HD Audio Controller Analog Stereo" for the
/// speakers, the headphone jack and the microphones alike; its active port tells them apart.
fn label(name: &str, description: &str, port: &str, output: bool) -> String {
    if name == G14D_SINK {
        return "Laptop speakers".into();
    }
    if name.starts_with("alsa_") {
        let p = port.to_ascii_lowercase();
        let l = if output {
            if p.contains("headphone") {
                "Headphones"
            } else if p.contains("hdmi") {
                "HDMI"
            } else {
                "Laptop speakers, unprocessed"
            }
        } else if p.contains("headset") || p.contains("analog-input-mic") {
            "Headset microphone"
        } else {
            "Laptop microphone"
        };
        return l.into();
    }
    description.to_string()
}

/// Devices from `pactl list sinks|sources`, without monitors.
fn devices(kind: &str, output: bool) -> Result<Vec<Device>, String> {
    let text = pactl(&["list", kind])?;
    let mut list = Vec::new();
    for block in text.split("\n\n") {
        let field = |key: &str| {
            block
                .lines()
                .map(str::trim)
                .find_map(|l| l.strip_prefix(key))
                .map(|v| v.trim().to_string())
                .unwrap_or_default()
        };
        let name = field("Name:");
        if name.is_empty() || name.ends_with(".monitor") {
            continue;
        }
        // "Volume: front-left: 34079 /  52% / -17.04 dB,   front-right: …"
        let percents: Vec<u32> = field("Volume:")
            .split('/')
            .filter_map(|p| p.trim().strip_suffix('%'))
            .filter_map(|p| p.trim().parse().ok())
            .collect();
        let volume = if percents.is_empty() {
            0
        } else {
            percents.iter().sum::<u32>() / percents.len() as u32
        };
        list.push(Device {
            label: label(
                &name,
                &field("Description:"),
                &field("Active Port:"),
                output,
            ),
            name,
            volume,
            mute: field("Mute:") == "yes",
        });
    }
    // Two "Laptop speakers": keep them apart by putting the processed one first.
    list.sort_by_key(|d| d.name != G14D_SINK);
    Ok(list)
}

pub fn load() -> Result<Audio, String> {
    Ok(Audio {
        outputs: devices("sinks", true)?,
        inputs: devices("sources", false)?,
        default_output: pactl(&["get-default-sink"])?.trim().to_string(),
        default_input: pactl(&["get-default-source"])?.trim().to_string(),
    })
}

#[derive(Debug, Clone)]
pub enum AudioWrite {
    Output(String),
    Input(String),
    OutputVolume(u32),
    InputVolume(u32),
    OutputMute(bool),
    InputMute(bool),
}

pub fn apply(w: AudioWrite) -> Result<(), String> {
    let pct = |v: u32| format!("{}%", v.min(150));
    let flag = |b: bool| if b { "1" } else { "0" }.to_string();
    match w {
        AudioWrite::Output(n) => pactl(&["set-default-sink", &n]),
        AudioWrite::Input(n) => pactl(&["set-default-source", &n]),
        AudioWrite::OutputVolume(v) => pactl(&["set-sink-volume", "@DEFAULT_SINK@", &pct(v)]),
        AudioWrite::InputVolume(v) => pactl(&["set-source-volume", "@DEFAULT_SOURCE@", &pct(v)]),
        AudioWrite::OutputMute(m) => pactl(&["set-sink-mute", "@DEFAULT_SINK@", &flag(m)]),
        AudioWrite::InputMute(m) => pactl(&["set-source-mute", "@DEFAULT_SOURCE@", &flag(m)]),
    }
    .map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::label;

    #[test]
    fn labels_follow_the_port() {
        let card = "Ryzen HD Audio Controller Analog Stereo";
        assert_eq!(
            label("g14d.speaker.input", "G14 Speakers", "", true),
            "Laptop speakers"
        );
        assert_eq!(
            label("alsa_output.pci", card, "analog-output-speaker", true),
            "Laptop speakers, unprocessed"
        );
        assert_eq!(
            label("alsa_output.pci", card, "analog-output-headphones", true),
            "Headphones"
        );
        assert_eq!(
            label("alsa_input.pci", card, "analog-input-internal-mic", false),
            "Laptop microphone"
        );
        assert_eq!(
            label(
                "bluez_output.x",
                "Baseus Inspire XH1",
                "headset-output",
                true
            ),
            "Baseus Inspire XH1"
        );
    }
}
