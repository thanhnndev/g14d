//! Render the speaker chain as a PipeWire `libpipewire-module-filter-chain` config (SPA-JSON), and the control values
//! that switch a running chain from one preset to another.
//!
//! The graph is the same for every preset, so a preset is only a set of control values: switching presets is a
//! `Props` update on the running filter, with no reload and no dropout.
//!
//! ```text
//! L ─► eq_l_0 … eq_l_9 ─┬─► mid  (½L + ½R) ───────────────────────────────┬─► out_l (M + S') ─┐
//! R ─► eq_r_0 … eq_r_9 ─┴─► side (g·L − g·R) ─► ms_0 … ms_5 ─► (S') ──────┴─► out_r (M − S') ─┴─► steer ─► leveler ─► limiter ─► vol_l/vol_r (sink volume)
//! ```
//!
//! Every biquad slot is a `bq_raw` node, whose coefficients can change at runtime, so a slot can be a shelf in one
//! preset and a peak in another. Unused slots hold identity coefficients. Without a virtualizer the side gain is ½, which
//! makes `out_l = L` and `out_r = R`. Linear stages are PipeWire builtins; the steering (anti-phase fold, panned sources,
//! dry above 7 kHz, fed with the EQ's output as well), the leveler and the limiter are the LADSPA plugins from
//! `g14d-dsp`.

use crate::biquad::{Band, Coeffs};
use crate::leveler::{DETECTOR_BANDS_HZ, LevelerParams};
use crate::measured::LEVELS_DBFS;
use crate::preset::{SpeakerChain, SteerParams};
use std::fmt::Write as _;

/// LADSPA plugin and port names shared with `g14d-dsp`. Changing one side without the other breaks presets.
pub mod dsp {
    /// Plugin file name searched in `LADSPA_PATH`, or an absolute path.
    pub const PLUGIN: &str = "libg14d_dsp";
    pub const LEVELER_LABEL: &str = "g14d_leveler";
    pub const LIMITER_LABEL: &str = "g14d_limiter";
    pub const STEER_LABEL: &str = "g14d_steer";
    /// Steering inputs: the widener's input (the EQ's output).
    pub const DRY_L: &str = "Dry L";
    pub const DRY_R: &str = "Dry R";
    pub const FOLD: &str = "Fold";
    pub const FOLD_LEVEL: &str = "Fold level dB";
    pub const KEEP_PANNED: &str = "Keep panned";
    pub const DRY_ABOVE: &str = "Dry above Hz";
    pub const IN_L: &str = "In L";
    pub const IN_R: &str = "In R";
    pub const OUT_L: &str = "Out L";
    pub const OUT_R: &str = "Out R";
    /// Leveler gain control for the measured input level `level` dBFS, e.g. `Gain at -40 dBFS`.
    pub fn leveler_gain_port(level: f32) -> String {
        format!("Gain at {level:.0} dBFS")
    }
    pub const ATTACK: &str = "Attack s";
    pub const RELEASE: &str = "Release s";
    pub const FAST_ATTACK: &str = "Fast attack s";
    pub const FAST_RELEASE: &str = "Fast release s";
    pub const SLOW_RANGE: &str = "Slow range dB";
    /// Leveler detector weight of the octave band at `hz`, e.g. `Weight 1000 Hz dB`.
    pub fn leveler_weight_port(hz: f64) -> String {
        format!("Weight {hz} Hz dB")
    }
    pub const ALPHA: &str = "Loudness exponent";
    pub const DETECTOR_RELEASE: &str = "Detector release s";
    pub const DIALOG: &str = "Dialog lift dB";
    pub const CEILING: &str = "Ceiling dBFS";
    /// Limiter output level, 0..1, ramped inside the plugin; used to fade out and in around a preset switch.
    pub const OUTPUT_LEVEL: &str = "Output level";
}

/// Where the processed audio goes and what the virtual sink is called.
#[derive(Debug, Clone)]
pub struct Target {
    /// Node name of the real speaker sink.
    pub sink: String,
    /// Prefix for the filter's node names, e.g. `g14d.speaker`.
    pub node_prefix: String,
    /// Human-readable sink name.
    pub description: String,
}

impl Target {
    /// The GA403WM internal speakers (see docs/baseline.md).
    pub fn ga403wm_speakers() -> Self {
        Self {
            sink: "alsa_output.pci-0000_65_00.6.analog-stereo".into(),
            node_prefix: "g14d.speaker".into(),
            description: "G14 Speakers".into(),
        }
    }
}

/// Biquad slots per channel for the EQ. `tools/fit_eq.py` fits at most this many bands.
pub const EQ_SLOTS: usize = 10;
/// Biquad slots on the side signal of the widener.
pub const WIDENER_SLOTS: usize = 6;
/// Graph rates the initial `bq_raw` coefficients are given for; PipeWire picks the closest to the graph rate.
pub const CONFIG_RATES: [u32; 5] = [44_100, 48_000, 88_200, 96_000, 192_000];

const CHANNELS: [&str; 2] = ["l", "r"];
const IDENTITY: Coeffs = Coeffs {
    b0: 1.0,
    b1: 0.0,
    b2: 0.0,
    a1: 0.0,
    a2: 0.0,
};

fn q(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn port(node: &str, p: &str) -> String {
    q(&format!("{node}:{p}"))
}

fn eq_node(c: &str, i: usize) -> String {
    format!("eq_{c}_{i}")
}

fn ms_node(i: usize) -> String {
    format!("ms_{i}")
}

/// Coefficients for `slots` biquads: the bands, then identity.
///
/// # Panics
/// If there are more bands than slots (the fit tool and the tests keep them within the limit).
fn slot_coeffs(bands: &[Band], slots: usize, sample_rate: f64) -> Vec<Coeffs> {
    assert!(
        bands.len() <= slots,
        "{} bands do not fit in {slots} slots",
        bands.len()
    );
    let mut out: Vec<Coeffs> = bands.iter().map(|b| b.coeffs(sample_rate)).collect();
    out.resize(slots, IDENTITY);
    out
}

/// Gain of the `side` mixer: ½ for a bypassed widener.
fn side_gain(chain: &SpeakerChain) -> f64 {
    0.5 * chain
        .widener
        .as_ref()
        .map_or(1.0, |w| 10f64.powf(w.gain_db / 20.0))
}

fn widener_bands(chain: &SpeakerChain) -> &[Band] {
    chain.widener.as_ref().map_or(&[], |w| &w.bands)
}

/// One control port value, addressed as `node:port` like PipeWire's filter-chain `Props`.
#[derive(Debug, Clone, PartialEq)]
pub struct Control {
    pub name: String,
    pub value: f64,
}

/// The leveler plugin's controls, in port order after the audio ports.
pub fn leveler_controls(lev: &LevelerParams) -> Vec<(String, f64)> {
    let mut out: Vec<(String, f64)> = LEVELS_DBFS
        .iter()
        .zip(lev.gain_db)
        .map(|(level, gain)| (dsp::leveler_gain_port(*level), f64::from(gain)))
        .collect();
    for (name, v) in [
        (dsp::ATTACK, lev.attack_s),
        (dsp::RELEASE, lev.release_s),
        (dsp::FAST_ATTACK, lev.fast_attack_s),
        (dsp::FAST_RELEASE, lev.fast_release_s),
        (dsp::SLOW_RANGE, lev.slow_range_db.min(100.0)),
    ] {
        out.push((name.to_string(), f64::from(v)));
    }
    for (hz, w) in DETECTOR_BANDS_HZ.iter().zip(lev.band_weight_db) {
        out.push((dsp::leveler_weight_port(*hz), f64::from(w)));
    }
    out.push((dsp::ALPHA.into(), f64::from(lev.alpha)));
    out.push((
        dsp::DETECTOR_RELEASE.into(),
        f64::from(lev.detector_release_s),
    ));
    out.push((dsp::DIALOG.into(), f64::from(lev.dialog_db)));
    out
}

/// The steering plugin's controls, in port order after its audio ports.
pub fn steer_controls(st: &SteerParams) -> Vec<(String, f64)> {
    vec![
        (dsp::FOLD.into(), f64::from(st.fold)),
        (dsp::FOLD_LEVEL.into(), f64::from(st.fold_db)),
        (dsp::KEEP_PANNED.into(), f64::from(st.keep_panned)),
        (dsp::DRY_ABOVE.into(), f64::from(st.dry_above_hz)),
    ]
}

/// Every control value of the graph for a chain at a graph rate: biquad coefficients, mixer gains, leveler and limiter.
pub fn controls(chain: &SpeakerChain, sample_rate: f64) -> Vec<Control> {
    let mut out = Vec::new();
    let mut push = |name: String, value: f64| out.push(Control { name, value });
    let biquad = |push: &mut dyn FnMut(String, f64), node: &str, k: &Coeffs| {
        for (p, v) in [
            ("b0", k.b0),
            ("b1", k.b1),
            ("b2", k.b2),
            ("a0", 1.0),
            ("a1", k.a1),
            ("a2", k.a2),
        ] {
            push(format!("{node}:{p}"), v);
        }
    };
    for c in CHANNELS {
        for (i, k) in slot_coeffs(&chain.eq, EQ_SLOTS, sample_rate)
            .iter()
            .enumerate()
        {
            biquad(&mut push, &eq_node(c, i), k);
        }
    }
    let g = side_gain(chain);
    push("side:Gain 1".into(), g);
    push("side:Gain 2".into(), -g);
    for (i, k) in slot_coeffs(widener_bands(chain), WIDENER_SLOTS, sample_rate)
        .iter()
        .enumerate()
    {
        biquad(&mut push, &ms_node(i), k);
    }
    for (name, value) in steer_controls(&chain.steer) {
        push(format!("steer:{name}"), value);
    }
    for (name, value) in leveler_controls(&chain.leveler) {
        push(format!("leveler:{name}"), value);
    }
    push(
        format!("limiter:{}", dsp::CEILING),
        f64::from(chain.limiter_ceiling_dbfs),
    );
    push(format!("limiter:{}", dsp::OUTPUT_LEVEL), 1.0);
    out
}

/// Wait after asking the limiter to fade out, before touching anything upstream: the plugin's 10 ms ramp plus two
/// blocks at the largest quantum on this machine (2048 frames = 42.7 ms at 48 kHz), since a `Props` update only lands
/// at the next block.
pub const FADE_WAIT_MS: u32 = 60;
/// Wait after applying the new values before fading back in, so filter transients decay while muted.
pub const SETTLE_WAIT_MS: u32 = 60;

/// One `Props` update and how long to wait before the next one.
#[derive(Debug, Clone, PartialEq)]
pub struct SwitchStep {
    pub controls: Vec<Control>,
    pub wait_ms: u32,
}

fn output_level(value: f64) -> Control {
    Control {
        name: format!("limiter:{}", dsp::OUTPUT_LEVEL),
        value,
    }
}

/// Click-free preset switch on a running filter: fade the output out in the limiter, apply the new values while
/// muted, fade back in. Biquad coefficients and mixer gains jump at a block boundary, which clicks on a loud signal;
/// the limiter's output ramp is per sample, so the jump happens in silence.
pub fn switch_steps(chain: &SpeakerChain, sample_rate: f64) -> Vec<SwitchStep> {
    let mut values = controls(chain, sample_rate);
    for c in &mut values {
        if c.name.ends_with(dsp::OUTPUT_LEVEL) {
            c.value = 0.0;
        }
    }
    vec![
        SwitchStep {
            controls: vec![output_level(0.0)],
            wait_ms: FADE_WAIT_MS,
        },
        SwitchStep {
            controls: values,
            wait_ms: SETTLE_WAIT_MS,
        },
        SwitchStep {
            controls: vec![output_level(1.0)],
            wait_ms: 0,
        },
    ]
}

/// The `Props` param that applies `controls` to the running filter, for `pw-cli set-param <id> Props '<this>'` on the
/// filter's capture node.
pub fn props_json(controls: &[Control]) -> String {
    let mut s = String::from("{ params = [");
    for c in controls {
        let _ = write!(s, " {} {}", q(&c.name), c.value);
    }
    s.push_str(" ] }");
    s
}

fn raw_node(out: &mut String, name: &str, bands: &[Band], slot: usize, slots: usize) {
    let mut coeffs = String::new();
    for rate in CONFIG_RATES {
        let k = slot_coeffs(bands, slots, f64::from(rate))[slot];
        let _ = write!(
            coeffs,
            "{{ rate = {rate} b0 = {} b1 = {} b2 = {} a0 = 1.0 a1 = {} a2 = {} }} ",
            k.b0, k.b1, k.b2, k.a1, k.a2
        );
    }
    let _ = writeln!(
        out,
        "          {{ type = builtin name = {name} label = bq_raw config = {{ coefficients = [ {coeffs}] }} }}"
    );
}

fn mixer(out: &mut String, name: &str, g1: f64, g2: f64) {
    let _ = writeln!(
        out,
        "          {{ type = builtin name = {name} label = mixer control = {{ \"Gain 1\" = {g1} \"Gain 2\" = {g2} }} }}"
    );
}

/// Render the full `context.modules` block with `chain` as the initial preset.
pub fn render(chain: &SpeakerChain, target: &Target) -> String {
    let mut nodes = String::new();
    let mut links: Vec<(String, String)> = Vec::new();
    let mut inputs = Vec::new();

    // Per-channel EQ.
    for c in CHANNELS {
        for i in 0..EQ_SLOTS {
            raw_node(&mut nodes, &eq_node(c, i), &chain.eq, i, EQ_SLOTS);
            if i == 0 {
                inputs.push(port(&eq_node(c, 0), "In"));
            } else {
                links.push((port(&eq_node(c, i - 1), "Out"), port(&eq_node(c, i), "In")));
            }
        }
    }
    let pre = CHANNELS.map(|c| port(&eq_node(c, EQ_SLOTS - 1), "Out"));

    // Mid/side widener, always present (bypassed by its control values when a preset has none).
    let g = side_gain(chain);
    mixer(&mut nodes, "mid", 0.5, 0.5);
    mixer(&mut nodes, "side", g, -g);
    for node in ["mid", "side"] {
        links.push((pre[0].clone(), port(node, "In 1")));
        links.push((pre[1].clone(), port(node, "In 2")));
    }
    let mut side_out = port("side", "Out");
    for i in 0..WIDENER_SLOTS {
        raw_node(
            &mut nodes,
            &ms_node(i),
            widener_bands(chain),
            i,
            WIDENER_SLOTS,
        );
        links.push((side_out, port(&ms_node(i), "In")));
        side_out = port(&ms_node(i), "Out");
    }
    mixer(&mut nodes, "out_l", 1.0, 1.0);
    mixer(&mut nodes, "out_r", 1.0, -1.0);
    for node in ["out_l", "out_r"] {
        links.push((port("mid", "Out"), port(node, "In 1")));
        links.push((side_out.clone(), port(node, "In 2")));
    }

    // Steering after the widener (LADSPA, g14d-dsp): folds anti-phase input, lets panned sources bypass the widener.
    let steer_c = steer_controls(&chain.steer)
        .iter()
        .map(|(n, v)| format!("{} = {}", q(n), *v as f32))
        .collect::<Vec<_>>()
        .join(" ");
    let _ = writeln!(
        nodes,
        "          {{ type = ladspa name = steer plugin = {p} label = {l} control = {{ {steer_c} }} }}",
        p = q(dsp::PLUGIN),
        l = q(dsp::STEER_LABEL),
    );
    links.push((port("out_l", "Out"), port("steer", dsp::IN_L)));
    links.push((port("out_r", "Out"), port("steer", dsp::IN_R)));
    links.push((pre[0].clone(), port("steer", dsp::DRY_L)));
    links.push((pre[1].clone(), port("steer", dsp::DRY_R)));

    // Leveler and limiter (stereo-linked LADSPA plugins from g14d-dsp).
    let lev_controls = leveler_controls(&chain.leveler)
        .iter()
        .map(|(n, v)| format!("{} = {}", q(n), *v as f32))
        .collect::<Vec<_>>()
        .join(" ");
    let _ = writeln!(
        nodes,
        "          {{ type = ladspa name = leveler plugin = {p} label = {l} control = {{ {lev_controls} }} }}",
        p = q(dsp::PLUGIN),
        l = q(dsp::LEVELER_LABEL),
    );
    let _ = writeln!(
        nodes,
        "          {{ type = ladspa name = limiter plugin = {p} label = {l} control = {{ {c} = {v} {o} = 1.0 }} }}",
        p = q(dsp::PLUGIN),
        l = q(dsp::LIMITER_LABEL),
        c = q(dsp::CEILING),
        v = chain.limiter_ceiling_dbfs,
        o = q(dsp::OUTPUT_LEVEL),
    );
    links.push((port("steer", dsp::OUT_L), port("leveler", dsp::IN_L)));
    links.push((port("steer", dsp::OUT_R), port("leveler", dsp::IN_R)));
    links.push((port("leveler", dsp::OUT_L), port("limiter", dsp::IN_L)));
    links.push((port("leveler", dsp::OUT_R), port("limiter", dsp::IN_R)));
    // Volume after the limiter, as on Windows where the endpoint volume follows the APO: the sink's volume drives
    // these gains (`capture.volumes`), so the leveler does not undo a lower volume. Not part of `controls()`, so a
    // preset switch keeps the volume.
    for (name, from) in [("vol_l", dsp::OUT_L), ("vol_r", dsp::OUT_R)] {
        let _ = writeln!(
            nodes,
            "          {{ type = builtin name = {name} label = mixer control = {{ \"Gain 1\" = 1.0 }} }}"
        );
        links.push((port("limiter", from), port(name, "In 1")));
    }
    let outputs = [port("vol_l", "Out"), port("vol_r", "Out")];

    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Generated by g14d, initial preset `{}`. Do not edit: regenerate instead.",
        chain.label
    );
    let _ = writeln!(out, "context.modules = [");
    let _ = writeln!(out, "  {{ name = libpipewire-module-filter-chain");
    let _ = writeln!(out, "    args = {{");
    let _ = writeln!(out, "      node.description = {}", q(&target.description));
    let _ = writeln!(out, "      media.name = {}", q(&target.description));
    let _ = writeln!(out, "      filter.graph = {{");
    let _ = writeln!(out, "        nodes = [");
    out.push_str(&nodes);
    let _ = writeln!(out, "        ]");
    let _ = writeln!(out, "        links = [");
    for (o, i) in &links {
        let _ = writeln!(out, "          {{ output = {o} input = {i} }}");
    }
    let _ = writeln!(out, "        ]");
    let _ = writeln!(out, "        inputs = [ {} ]", inputs.join(" "));
    let _ = writeln!(out, "        outputs = [ {} ]", outputs.join(" "));
    let _ = writeln!(out, "        capture.volumes = [");
    for name in ["vol_l", "vol_r"] {
        let _ = writeln!(
            out,
            "          {{ control = {} min = 0.0 max = 1.0 scale = linear }}",
            port(name, "Gain 1")
        );
    }
    let _ = writeln!(out, "        ]");
    let _ = writeln!(out, "      }}");
    let _ = writeln!(out, "      capture.props = {{");
    let _ = writeln!(
        out,
        "        node.name = {}",
        q(&format!("{}.input", target.node_prefix))
    );
    let _ = writeln!(out, "        media.class = Audio/Sink");
    let _ = writeln!(out, "        audio.channels = 2");
    let _ = writeln!(out, "        audio.position = [ FL FR ]");
    let _ = writeln!(out, "      }}");
    let _ = writeln!(out, "      playback.props = {{");
    let _ = writeln!(
        out,
        "        node.name = {}",
        q(&format!("{}.output", target.node_prefix))
    );
    let _ = writeln!(out, "        node.passive = true");
    let _ = writeln!(out, "        audio.channels = 2");
    let _ = writeln!(out, "        audio.position = [ FL FR ]");
    let _ = writeln!(out, "        target.object = {}", q(&target.sink));
    let _ = writeln!(out, "        stream.dont-remix = true");
    let _ = writeln!(out, "      }}");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "]");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preset::SpeakerPreset;
    use std::collections::HashSet;

    fn node_names(conf: &str) -> HashSet<String> {
        conf.split("name = ")
            .skip(1)
            .map(|s| s.split_whitespace().next().unwrap().to_string())
            .collect()
    }

    fn referenced_nodes(conf: &str) -> Vec<String> {
        conf.lines()
            .filter(|l| l.contains("output =") || l.contains("inputs =") || l.contains("outputs ="))
            .flat_map(|l| {
                l.split('"')
                    .skip(1)
                    .step_by(2)
                    .map(|p| p.split(':').next().unwrap().to_string())
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn balanced(conf: &str) -> bool {
        let mut depth = 0i32;
        for ch in conf.chars() {
            match ch {
                '{' | '[' => depth += 1,
                '}' | ']' => depth -= 1,
                _ => {}
            }
            if depth < 0 {
                return false;
            }
        }
        depth == 0
    }

    fn all_chains() -> Vec<SpeakerChain> {
        SpeakerPreset::ALL
            .into_iter()
            .map(SpeakerPreset::chain_or_flat)
            .collect()
    }

    /// Topology of a config: node names and labels, and links, without any values.
    fn topology(conf: &str) -> Vec<String> {
        conf.lines()
            .filter_map(|l| {
                let l = l.trim();
                if l.starts_with("{ type =") {
                    let name = l.split("name = ").nth(1)?.split_whitespace().next()?;
                    let label = l.split("label = ").nth(1)?.split_whitespace().next()?;
                    Some(format!("node {name} {label}"))
                } else if l.starts_with("{ output =")
                    || l.starts_with("inputs")
                    || l.starts_with("outputs")
                {
                    Some(l.to_string())
                } else {
                    None
                }
            })
            .collect()
    }

    #[test]
    fn every_preset_renders_a_consistent_graph() {
        for chain in all_chains() {
            let conf = render(&chain, &Target::ga403wm_speakers());
            assert!(
                balanced(&conf),
                "{}: unbalanced braces\n{conf}",
                chain.label
            );
            let names = node_names(&conf);
            for r in referenced_nodes(&conf) {
                assert!(
                    names.contains(&r),
                    "{}: link to undefined node {r}",
                    chain.label
                );
            }
            assert!(conf.contains(dsp::LEVELER_LABEL) && conf.contains(dsp::LIMITER_LABEL));
            assert!(conf.contains("alsa_output.pci-0000_65_00.6.analog-stereo"));
        }
    }

    #[test]
    fn every_preset_has_the_same_graph() {
        let t = Target::ga403wm_speakers();
        let chains = all_chains();
        let first = topology(&render(&chains[0], &t));
        assert!(first.len() > 2 * EQ_SLOTS + WIDENER_SLOTS);
        for c in &chains[1..] {
            assert_eq!(
                topology(&render(c, &t)),
                first,
                "{} changes the graph",
                c.label
            );
        }
    }

    #[test]
    fn every_preset_sets_the_same_controls() {
        let names = |c: &SpeakerChain| -> Vec<String> {
            controls(c, 48_000.0).into_iter().map(|c| c.name).collect()
        };
        let chains = all_chains();
        let first = names(&chains[0]);
        for c in &chains[1..] {
            assert_eq!(names(c), first, "{}", c.label);
        }
        // Every control addresses a node of the graph.
        let conf = render(&chains[0], &Target::ga403wm_speakers());
        let nodes = node_names(&conf);
        for n in &first {
            assert!(nodes.contains(n.split(':').next().unwrap()), "{n}");
        }
    }

    #[test]
    fn fitted_chains_fit_the_slots() {
        for c in all_chains() {
            assert!(c.eq.len() <= EQ_SLOTS, "{}", c.label);
            assert!(widener_bands(&c).len() <= WIDENER_SLOTS, "{}", c.label);
        }
    }

    #[test]
    fn off_is_a_pass_through() {
        let flat = controls(&SpeakerChain::flat(), 48_000.0);
        let get = |n: &str| flat.iter().find(|c| c.name == n).unwrap().value;
        for node in ["eq_l_0", "eq_r_9", "ms_0", "ms_5"] {
            assert_eq!(get(&format!("{node}:b0")), 1.0);
            assert_eq!(get(&format!("{node}:a1")), 0.0);
        }
        // side gain ½: out_l = M + S = L, out_r = M − S = R.
        assert_eq!(get("side:Gain 1"), 0.5);
        assert_eq!(get("side:Gain 2"), -0.5);
        assert_eq!(get("leveler:Gain at -40 dBFS"), 0.0);
    }

    #[test]
    fn music_bypasses_the_widener() {
        let c = controls(
            &SpeakerPreset::Music(crate::preset::Ieq::Balanced)
                .chain()
                .unwrap(),
            48_000.0,
        );
        let get = |n: &str| c.iter().find(|c| c.name == n).unwrap().value;
        assert_eq!(get("side:Gain 1"), 0.5);
        assert_eq!(get("ms_0:b0"), 1.0, "music: widener slots are identity");
        let d = controls(&SpeakerPreset::Dynamic.chain().unwrap(), 48_000.0);
        let get = |n: &str| d.iter().find(|c| c.name == n).unwrap().value;
        assert_ne!(get("ms_0:b0"), 1.0, "dynamic: widener bands are set");
    }

    #[test]
    fn switch_fades_out_applies_muted_then_fades_in() {
        let steps = switch_steps(
            &SpeakerPreset::Music(crate::preset::Ieq::Balanced)
                .chain()
                .unwrap(),
            48_000.0,
        );
        let level = |s: &SwitchStep| {
            s.controls
                .iter()
                .find(|c| c.name == "limiter:Output level")
                .map(|c| c.value)
        };
        assert_eq!(steps.len(), 3);
        assert_eq!(level(&steps[0]), Some(0.0));
        assert_eq!(steps[0].controls.len(), 1, "fade-out changes nothing else");
        assert!(steps[0].wait_ms >= FADE_WAIT_MS);
        assert_eq!(level(&steps[1]), Some(0.0), "new values are applied muted");
        assert_eq!(
            steps[1].controls.len(),
            controls(&SpeakerChain::flat(), 48_000.0).len()
        );
        assert_eq!(level(&steps[2]), Some(1.0));
        assert_eq!(steps[2].controls.len(), 1);
    }

    #[test]
    fn props_json_lists_name_value_pairs() {
        let j = props_json(&[Control {
            name: "side:Gain 1".into(),
            value: 0.5,
        }]);
        assert_eq!(j, r#"{ params = [ "side:Gain 1" 0.5 ] }"#);
    }

    #[test]
    fn each_input_port_is_linked_once() {
        let conf = render(
            &SpeakerPreset::Dynamic.chain().unwrap(),
            &Target::ga403wm_speakers(),
        );
        let mut seen = HashSet::new();
        for l in conf.lines().filter(|l| l.contains("input =")) {
            let input = l
                .split("input = ")
                .nth(1)
                .unwrap()
                .trim_end_matches(" }")
                .to_string();
            assert!(seen.insert(input.clone()), "input {input} linked twice");
        }
    }

    #[test]
    fn quoting_escapes() {
        assert_eq!(q(r#"a"b\c"#), r#""a\"b\\c""#);
    }
}
