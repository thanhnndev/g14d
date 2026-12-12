//! Render a [`SpeakerChain`] as a PipeWire `libpipewire-module-filter-chain` config (SPA-JSON).
//!
//! Graph:
//!
//! ```text
//! L ─► eq_l_0 … eq_l_n ─┬─► mid  (½L + ½R) ──────────────────────────────┬─► out_l (M + S') ─┐
//! R ─► eq_r_0 … eq_r_n ─┴─► side (g·½L − g·½R) ─► ms_0 … ms_k ─► (S') ───┴─► out_r (M − S') ─┴─► leveler ─► limiter
//! ```
//!
//! The mid/side widener exists only for states with a virtualizer. Linear stages use PipeWire builtins (`bq_*`,
//! `mixer`, `copy`); the leveler and limiter are the LADSPA plugins from `g14d-dsp`.

use crate::biquad::Band;
use crate::preset::SpeakerChain;
use std::fmt::Write as _;

/// LADSPA plugin and port names shared with `g14d-dsp`. Changing one side without the other breaks presets.
pub mod dsp {
    /// Plugin file name searched in `LADSPA_PATH`, or an absolute path.
    pub const PLUGIN: &str = "libg14d_dsp";
    pub const LEVELER_LABEL: &str = "g14d_leveler";
    pub const LIMITER_LABEL: &str = "g14d_limiter";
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
    pub const CEILING: &str = "Ceiling dBFS";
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

const CHANNELS: [&str; 2] = ["l", "r"];

fn q(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn port(node: &str, p: &str) -> String {
    q(&format!("{node}:{p}"))
}

fn band_node(out: &mut String, name: &str, b: &Band) {
    let _ = writeln!(
        out,
        "          {{ type = builtin name = {name} label = {label} control = {{ \"Freq\" = {f:.2} \"Q\" = {q:.4} \"Gain\" = {g:.2} }} }}",
        label = b.kind.label(),
        f = b.freq_hz,
        q = b.q,
        g = b.gain_db,
    );
}

/// Render the full `context.modules` block for a chain.
pub fn render(chain: &SpeakerChain, target: &Target) -> String {
    let bands = &chain.eq;
    let mut nodes = String::new();
    let mut links: Vec<(String, String)> = Vec::new();
    let mut inputs = Vec::new();

    // Per-channel EQ. `pre[c]` is the port carrying channel c after it.
    let mut pre = Vec::new();
    for c in CHANNELS {
        if bands.is_empty() {
            let name = format!("in_{c}");
            let _ = writeln!(
                nodes,
                "          {{ type = builtin name = {name} label = copy }}"
            );
            inputs.push(port(&name, "In"));
            pre.push(port(&name, "Out"));
            continue;
        }
        for (i, b) in bands.iter().enumerate() {
            let name = format!("eq_{c}_{i}");
            band_node(&mut nodes, &name, b);
            if i == 0 {
                inputs.push(port(&name, "In"));
            } else {
                links.push((port(&format!("eq_{c}_{}", i - 1), "Out"), port(&name, "In")));
            }
        }
        pre.push(port(&format!("eq_{c}_{}", bands.len() - 1), "Out"));
    }

    // Mid/side widener. `post[c]` is the port feeding the leveler.
    let mut post = pre.clone();
    if let Some(w) = &chain.widener {
        let g = 0.5 * 10f64.powf(w.gain_db / 20.0);
        let mixer = |nodes: &mut String, name: &str, g1: f64, g2: f64| {
            let _ = writeln!(
                nodes,
                "          {{ type = builtin name = {name} label = mixer control = {{ \"Gain 1\" = {g1:.6} \"Gain 2\" = {g2:.6} }} }}"
            );
        };
        mixer(&mut nodes, "mid", 0.5, 0.5);
        mixer(&mut nodes, "side", g, -g);
        for node in ["mid", "side"] {
            links.push((pre[0].clone(), port(node, "In 1")));
            links.push((pre[1].clone(), port(node, "In 2")));
        }
        let mut side_out = port("side", "Out");
        for (i, b) in w.bands.iter().enumerate() {
            let name = format!("ms_{i}");
            band_node(&mut nodes, &name, b);
            links.push((side_out, port(&name, "In")));
            side_out = port(&name, "Out");
        }
        mixer(&mut nodes, "out_l", 1.0, 1.0);
        mixer(&mut nodes, "out_r", 1.0, -1.0);
        for node in ["out_l", "out_r"] {
            links.push((port("mid", "Out"), port(node, "In 1")));
            links.push((side_out.clone(), port(node, "In 2")));
        }
        post = vec![port("out_l", "Out"), port("out_r", "Out")];
    }

    // Leveler and limiter (stereo-linked LADSPA plugins from g14d-dsp).
    let lev = &chain.leveler;
    let mut lev_controls = String::new();
    for (level, gain) in crate::measured::LEVELS_DBFS.iter().zip(lev.gain_db.iter()) {
        let _ = write!(
            lev_controls,
            "{} = {gain:.2} ",
            q(&dsp::leveler_gain_port(*level))
        );
    }
    let _ = write!(
        lev_controls,
        "{} = {:.3} {} = {:.3}",
        q(dsp::ATTACK),
        lev.attack_s,
        q(dsp::RELEASE),
        lev.release_s
    );
    let _ = writeln!(
        nodes,
        "          {{ type = ladspa name = leveler plugin = {p} label = {l} control = {{ {lev_controls} }} }}",
        p = q(dsp::PLUGIN),
        l = q(dsp::LEVELER_LABEL),
    );
    let _ = writeln!(
        nodes,
        "          {{ type = ladspa name = limiter plugin = {p} label = {l} control = {{ {c} = {v:.2} }} }}",
        p = q(dsp::PLUGIN),
        l = q(dsp::LIMITER_LABEL),
        c = q(dsp::CEILING),
        v = chain.limiter_ceiling_dbfs,
    );
    links.push((post[0].clone(), port("leveler", dsp::IN_L)));
    links.push((post[1].clone(), port("leveler", dsp::IN_R)));
    links.push((port("leveler", dsp::OUT_L), port("limiter", dsp::IN_L)));
    links.push((port("leveler", dsp::OUT_R), port("limiter", dsp::IN_R)));
    let outputs = [port("limiter", dsp::OUT_L), port("limiter", dsp::OUT_R)];

    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Generated by g14d from measured state `{}`. Do not edit: regenerate instead.",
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

    #[test]
    fn every_preset_renders_a_consistent_graph() {
        for p in SpeakerPreset::ALL {
            let Some(chain) = p.chain() else { continue };
            let conf = render(&chain, &Target::ga403wm_speakers());
            assert!(balanced(&conf), "{p:?}: unbalanced braces\n{conf}");
            let names = node_names(&conf);
            for r in referenced_nodes(&conf) {
                assert!(
                    names.contains(&r),
                    "{p:?}: link to undefined node {r}\n{conf}"
                );
            }
            assert!(conf.contains(dsp::LEVELER_LABEL) && conf.contains(dsp::LIMITER_LABEL));
            assert!(conf.contains("alsa_output.pci-0000_65_00.6.analog-stereo"));
        }
    }

    #[test]
    fn widener_only_when_measured() {
        let t = Target::ga403wm_speakers();
        let dynamic = render(&SpeakerPreset::Dynamic.chain().unwrap(), &t);
        assert!(dynamic.contains("name = side") && dynamic.contains("name = out_r"));
        let music = render(&SpeakerPreset::Music.chain().unwrap(), &t);
        assert!(!music.contains("mixer"));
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
