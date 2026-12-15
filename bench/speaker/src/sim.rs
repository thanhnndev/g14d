//! Offline run of a speaker preset: the same graph as the rendered filter-chain (EQ slots, mid/side widener, leveler,
//! limiter), built from `g14d_core::filter_chain::controls` and the `g14d-dsp` plugins' own code, so a model change can
//! be replayed in seconds. `tools/verify/run.sh` stays the reference (real PipeWire); `sim` must agree with it.

use g14d_core::biquad::Coeffs;
use g14d_core::filter_chain::{EQ_SLOTS, WIDENER_SLOTS, controls};
use g14d_core::preset::SpeakerPreset;
use g14d_dsp::leveler::Leveler;
use g14d_dsp::limiter::Limiter;
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub(crate) struct Bq {
    pub(crate) k: Coeffs,
    pub(crate) z1: f64,
    pub(crate) z2: f64,
}

impl Bq {
    pub(crate) fn run(&mut self, x: f64) -> f64 {
        let y = self.k.b0 * x + self.z1;
        self.z1 = self.k.b1 * x - self.k.a1 * y + self.z2;
        self.z2 = self.k.b2 * x - self.k.a2 * y;
        y
    }
}

/// EQ, widener and steering (everything before the leveler), as two channels, with the preset's chain.
/// `G14_NOSTEER=1` leaves the steering out.
pub fn linear(preset: &str, x: &[f32]) -> (Vec<f32>, Vec<f32>, g14d_core::preset::SpeakerChain) {
    let (mut l, mut r, dl, dr, chain) = widened(preset, x);
    let mut chain = chain;
    if let Some(v) = std::env::var("G14_DRYHZ").ok().and_then(|v| v.parse().ok()) {
        chain.steer.dry_above_hz = v;
    }
    if std::env::var("G14_NOSTEER").is_err() {
        let mut st = g14d_dsp::steer::Steer::new(48_000.0);
        st.process(&chain.steer, &dl, &dr, &mut l, &mut r);
    }
    (l, r, chain)
}

/// EQ and widener, and the EQ's output (the widener's input).
#[allow(clippy::type_complexity)]
fn widened(
    preset: &str,
    x: &[f32],
) -> (
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    g14d_core::preset::SpeakerChain,
) {
    let p = SpeakerPreset::from_id(preset).unwrap_or_else(|| panic!("unknown preset {preset}"));
    let chain = p.chain_or_flat();
    let c: HashMap<String, f64> = controls(&chain, 48_000.0)
        .into_iter()
        .map(|c| (c.name, c.value))
        .collect();
    let bq = |node: String| Bq {
        k: Coeffs {
            b0: c[&format!("{node}:b0")],
            b1: c[&format!("{node}:b1")],
            b2: c[&format!("{node}:b2")],
            a1: c[&format!("{node}:a1")],
            a2: c[&format!("{node}:a2")],
        },
        z1: 0.0,
        z2: 0.0,
    };
    let mut el: Vec<Bq> = (0..EQ_SLOTS).map(|i| bq(format!("eq_l_{i}"))).collect();
    let mut er: Vec<Bq> = (0..EQ_SLOTS).map(|i| bq(format!("eq_r_{i}"))).collect();
    let mut ms: Vec<Bq> = (0..WIDENER_SLOTS).map(|i| bq(format!("ms_{i}"))).collect();
    let (g1, g2) = (c["side:Gain 1"], c["side:Gain 2"]);
    let n = x.len() / 2;
    let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
    let (mut dl, mut dr) = (vec![0f32; n], vec![0f32; n]);
    for i in 0..n {
        let a = el.iter_mut().fold(x[2 * i] as f64, |v, f| f.run(v));
        let b = er.iter_mut().fold(x[2 * i + 1] as f64, |v, f| f.run(v));
        (dl[i], dr[i]) = (a as f32, b as f32);
        let mid = 0.5 * a + 0.5 * b;
        let side = ms.iter_mut().fold(g1 * a + g2 * b, |v, f| f.run(v));
        l[i] = (mid + side) as f32;
        r[i] = (mid - side) as f32;
    }
    (l, r, dl, dr, chain)
}

/// Process interleaved stereo `x` through `preset`; returns interleaved stereo.
///
/// Overrides for trying leveler settings: `G14_LEV=att,rel,alpha,drel,slow_range,fast_att,fast_rel`,
/// `G14_W=w0,..,w9` (band weights, dB), `G14_CURVE=g0,..,g5`, `G14_DIALOG=dB`. `G14_TRACE=<file>` writes, per 256
/// frames, the leveler's level, gain and dialog lift as text.
pub fn run(preset: &str, x: &[f32]) -> Vec<f32> {
    let (l, r, mut chain) = linear(preset, x);
    let list = |k: &str| -> Option<Vec<f32>> {
        std::env::var(k)
            .ok()
            .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
    };
    let lv = &mut chain.leveler;
    if let Some(v) = list("G14_LEV") {
        (
            lv.attack_s,
            lv.release_s,
            lv.alpha,
            lv.detector_release_s,
            lv.slow_range_db,
            lv.fast_attack_s,
            lv.fast_release_s,
        ) = (v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
    }
    if let Some(v) = list("G14_W") {
        lv.band_weight_db.copy_from_slice(&v);
    }
    if let Some(v) = list("G14_CURVE") {
        lv.gain_db.copy_from_slice(&v);
    }
    if let Some(v) = list("G14_DIALOG") {
        lv.dialog_db = v[0];
    }
    let mut trace = std::env::var("G14_TRACE")
        .ok()
        .map(|f| std::io::BufWriter::new(std::fs::File::create(f).unwrap()));
    let mut lev = Leveler::new(48_000.0);
    let mut lim = Limiter::new(48_000.0);
    let mut out = Vec::with_capacity(x.len());
    for (bl, br) in l.chunks(256).zip(r.chunks(256)) {
        let (mut l, mut r) = (bl.to_vec(), br.to_vec());
        lev.process(&chain.leveler, &mut l, &mut r);
        if let Some(t) = trace.as_mut() {
            use std::io::Write;
            writeln!(
                t,
                "{:.2} {:.2} {:.2}",
                lev.level_db(),
                lev.gain_db(),
                lev.dialog_lift_db()
            )
            .unwrap();
        }
        if std::env::var("G14_NOLIM").is_err() {
            lim.process(chain.limiter_ceiling_dbfs, 1.0, &mut l, &mut r);
        }
        for i in 0..l.len() {
            out.push(l[i]);
            out.push(r[i]);
        }
    }
    out
}
