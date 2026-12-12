//! Speaker presets: which measured state each one rebuilds, and the processing chain derived from it.

use crate::biquad::{Band, Kind};
use crate::leveler::LevelerParams;
use crate::measured::{self, MeasuredState};

/// Speaker processing preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerPreset {
    /// No processing: the filter-chain is not loaded.
    Off,
    /// Dolby "Dynamic", the Windows default. Priority preset.
    Dynamic,
    /// Dolby "Game" with Performance mode on. Priority preset.
    GamePerformance,
    Movie,
    Music,
    Voice,
}

impl SpeakerPreset {
    pub const ALL: [SpeakerPreset; 6] = [
        SpeakerPreset::Off,
        SpeakerPreset::Dynamic,
        SpeakerPreset::GamePerformance,
        SpeakerPreset::Movie,
        SpeakerPreset::Music,
        SpeakerPreset::Voice,
    ];

    /// Stable id used in config files, the CLI and D-Bus.
    pub fn id(self) -> &'static str {
        match self {
            SpeakerPreset::Off => "off",
            SpeakerPreset::Dynamic => "dynamic",
            SpeakerPreset::GamePerformance => "game-performance",
            SpeakerPreset::Movie => "movie",
            SpeakerPreset::Music => "music",
            SpeakerPreset::Voice => "voice",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.id() == id)
    }

    /// Measured Dolby state this preset rebuilds (`None` for [`SpeakerPreset::Off`]).
    pub fn measured(self) -> Option<&'static MeasuredState> {
        let label = match self {
            SpeakerPreset::Off => return None,
            SpeakerPreset::Dynamic => "dynamic",
            SpeakerPreset::GamePerformance => "game_perf",
            SpeakerPreset::Movie => "movie_balanced",
            SpeakerPreset::Music => "music_balanced",
            SpeakerPreset::Voice => "voice",
        };
        measured::find(label)
    }

    /// Processing chain for this preset (`None` for [`SpeakerPreset::Off`]).
    pub fn chain(self) -> Option<SpeakerChain> {
        self.measured().map(SpeakerChain::from_measured)
    }
}

/// Virtualizer: each side gets the other side low-passed and inverted (out-of-phase crossfeed).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crossfeed {
    pub cutoff_hz: f64,
    /// Linear gain of the inverted crossfeed path (0..1).
    pub gain: f64,
}

/// Crossfeed only acts below this frequency (dolby-results.md, phase 1 item 3).
pub const CROSSFEED_CUTOFF_HZ: f64 = 5500.0;

impl Crossfeed {
    /// Crossfeed gain `k` that turns uncorrelated equal-power input into output correlation `rho` (< 0):
    /// with `L' = L - kR`, `R' = R - kL`, `rho = -2k / (1 + k²)`.
    ///
    /// The measured `rho` is broadband while the crossfeed only acts below the cutoff, so this underestimates the
    /// in-band gain. It is the starting point for the verification loop, not the final value.
    pub fn from_correlation(rho: f64) -> Option<Self> {
        if rho > -0.05 {
            return None;
        }
        let r = rho.abs().min(0.999);
        let k = (1.0 - (1.0 - r * r).sqrt()) / r;
        Some(Self {
            cutoff_hz: CROSSFEED_CUTOFF_HZ,
            gain: k,
        })
    }
}

/// Output ceiling of the peak limiter (measured output is capped at 0 dBFS).
pub const LIMITER_CEILING_DBFS: f32 = -0.3;

/// Full speaker chain: EQ, dialog enhancer, virtualizer, leveler, limiter.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerChain {
    pub label: &'static str,
    /// Linear EQ (Intelligent EQ). Empty until the curves are fitted from the transfer functions in
    /// `data2/<state>/features.json` (ROADMAP phase 2).
    pub eq: Vec<Band>,
    pub dialog: Option<Band>,
    pub crossfeed: Option<Crossfeed>,
    pub leveler: LevelerParams,
    pub limiter_ceiling_dbfs: f32,
}

impl SpeakerChain {
    pub fn from_measured(m: &MeasuredState) -> Self {
        // In Movie/Game the dialog value is masked by the leveler and IEQ (negative), so only positive values are used.
        let dialog = (m.dialog_2k_db > 0.5).then(|| Band {
            kind: Kind::Peaking,
            freq_hz: 2000.0,
            q: 1.0,
            gain_db: f64::from(m.dialog_2k_db),
        });
        Self {
            label: m.label,
            eq: Vec::new(),
            dialog,
            crossfeed: Crossfeed::from_correlation(f64::from(m.rho_uncorrelated)),
            leveler: LevelerParams::from_measured(m),
            limiter_ceiling_dbfs: LIMITER_CEILING_DBFS,
        }
    }

    /// All linear bands applied to each channel, in order.
    pub fn linear_bands(&self) -> Vec<Band> {
        self.eq.iter().copied().chain(self.dialog).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip() {
        for p in SpeakerPreset::ALL {
            assert_eq!(SpeakerPreset::from_id(p.id()), Some(p));
        }
        assert_eq!(SpeakerPreset::from_id("dolby"), None);
    }

    #[test]
    fn every_preset_but_off_maps_to_a_measurement() {
        for p in SpeakerPreset::ALL {
            assert_eq!(p.measured().is_some(), p != SpeakerPreset::Off, "{p:?}");
        }
    }

    #[test]
    fn crossfeed_gain_reproduces_correlation() {
        for rho in [-0.2, -0.53, -0.57, -0.74] {
            let k = Crossfeed::from_correlation(rho).unwrap().gain;
            let back = -2.0 * k / (1.0 + k * k);
            assert!((back - rho).abs() < 1e-9, "rho {rho} -> k {k} -> {back}");
            assert!(k > 0.0 && k < 1.0);
        }
        assert!(Crossfeed::from_correlation(0.0).is_none());
    }

    #[test]
    fn priority_presets_have_expected_blocks() {
        let d = SpeakerPreset::Dynamic.chain().unwrap();
        assert!(d.crossfeed.is_some());
        assert!(d.dialog.is_some());
        let g = SpeakerPreset::GamePerformance.chain().unwrap();
        assert!(g.crossfeed.is_some());
        assert!(
            g.dialog.is_none(),
            "game dialog value is masked, not applied"
        );
        assert!(g.leveler.max_boost_db() > 20.0);
        let m = SpeakerPreset::Music.chain().unwrap();
        assert!(m.crossfeed.is_none(), "music has no virtualizer");
    }
}
