//! Speaker presets: which measured state each one rebuilds, and the processing chain derived from it.

use crate::biquad::{Band, cascade_db};
use crate::fitted;
use crate::leveler::LevelerParams;
use crate::measured::{self, MeasuredState};

/// Speaker processing preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerPreset {
    /// No processing: flat control values on the running filter ([`SpeakerChain::flat`]).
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

    /// Chain to apply to the running filter: the measured chain, or [`SpeakerChain::flat`] for Off.
    pub fn chain_or_flat(self) -> SpeakerChain {
        self.chain().unwrap_or_else(SpeakerChain::flat)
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

    /// Processing chain rebuilt from the measurement (`None` for [`SpeakerPreset::Off`]).
    pub fn chain(self) -> Option<SpeakerChain> {
        self.measured().and_then(SpeakerChain::from_measured)
    }
}

/// Virtualizer as a mid/side widener: `S` = (L - R) / 2 is filtered by `bands` and scaled by `gain_db`, then
/// `L' = M + S'`, `R' = M - S'`. Mono content (S = 0) passes untouched, so the widener never changes the level the
/// leveler sees on centred material (the double count of the old out-of-phase crossfeed).
#[derive(Debug, Clone, PartialEq)]
pub struct Widener {
    pub gain_db: f64,
    pub bands: Vec<Band>,
}

impl Widener {
    /// Side gain relative to mid at `freq_hz`, dB.
    pub fn side_db(&self, freq_hz: f64, sample_rate: f64) -> f64 {
        self.gain_db + cascade_db(&self.bands, freq_hz, sample_rate)
    }
}

/// Sample rate the fitted curves are evaluated at (filter-chain runs at the graph rate, 48 kHz on this machine).
pub const SAMPLE_RATE: f64 = 48_000.0;

/// Output ceiling of the peak limiter (measured output is capped at 0 dBFS).
pub const LIMITER_CEILING_DBFS: f32 = -0.3;

/// Full speaker chain: EQ, widener, leveler, limiter.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerChain {
    pub label: &'static str,
    /// Per-channel EQ fitted to the mono sweep (Intelligent EQ and dialog enhancement together, as measured at
    /// −20 dBFS), 0 dB at 1 kHz.
    pub eq: Vec<Band>,
    pub widener: Option<Widener>,
    pub leveler: LevelerParams,
    pub limiter_ceiling_dbfs: f32,
}

impl SpeakerChain {
    /// Build the chain for a measured state from its fitted linear part (`tools/fit_eq.py`).
    ///
    /// The measured level gains are at 1 kHz on mono and so already contain the EQ's 1 kHz gain; it is taken out of
    /// the leveler so it is not applied twice.
    pub fn from_measured(m: &MeasuredState) -> Option<Self> {
        let f = fitted::find(m.label)?;
        let eq: Vec<Band> = f.eq.to_vec();
        // The fit's flat preamp is not rendered: absolute level is the leveler's job, so only the EQ's 1 kHz gain is
        // compensated there.
        let eq_1k = cascade_db(&eq, 1000.0, SAMPLE_RATE) as f32;
        let mut leveler = LevelerParams::from_measured(m);
        for g in &mut leveler.gain_db {
            *g -= eq_1k;
        }
        Some(Self {
            label: m.label,
            eq,
            widener: f.widener.map(|w| Widener {
                gain_db: w.gain_db,
                bands: w.bands.to_vec(),
            }),
            leveler,
            limiter_ceiling_dbfs: LIMITER_CEILING_DBFS,
        })
    }

    /// Pass-through chain for [`SpeakerPreset::Off`]: flat EQ, widener bypassed, leveler at 0 dB. The limiter stays at
    /// its ceiling so nothing clips.
    pub fn flat() -> Self {
        Self {
            label: "off",
            eq: Vec::new(),
            widener: None,
            leveler: LevelerParams {
                gain_db: [0.0; 6],
                attack_s: crate::leveler::DEFAULT_ATTACK_S,
                release_s: 0.5,
            },
            limiter_ceiling_dbfs: LIMITER_CEILING_DBFS,
        }
    }

    /// Predicted level of the linear part at `freq_hz` for mono input (L = R), dB, without the leveler.
    pub fn mono_db(&self, freq_hz: f64) -> f64 {
        cascade_db(&self.eq, freq_hz, SAMPLE_RATE)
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
    fn every_preset_has_a_fitted_chain() {
        for p in SpeakerPreset::ALL {
            assert_eq!(p.chain().is_some(), p != SpeakerPreset::Off, "{p:?}");
        }
    }

    #[test]
    fn widener_only_where_measured() {
        let has = |p: SpeakerPreset| p.chain().unwrap().widener.is_some();
        assert!(has(SpeakerPreset::Dynamic));
        assert!(has(SpeakerPreset::GamePerformance));
        assert!(has(SpeakerPreset::Movie));
        assert!(!has(SpeakerPreset::Music), "music has no virtualizer");
        assert!(!has(SpeakerPreset::Voice));
    }

    #[test]
    fn widener_widens_low_and_mid_frequencies() {
        // Measured: side ~10 dB over mid below 800 Hz, no change above 6 kHz.
        let w = SpeakerPreset::Dynamic.chain().unwrap().widener.unwrap();
        assert!(w.side_db(200.0, SAMPLE_RATE) > 8.0);
        assert!(w.side_db(10_000.0, SAMPLE_RATE).abs() < 1.5);
    }

    #[test]
    fn leveler_and_eq_reproduce_measured_1k_gain() {
        // Mono 1 kHz: EQ (≈0 dB) + leveler must equal the measured gain at every level.
        for p in SpeakerPreset::ALL {
            let Some(c) = p.chain() else { continue };
            let m = p.measured().unwrap();
            for (i, measured) in m.gain_db.iter().enumerate() {
                let total = c.mono_db(1000.0) as f32 + c.leveler.gain_db[i];
                assert!(
                    (total - measured).abs() < 0.6,
                    "{p:?} level {i}: {total} vs {measured}"
                );
            }
        }
    }

    #[test]
    fn priority_presets_keep_their_boost() {
        let g = SpeakerPreset::GamePerformance.chain().unwrap();
        assert!(g.leveler.max_boost_db() > 20.0);
    }
}
