//! Speaker presets: which measured state each one rebuilds, and the processing chain derived from it.

use crate::biquad::{Band, cascade_db};
use crate::fitted;
use crate::leveler::LevelerParams;
use crate::measured::{self, MeasuredState};

/// Intelligent EQ setting of the Game, Movie and Music profiles on Windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ieq {
    Detailed,
    /// The Windows default.
    Balanced,
    Warm,
    Off,
}

impl Ieq {
    pub const ALL: [Ieq; 4] = [Ieq::Detailed, Ieq::Balanced, Ieq::Warm, Ieq::Off];

    /// Suffix of the measured state label (`movie_<suffix>`).
    fn label_suffix(self) -> &'static str {
        match self {
            Ieq::Detailed => "detailed",
            Ieq::Balanced => "balanced",
            Ieq::Warm => "warm",
            Ieq::Off => "off",
        }
    }

    /// Suffix of the preset id; Balanced has none, so `movie` is Movie with Balanced IEQ.
    fn id_suffix(self) -> &'static str {
        match self {
            Ieq::Detailed => "-detailed",
            Ieq::Balanced => "",
            Ieq::Warm => "-warm",
            Ieq::Off => "-ieq-off",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Ieq::Detailed => "Detailed",
            Ieq::Balanced => "Balanced",
            Ieq::Warm => "Warm",
            Ieq::Off => "IEQ off",
        }
    }
}

/// Profile as chosen on Windows; a [`SpeakerPreset`] is a profile plus its options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Profile {
    Off,
    Dynamic,
    Game,
    Movie,
    Music,
    Voice,
    Custom,
}

impl Profile {
    pub const ALL: [Profile; 7] = [
        Profile::Off,
        Profile::Dynamic,
        Profile::Game,
        Profile::Movie,
        Profile::Music,
        Profile::Voice,
        Profile::Custom,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Profile::Off => "Off",
            Profile::Dynamic => "Dynamic",
            Profile::Game => "Game",
            Profile::Movie => "Movie",
            Profile::Music => "Music",
            Profile::Voice => "Voice",
            Profile::Custom => "Custom",
        }
    }
}

/// Speaker processing preset: one measured Windows state (or Off).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpeakerPreset {
    /// No processing: flat control values on the running filter ([`SpeakerChain::flat`]).
    Off,
    /// Dolby "Dynamic", the Windows default. Priority preset.
    Dynamic,
    /// Dolby "Game" with Performance mode on (no IEQ choice). Priority preset.
    GamePerformance,
    /// Dolby "Game" with Performance mode off.
    Game(Ieq),
    Movie(Ieq),
    Music(Ieq),
    Voice,
    /// "Custom 1" with a flat EQ and the Surround virtualizer and Volume leveler toggles.
    Custom {
        virtualizer: bool,
        leveler: bool,
    },
}

impl SpeakerPreset {
    /// Every preset, grouped by profile, Windows defaults first within a profile.
    pub const ALL: [SpeakerPreset; 20] = [
        SpeakerPreset::Off,
        SpeakerPreset::Dynamic,
        SpeakerPreset::GamePerformance,
        SpeakerPreset::Game(Ieq::Balanced),
        SpeakerPreset::Game(Ieq::Detailed),
        SpeakerPreset::Game(Ieq::Warm),
        SpeakerPreset::Game(Ieq::Off),
        SpeakerPreset::Movie(Ieq::Balanced),
        SpeakerPreset::Movie(Ieq::Detailed),
        SpeakerPreset::Movie(Ieq::Warm),
        SpeakerPreset::Movie(Ieq::Off),
        SpeakerPreset::Music(Ieq::Balanced),
        SpeakerPreset::Music(Ieq::Detailed),
        SpeakerPreset::Music(Ieq::Warm),
        SpeakerPreset::Music(Ieq::Off),
        SpeakerPreset::Voice,
        SpeakerPreset::Custom {
            virtualizer: true,
            leveler: true,
        },
        SpeakerPreset::Custom {
            virtualizer: true,
            leveler: false,
        },
        SpeakerPreset::Custom {
            virtualizer: false,
            leveler: true,
        },
        SpeakerPreset::Custom {
            virtualizer: false,
            leveler: false,
        },
    ];

    /// Stable id used in config files, the CLI and D-Bus, e.g. `movie`, `movie-detailed`, `custom-no-leveler`.
    pub fn id(self) -> String {
        match self {
            SpeakerPreset::Off => "off".into(),
            SpeakerPreset::Dynamic => "dynamic".into(),
            SpeakerPreset::GamePerformance => "game-performance".into(),
            SpeakerPreset::Game(i) => format!("game{}", i.id_suffix()),
            SpeakerPreset::Movie(i) => format!("movie{}", i.id_suffix()),
            SpeakerPreset::Music(i) => format!("music{}", i.id_suffix()),
            SpeakerPreset::Voice => "voice".into(),
            SpeakerPreset::Custom {
                virtualizer,
                leveler,
            } => {
                let mut id = String::from("custom");
                if !virtualizer {
                    id.push_str("-no-virtualizer");
                }
                if !leveler {
                    id.push_str("-no-leveler");
                }
                id
            }
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.id() == id)
    }

    pub fn profile(self) -> Profile {
        match self {
            SpeakerPreset::Off => Profile::Off,
            SpeakerPreset::Dynamic => Profile::Dynamic,
            SpeakerPreset::GamePerformance | SpeakerPreset::Game(_) => Profile::Game,
            SpeakerPreset::Movie(_) => Profile::Movie,
            SpeakerPreset::Music(_) => Profile::Music,
            SpeakerPreset::Voice => Profile::Voice,
            SpeakerPreset::Custom { .. } => Profile::Custom,
        }
    }

    /// IEQ setting, for the profiles that have one.
    pub fn ieq(self) -> Option<Ieq> {
        match self {
            SpeakerPreset::Game(i) | SpeakerPreset::Movie(i) | SpeakerPreset::Music(i) => Some(i),
            _ => None,
        }
    }

    /// Human-readable name, e.g. `Movie · Detailed`, `Game · Performance`, `Custom · virtualizer off`.
    pub fn name(self) -> String {
        let p = self.profile().name();
        match self {
            SpeakerPreset::GamePerformance => format!("{p} · Performance"),
            SpeakerPreset::Game(i) | SpeakerPreset::Movie(i) | SpeakerPreset::Music(i) => {
                format!("{p} · {}", i.name())
            }
            SpeakerPreset::Custom {
                virtualizer,
                leveler,
            } => match (virtualizer, leveler) {
                (true, true) => p.to_string(),
                (true, false) => format!("{p} · leveler off"),
                (false, true) => format!("{p} · virtualizer off"),
                (false, false) => format!("{p} · virtualizer and leveler off"),
            },
            _ => p.to_string(),
        }
    }

    /// Label of the measured state (`data2/<label>`), `None` for Off.
    pub fn state_label(self) -> Option<String> {
        Some(match self {
            SpeakerPreset::Off => return None,
            SpeakerPreset::Dynamic => "dynamic".into(),
            SpeakerPreset::GamePerformance => "game_perf".into(),
            SpeakerPreset::Game(i) => format!("game_{}", i.label_suffix()),
            SpeakerPreset::Movie(i) => format!("movie_{}", i.label_suffix()),
            SpeakerPreset::Music(i) => format!("music_{}", i.label_suffix()),
            SpeakerPreset::Voice => "voice".into(),
            SpeakerPreset::Custom {
                virtualizer,
                leveler,
            } => format!(
                "custom_virt{}_lev{}",
                u8::from(virtualizer),
                u8::from(leveler)
            ),
        })
    }

    /// Chain to apply to the running filter: the measured chain, or [`SpeakerChain::flat`] for Off.
    pub fn chain_or_flat(self) -> SpeakerChain {
        self.chain().unwrap_or_else(SpeakerChain::flat)
    }

    /// Measured Dolby state this preset rebuilds (`None` for [`SpeakerPreset::Off`]).
    pub fn measured(self) -> Option<&'static MeasuredState> {
        measured::find(&self.state_label()?)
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

/// Steering after the widener (`g14d_dsp::steer`): amounts 0..1 and the folded level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteerParams {
    /// Fold anti-phase input into phase.
    pub fold: f32,
    /// Level of folded anti-phase input relative to in-phase input of the same level, dB.
    pub fold_db: f32,
    /// Let a source in one channel bypass the widener.
    pub keep_panned: f32,
    /// Above this frequency the output is the widener's input (Linkwitz–Riley crossover); 0 is off.
    pub dry_above_hz: f32,
}

impl SteerParams {
    pub const OFF: Self = Self {
        fold: 0.0,
        fold_db: 0.0,
        keep_panned: 0.0,
        dry_above_hz: 0.0,
    };
}

/// Measured on Windows: with the virtualizer on, anti-phase pink noise comes out in phase (ρ +0.98…+1.00), 3.5–4.0 dB
/// below in-phase pink noise of the same level (`corr_-1.0` against `corr_+1.0`, all ten states). Set 0.6 dB lower
/// than that, because the leveler then gives the quieter folded signal a little more gain (replay: −3.3…−4.0 dB).
pub const FOLD_DB: f32 = -4.3;

/// Above this the widener's output is replaced by its input. Windows' side gain is 0 dB above 6 kHz and a hard-panned
/// source stays in its speaker there (−56 to −73 dB in the other one); the fitted side filters match the magnitude but
/// not the phase, which leaked −14 dB at 6 kHz. A lower crossover adds dry signal where Windows still cuts the side
/// (−9 dB near 4 kHz): at 5 kHz side − mid for uncorrelated noise went from 0.62 to 1.30 dB RMS, at 7 kHz to 0.81.
pub const DRY_ABOVE_HZ: f32 = 7000.0;

/// Full speaker chain: EQ, widener, leveler, limiter.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerChain {
    pub label: &'static str,
    /// Per-channel EQ fitted to the mono sweep (Intelligent EQ and dialog enhancement together, as measured at
    /// −20 dBFS), 0 dB at 1 kHz.
    pub eq: Vec<Band>,
    pub widener: Option<Widener>,
    pub leveler: LevelerParams,
    pub steer: SteerParams,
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
        // The leveler fitted to the Windows replay where there is one; otherwise the measured 1 kHz curve.
        let leveler = crate::leveler_fit::find(m.label)
            .copied()
            .unwrap_or_else(|| {
                let mut l = LevelerParams::from_measured(m);
                for g in &mut l.gain_db {
                    *g -= eq_1k;
                }
                l
            });
        Some(Self {
            label: m.label,
            eq,
            widener: f.widener.map(|w| Widener {
                gain_db: w.gain_db,
                bands: w.bands.to_vec(),
            }),
            leveler,
            // Windows folds anti-phase in every state with the virtualizer on; only Dynamic keeps a source panned to
            // one channel in its speaker (left-only sweep: −28 dB in the right speaker at 1 kHz, −3.6 dB in Game).
            steer: if f.widener.is_some() {
                SteerParams {
                    fold: 1.0,
                    fold_db: FOLD_DB,
                    keep_panned: if m.label == "dynamic" { 1.0 } else { 0.0 },
                    dry_above_hz: DRY_ABOVE_HZ,
                }
            } else {
                SteerParams::OFF
            },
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
            leveler: LevelerParams::plain([0.0; 6], crate::leveler::DEFAULT_ATTACK_S, 0.5),
            steer: SteerParams::OFF,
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
    fn ids_round_trip_and_are_unique() {
        let mut seen = std::collections::HashSet::new();
        for p in SpeakerPreset::ALL {
            assert_eq!(SpeakerPreset::from_id(&p.id()), Some(p));
            assert!(seen.insert(p.id()), "duplicate id {}", p.id());
        }
        assert_eq!(SpeakerPreset::from_id("dolby"), None);
    }

    #[test]
    fn earlier_ids_still_work() {
        assert_eq!(
            SpeakerPreset::from_id("movie"),
            Some(SpeakerPreset::Movie(Ieq::Balanced))
        );
        assert_eq!(
            SpeakerPreset::from_id("music"),
            Some(SpeakerPreset::Music(Ieq::Balanced))
        );
        assert_eq!(
            SpeakerPreset::from_id("game-performance"),
            Some(SpeakerPreset::GamePerformance)
        );
    }

    #[test]
    fn every_measured_state_has_one_preset() {
        let labels: Vec<String> = SpeakerPreset::ALL
            .iter()
            .filter_map(|p| p.state_label())
            .collect();
        for s in crate::measured::STATES
            .iter()
            .chain(std::iter::once(&crate::measured::VOICE))
        {
            assert_eq!(
                labels.iter().filter(|l| *l == s.label).count(),
                1,
                "{}",
                s.label
            );
        }
        assert_eq!(labels.len(), crate::measured::STATES.len() + 1);
    }

    #[test]
    fn every_preset_belongs_to_its_profile() {
        for p in SpeakerPreset::ALL {
            assert_eq!(
                p.ieq().is_some(),
                matches!(p.profile(), Profile::Movie | Profile::Music)
                    || matches!(p, SpeakerPreset::Game(_)),
                "{}",
                p.id()
            );
            assert!(p.name().starts_with(p.profile().name()));
        }
        for profile in Profile::ALL {
            assert!(
                SpeakerPreset::ALL.iter().any(|p| p.profile() == profile),
                "{profile:?}"
            );
        }
    }

    #[test]
    fn leveler_toggle_matches_measurement() {
        // Custom with the leveler on boosts quiet input far more than with it off (+22.9 vs +3.1 dB at -40 dBFS).
        let on = SpeakerPreset::Custom {
            virtualizer: false,
            leveler: true,
        }
        .chain()
        .unwrap();
        let off = SpeakerPreset::Custom {
            virtualizer: false,
            leveler: false,
        }
        .chain()
        .unwrap();
        assert!(on.leveler.max_boost_db() > off.leveler.max_boost_db() + 15.0);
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
        // Measured: Dynamic, Movie, Game and Custom with the virtualizer on decorrelate; Music, Voice and Custom with
        // the virtualizer off do not (dolby-results.md, phase 2 item 4).
        for p in SpeakerPreset::ALL {
            let Some(c) = p.chain() else { continue };
            let expected = match p {
                SpeakerPreset::Music(_) | SpeakerPreset::Voice => false,
                SpeakerPreset::Custom { virtualizer, .. } => virtualizer,
                _ => true,
            };
            assert_eq!(c.widener.is_some(), expected, "{}", p.id());
        }
    }

    #[test]
    fn widener_widens_low_and_mid_frequencies() {
        // Measured: side ~10 dB over mid below 800 Hz, no change above 6 kHz.
        let w = SpeakerPreset::Dynamic.chain().unwrap().widener.unwrap();
        assert!(w.side_db(200.0, SAMPLE_RATE) > 8.0);
        assert!(w.side_db(10_000.0, SAMPLE_RATE).abs() < 1.5);
    }

    #[test]
    fn steering_only_with_the_virtualizer() {
        // Windows folds anti-phase only with the virtualizer on, and keeps hard-panned sources only in Dynamic.
        for p in SpeakerPreset::ALL {
            let Some(c) = p.chain() else { continue };
            let s = c.steer;
            assert_eq!(s.fold > 0.0, c.widener.is_some(), "{}", p.id());
            assert_eq!(s.dry_above_hz > 0.0, c.widener.is_some(), "{}", p.id());
            assert_eq!(
                s.keep_panned > 0.0,
                p == SpeakerPreset::Dynamic,
                "{}",
                p.id()
            );
        }
        assert_eq!(SpeakerChain::flat().steer, SteerParams::OFF);
    }

    #[test]
    fn every_preset_uses_the_fitted_leveler() {
        // The curve is fitted to the Windows replay (steady noise, steps, sweeps at six frequencies), so it no longer
        // equals the 1 kHz sweep table; `docs/speaker-linux-measurements.md` has the replay against Windows.
        for p in SpeakerPreset::ALL {
            let Some(c) = p.chain() else { continue };
            let label = p.measured().unwrap().label;
            assert_eq!(Some(&c.leveler), crate::leveler_fit::find(label), "{label}");
        }
    }

    #[test]
    fn priority_presets_keep_their_boost() {
        let g = SpeakerPreset::GamePerformance.chain().unwrap();
        assert!(g.leveler.max_boost_db() > 20.0);
    }
}
