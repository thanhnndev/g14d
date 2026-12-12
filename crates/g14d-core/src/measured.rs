//! Dynamics measured on Windows Dolby Atmos (DAX3), GA403WM speakers, system volume 64 %.
//!
//! Source: `zephyrus-g14-linux-migration/docs/dolby-results.md`, section 5 summary table (phase 2, WASAPI loopback,
//! one run per state). Gains are at 1 kHz, so they include whatever EQ and dialog enhancement the profile applies there.

/// Input levels (dBFS) of the measured static gain curve.
pub const LEVELS_DBFS: [f32; 6] = [-60.0, -40.0, -24.0, -12.0, -6.0, -1.0];

/// One measured Dolby state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeasuredState {
    /// State label as used in the measurement data (`data2/<label>`).
    pub label: &'static str,
    /// Gain in dB at 1 kHz for each input level in [`LEVELS_DBFS`].
    pub gain_db: [f32; 6],
    /// Leveler attack time in seconds (−40 → −16 dBFS step).
    pub attack_s: f32,
    /// Leveler release time in seconds (−16 → −40 dBFS step).
    pub release_s: f32,
    /// Speech minus same-spectrum noise at 2 kHz, dB (dialog enhancer).
    pub dialog_2k_db: f32,
    /// Output stereo correlation for uncorrelated input (virtualizer). 0 means no crossfeed.
    pub rho_uncorrelated: f32,
}

macro_rules! state {
    ($label:literal, [$($g:expr),*], $a:expr, $r:expr, $de:expr, $rho:expr) => {
        MeasuredState {
            label: $label,
            gain_db: [$($g),*],
            attack_s: $a,
            release_s: $r,
            dialog_2k_db: $de,
            rho_uncorrelated: $rho,
        }
    };
}

/// All 18 phase-2 states (`off` was only measured in phase 1 and is the identity).
pub const STATES: [MeasuredState; 18] = [
    state!(
        "custom_virt0_lev0",
        [2.9, 3.1, 1.2, 0.2, -1.5, -3.4],
        0.09,
        0.00,
        3.1,
        0.01
    ),
    state!(
        "custom_virt0_lev1",
        [16.9, 22.9, 16.4, 5.8, 1.2, -3.4],
        0.28,
        0.73,
        1.9,
        0.00
    ),
    state!(
        "custom_virt1_lev0",
        [6.8, 5.6, 2.5, 0.7, -1.0, -3.1],
        0.08,
        0.43,
        3.0,
        -0.52
    ),
    state!(
        "custom_virt1_lev1",
        [20.3, 25.7, 16.8, 5.9, 1.4, -3.5],
        0.11,
        0.45,
        1.4,
        -0.53
    ),
    state!(
        "dynamic",
        [6.4, 4.5, 2.5, 1.2, -0.2, -3.1],
        0.00,
        0.44,
        1.3,
        -0.57
    ),
    state!(
        "game_balanced",
        [16.9, 23.9, 15.9, 6.8, 2.4, -3.3],
        0.06,
        0.53,
        -2.3,
        -0.71
    ),
    state!(
        "game_detailed",
        [16.4, 23.4, 15.5, 6.5, 2.4, -2.6],
        0.07,
        0.53,
        -1.7,
        -0.65
    ),
    state!(
        "game_off",
        [17.4, 23.9, 15.9, 6.8, 2.4, -2.7],
        0.12,
        0.47,
        -1.0,
        -0.53
    ),
    state!(
        "game_perf",
        [17.5, 24.2, 15.9, 6.7, 2.4, -2.6],
        0.76,
        0.70,
        -1.0,
        -0.53
    ),
    state!(
        "game_warm",
        [15.8, 22.3, 14.7, 6.0, 1.4, -4.6],
        0.07,
        0.53,
        -2.4,
        -0.72
    ),
    state!(
        "movie_balanced",
        [24.0, 25.9, 18.8, 7.0, 2.2, -2.9],
        0.07,
        0.53,
        -1.8,
        -0.73
    ),
    state!(
        "movie_detailed",
        [23.5, 25.4, 18.5, 6.7, 1.9, -3.0],
        0.28,
        0.53,
        -1.3,
        -0.68
    ),
    state!(
        "movie_off",
        [24.7, 26.5, 18.7, 6.9, 1.9, -3.1],
        1.54,
        0.48,
        -0.2,
        -0.58
    ),
    state!(
        "movie_warm",
        [22.6, 24.6, 17.8, 6.0, 1.1, -4.6],
        0.07,
        0.53,
        -2.0,
        -0.74
    ),
    state!(
        "music_balanced",
        [1.0, 1.2, 1.6, 0.9, -1.0, -3.8],
        0.04,
        0.08,
        -0.1,
        0.00
    ),
    state!(
        "music_detailed",
        [0.6, 0.7, 1.0, 0.5, -1.2, -3.8],
        0.04,
        0.07,
        -0.1,
        0.00
    ),
    state!(
        "music_off",
        [1.4, 1.6, 1.6, 0.9, -1.1, -4.4],
        0.00,
        0.00,
        0.0,
        0.00
    ),
    state!(
        "music_warm",
        [-0.1, -0.1, 0.2, -0.4, -2.1, -4.4],
        0.04,
        0.08,
        -0.1,
        0.00
    ),
];

/// The `voice` state, kept apart because its peak limiter is the strongest (−5.5 dB at −1 dBFS).
pub const VOICE: MeasuredState = state!(
    "voice",
    [7.0, 7.1, 5.7, 3.5, -1.4, -5.5],
    0.00,
    0.07,
    2.1,
    0.01
);

/// Look up a measured state by label.
pub fn find(label: &str) -> Option<&'static MeasuredState> {
    if label == VOICE.label {
        return Some(&VOICE);
    }
    STATES.iter().find(|s| s.label == label)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_are_unique_and_findable() {
        for s in STATES.iter().chain(std::iter::once(&VOICE)) {
            assert_eq!(find(s.label).map(|f| f.label), Some(s.label));
        }
        let mut labels: Vec<_> = STATES.iter().map(|s| s.label).collect();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), STATES.len());
    }

    #[test]
    fn every_profile_limits_near_full_scale() {
        // Section 5.2: every profile has a peak limiter, −3…−5.5 dB at −1 dBFS (music_detailed −3.8, game_detailed −2.6).
        for s in STATES.iter().chain(std::iter::once(&VOICE)) {
            assert!(
                s.gain_db[5] <= -2.5,
                "{} gain at −1 dBFS = {}",
                s.label,
                s.gain_db[5]
            );
        }
    }
}
