//! Shared types for g14d: presets, per-app display rules, config.
//!
//! ASUS hardware control is NOT here: that belongs to asusctl/asusd.

/// Speaker processing preset, rebuilt from the loopback measurements in
/// `zephyrus-g14-linux-migration/dolby-capture`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerPreset {
    Off,
    Dynamic,
    GamePerformance,
    Movie,
    Music,
    Voice,
}
