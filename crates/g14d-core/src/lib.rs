//! Shared core of g14d: speaker presets rebuilt from the Dolby loopback measurements, biquad maths, the PipeWire
//! filter-chain generator, per-app display rules and a small JSON reader. Standard library only, no I/O.
//!
//! ASUS hardware control is NOT here: that belongs to asusctl/asusd.

pub mod biquad;
pub mod dbus;
pub mod display;
pub mod filter_chain;
pub mod fitted;
pub mod json;
pub mod leveler;
pub mod leveler_fit;
pub mod measured;
pub mod preset;

pub use preset::{Ieq, Profile, SpeakerChain, SpeakerPreset};
