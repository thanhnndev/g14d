//! Shared core of g14d: speaker presets rebuilt from the Dolby loopback measurements, biquad maths, the PipeWire
//! filter-chain generator, and per-app display rules. Standard library only, no I/O.
//!
//! ASUS hardware control is NOT here: that belongs to asusctl/asusd.

pub mod biquad;
pub mod dbus;
pub mod display;
pub mod filter_chain;
pub mod fitted;
pub mod leveler;
pub mod measured;
pub mod preset;

pub use preset::{Ieq, Profile, SpeakerChain, SpeakerPreset};
