//! Core image buffer type and dithering algorithms for the Dither app.
//!
//! This crate is intentionally UI-agnostic: it knows nothing about egui,
//! windows, or files on disk beyond decoding/encoding via the `image`
//! crate. That keeps it testable on its own and reusable later from a
//! CLI or the future node-graph engine (see the planning doc, Phase 2).

pub mod buffer;
pub mod dither;
pub mod presets;
pub mod resize;
pub mod svg;

pub use buffer::Buffer;
pub use dither::{apply_preset, Preset};
pub use presets::{AlgorithmDescriptor, PresetDescriptor};
pub use resize::{downscale_box, upscale_nearest};
