pub mod audio;
pub mod color;
pub mod composite;
pub mod crossmod;
pub mod effects;
pub mod error_diffusion;
pub mod expr;
pub mod filters;
pub mod fx;
pub mod fx_extra;
pub mod generators;
pub mod glitch;
pub mod halftone;
pub mod lut;
pub mod ordered;
pub mod palette;
pub mod patterns;
pub mod quantize;
pub mod random;
pub mod sensors;
pub mod signals;
pub mod tape;
pub mod wave;

use crate::buffer::Buffer;

/// The v1 built-in preset list (see planning doc section 4).
///
/// This is deliberately a flat enum for now — Phase 1 hardcodes these as
/// plain functions rather than node graphs. Phase 4 replaces this with
/// presets loaded from serialized graph files in `presets/`, at which
/// point every variant here becomes a shipped `.ditherpreset` file
/// instead of a Rust match arm. Keeping `label()` next to each variant
/// now is what makes that migration mechanical later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    FloydSteinberg,
    Atkinson,
    JarvisJudiceNinke,
    Stucki,
    Sierra,
    Bayer2x2,
    Bayer4x4,
    Bayer8x8,
    RandomThreshold,
    ModulatedDiffuse,
    ModulatedDiffuseFine,
}

impl Preset {
    pub const ALL: [Preset; 11] = [
        Preset::FloydSteinberg,
        Preset::Atkinson,
        Preset::JarvisJudiceNinke,
        Preset::Stucki,
        Preset::Sierra,
        Preset::Bayer2x2,
        Preset::Bayer4x4,
        Preset::Bayer8x8,
        Preset::RandomThreshold,
        Preset::ModulatedDiffuse,
        Preset::ModulatedDiffuseFine,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Preset::FloydSteinberg => "Floyd-Steinberg",
            Preset::Atkinson => "Atkinson",
            Preset::JarvisJudiceNinke => "Jarvis-Judice-Ninke",
            Preset::Stucki => "Stucki",
            Preset::Sierra => "Sierra",
            Preset::Bayer2x2 => "Ordered (Bayer 2x2)",
            Preset::Bayer4x4 => "Ordered (Bayer 4x4)",
            Preset::Bayer8x8 => "Ordered (Bayer 8x8)",
            Preset::RandomThreshold => "Random Threshold",
            Preset::ModulatedDiffuse => "Modulated Diffuse",
            Preset::ModulatedDiffuseFine => "Modulated Diffuse (Fine)",
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            Preset::FloydSteinberg => "Classic 4-neighbor error diffusion.",
            Preset::Atkinson => "Lighter, higher-contrast diffusion (classic Mac look).",
            Preset::JarvisJudiceNinke => "Wide 12-neighbor kernel, smoother gradients.",
            Preset::Stucki => "Wide kernel, slightly sharper than JJN.",
            Preset::Sierra => "Faster wide-kernel variant, similar look to Stucki.",
            Preset::Bayer2x2 => "Coarse crosshatch ordered dither.",
            Preset::Bayer4x4 => "Medium crosshatch ordered dither.",
            Preset::Bayer8x8 => "Fine crosshatch ordered dither.",
            Preset::RandomThreshold => "Pure per-pixel white-noise threshold.",
            Preset::ModulatedDiffuse => "Wavy moire scanlines, bulging with local brightness.",
            Preset::ModulatedDiffuseFine => "Tighter, denser variant of Modulated Diffuse.",
        }
    }
}

/// Apply a built-in preset to a source buffer, producing a new buffer
/// at the same resolution. Every preset currently reduces the image to
/// a black/white mask via grayscale + threshold/diffusion; palette-aware
/// variants are future work (see planning doc section 4, "N-bit palette
/// variants").
pub fn apply_preset(preset: Preset, source: &Buffer) -> Buffer {
    let gray = source.to_grayscale_f32();
    let (w, h) = (source.width, source.height);

    let mask = match preset {
        Preset::FloydSteinberg => error_diffusion::diffuse(&gray, w, h, error_diffusion::FLOYD_STEINBERG),
        Preset::Atkinson => error_diffusion::diffuse(&gray, w, h, error_diffusion::ATKINSON),
        Preset::JarvisJudiceNinke => error_diffusion::diffuse(&gray, w, h, error_diffusion::JARVIS_JUDICE_NINKE),
        Preset::Stucki => error_diffusion::diffuse(&gray, w, h, error_diffusion::STUCKI),
        Preset::Sierra => error_diffusion::diffuse(&gray, w, h, error_diffusion::SIERRA),
        Preset::Bayer2x2 => ordered::ordered_dither(&gray, w, h, 2),
        Preset::Bayer4x4 => ordered::ordered_dither(&gray, w, h, 4),
        Preset::Bayer8x8 => ordered::ordered_dither(&gray, w, h, 8),
        Preset::RandomThreshold => random::random_threshold(&gray, w, h),
        Preset::ModulatedDiffuse => wave::modulated_diffuse(&gray, w, h, 6.0, 1.5, None, None),
        Preset::ModulatedDiffuseFine => wave::modulated_diffuse(&gray, w, h, 3.0, 1.0, None, None),
    };

    Buffer::from_bw_mask(w, h, &mask)
}
