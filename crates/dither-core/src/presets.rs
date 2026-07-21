//! Serializable descriptions of the built-in presets.
//!
//! This is deliberately small — it is *not* the future node-graph
//! preset format from Phase 4 of the planning doc, which will need to
//! describe an arbitrary graph of nodes and wires. What it does give v1
//! is a real, working answer to "presets should be exportable": every
//! built-in preset can be dumped to a standalone, human-readable JSON
//! file describing exactly which algorithm and parameters it uses, and
//! that file can be copied, shared, or dropped into another copy of the
//! app's `presets/` folder.
//!
//! When Phase 4 introduces the real node graph, this format is the
//! natural stepping stone: `AlgorithmDescriptor` already separates
//! "which algorithm" from "which parameters" the same way a node graph
//! separates node type from node params.

use serde::{Deserialize, Serialize};

use crate::dither::error_diffusion;
use crate::dither::Preset;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct PresetDescriptor {
    pub name: String,
    pub description: String,
    pub algorithm: AlgorithmDescriptor,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(tag = "type")]
pub enum AlgorithmDescriptor {
    /// `kernel` entries are `(dx, dy, weight)`, same shape as
    /// `error_diffusion::Kernel`.
    ErrorDiffusion { kernel: Vec<(i32, i32, f32)> },
    OrderedBayer { matrix_size: u32 },
    RandomThreshold,
    ModulatedDiffuse { line_scale: f32, warp_scale: f32 },
}

impl Preset {
    /// A filesystem-safe identifier, used for the `presets/<slug>.json`
    /// filename.
    pub fn slug(&self) -> &'static str {
        match self {
            Preset::FloydSteinberg => "floyd-steinberg",
            Preset::Atkinson => "atkinson",
            Preset::JarvisJudiceNinke => "jarvis-judice-ninke",
            Preset::Stucki => "stucki",
            Preset::Sierra => "sierra",
            Preset::Bayer2x2 => "bayer-2x2",
            Preset::Bayer4x4 => "bayer-4x4",
            Preset::Bayer8x8 => "bayer-8x8",
            Preset::RandomThreshold => "random-threshold",
            Preset::ModulatedDiffuse => "modulated-diffuse",
            Preset::ModulatedDiffuseFine => "modulated-diffuse-fine",
        }
    }

    pub fn to_descriptor(&self) -> PresetDescriptor {
        let algorithm = match self {
            Preset::FloydSteinberg => AlgorithmDescriptor::ErrorDiffusion {
                kernel: error_diffusion::FLOYD_STEINBERG.to_vec(),
            },
            Preset::Atkinson => AlgorithmDescriptor::ErrorDiffusion {
                kernel: error_diffusion::ATKINSON.to_vec(),
            },
            Preset::JarvisJudiceNinke => AlgorithmDescriptor::ErrorDiffusion {
                kernel: error_diffusion::JARVIS_JUDICE_NINKE.to_vec(),
            },
            Preset::Stucki => AlgorithmDescriptor::ErrorDiffusion {
                kernel: error_diffusion::STUCKI.to_vec(),
            },
            Preset::Sierra => AlgorithmDescriptor::ErrorDiffusion {
                kernel: error_diffusion::SIERRA.to_vec(),
            },
            Preset::Bayer2x2 => AlgorithmDescriptor::OrderedBayer { matrix_size: 2 },
            Preset::Bayer4x4 => AlgorithmDescriptor::OrderedBayer { matrix_size: 4 },
            Preset::Bayer8x8 => AlgorithmDescriptor::OrderedBayer { matrix_size: 8 },
            Preset::RandomThreshold => AlgorithmDescriptor::RandomThreshold,
            Preset::ModulatedDiffuse => AlgorithmDescriptor::ModulatedDiffuse {
                line_scale: 6.0,
                warp_scale: 1.5,
            },
            Preset::ModulatedDiffuseFine => AlgorithmDescriptor::ModulatedDiffuse {
                line_scale: 3.0,
                warp_scale: 1.0,
            },
        };

        PresetDescriptor {
            name: self.label().to_string(),
            description: self.description().to_string(),
            algorithm,
        }
    }
}

impl PresetDescriptor {
    pub fn to_json_pretty(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }
}
