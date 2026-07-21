//! The `.ditherproj.json` project file format (Phase 4).
//!
//! Deliberately *not* the same shape as `dither_core::presets`'
//! `PresetDescriptor` (which describes a single hardcoded algorithm) --
//! a project is an arbitrary graph: any number of nodes, wired however
//! the user wired them. This module only holds plain, serde-friendly
//! data; the logic that builds one of these from a live
//! `NodeEditorScreen` (and rebuilds a live graph from one) lives on
//! `NodeEditorScreen` itself in `node_editor.rs`, since that's the only
//! place with access to the editor's private graph state.
//!
//! What's deliberately *not* saved: the source image's pixel data --
//! only its file path. Reopening a project re-reads the image from disk,
//! same as opening it fresh. If the file has moved, opening the project
//! still rebuilds the graph, just without a source image loaded (same
//! experience as building a graph before ever picking an Image Input's
//! source).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use dither_core::dither::composite::CompositeMode;
use dither_core::dither::filters::FlipRotateMode;

use crate::node_editor::{EditorDataType, EditorNodeTemplate, KernelChoice};

#[derive(Serialize, Deserialize)]
pub struct ProjectFile {
    /// Bumped if this format ever needs a breaking change; unrecognized
    /// versions should be rejected with a clear error rather than
    /// silently misinterpreted.
    pub version: u32,
    pub source_image_path: Option<PathBuf>,
    /// Index into `nodes` (not `egui_node_editor`'s own `NodeId`, which
    /// isn't stable across save/load) of the node whose output was the
    /// active preview when the project was saved.
    pub active_output: Option<usize>,
    pub nodes: Vec<ProjectNode>,
    pub connections: Vec<ProjectConnection>,
}

impl ProjectFile {
    /// Bumped to 11 this round: `ProjectNode` gained `sensor_kind`/
    /// `sensor_area`/`sensor_gain`/`sensor_gamma`/`sensor_invert` for
    /// the new Sensor/Sensor Adjust nodes (Sensor Adjust also reuses
    /// `blur_radius` for its smoothing radius), plus `PinchBulge`/
    /// `Ripple`/`NoiseOverlay` gained an optional `modulation` input
    /// port (a wire, not a new saved scalar field -- connections carry
    /// that, not `ProjectNode`), so v1-v10 files can't deserialize
    /// cleanly -- rejected outright by the version check in
    /// `NodeEditorScreen::load_project` rather than guessed at.
    ///
    /// Also within v11 (not a separate bump, since no v11 file has
    /// shipped yet): `EditorDataType` gained a `Modulation` variant --
    /// `Sensor`'s output, `SensorAdjust`'s in/out, and the `modulation`
    /// ports on `PinchBulge`/`Ripple`/`NoiseOverlay` are now typed
    /// `Modulation` rather than `Image`, so a v11 file saved before this
    /// change with any of those connections wired would reconnect them
    /// as the wrong type. Harmless in practice (nothing has saved a v11
    /// file yet), but noted here in case that assumption ever stops
    /// being true.
    ///
    /// Bumped to 12 (Round 16b): `ProjectNode` gained the `Field` node's
    /// `field_kind`/`field_cx`/`field_cy`/`field_angle`/`field_phase`/
    /// `field_scale` (Field reuses `gen_width`/`gen_height` for size) and
    /// the `Mod Math` node's `mod_op`/`mod_a_const`/`mod_b_const`/
    /// `mod_mix`, so v11 files can't deserialize the new fields and are
    /// rejected by the version check rather than defaulted silently.
    ///
    /// Bumped to 13 (Round 16c): `ProjectNode` gained `show_modulation`
    /// (whether a per-variable-modulation node's Modulation input ports
    /// are currently exposed), so the drawer's open/closed state -- and
    /// therefore which modulation ports even exist to reconnect -- round-
    /// trips through save/load.
    pub const CURRENT_VERSION: u32 = 13;
}

/// One node's template and parameters, plus its canvas position. `id` is
/// this node's index within the project's own `nodes` list -- purely a
/// local numbering scheme so `ProjectConnection` can reference nodes
/// without depending on `egui_node_editor`'s slotmap-based `NodeId`.
#[derive(Serialize, Deserialize)]
pub struct ProjectNode {
    pub id: usize,
    pub template: EditorNodeTemplate,
    pub x: f32,
    pub y: f32,
    pub kernel_choice: KernelChoice,
    pub bayer_size: u32,
    pub line_scale: f32,
    pub warp_scale: f32,
    pub downscale_factor: u32,
    pub upscale_factor: u32,
    pub blend_mix: f32,
    pub quantize_levels: u32,
    pub expression: String,
    pub solid_color: [f32; 4],
    pub sample_use_point: bool,
    pub sample_x: f32,
    pub sample_y: f32,
    pub sample_chunk_radius: u32,
    pub duotone_shadow: [f32; 4],
    pub duotone_highlight: [f32; 4],
    pub shift_r: (i32, i32),
    pub shift_g: (i32, i32),
    pub shift_b: (i32, i32),
    pub pixel_sort_low: f32,
    pub pixel_sort_high: f32,
    pub pixel_sort_vertical: bool,
    pub block_size: u32,
    pub block_max_offset: u32,
    pub block_seed: u32,
    pub noise_amount: f32,
    pub noise_seed: u32,
    pub composite_mode: CompositeMode,
    pub blur_radius: u32,
    pub sharpen_amount: f32,
    pub brightness: f32,
    pub contrast: f32,
    pub gamma_value: f32,
    pub hue_shift: f32,
    pub sat_mul: f32,
    pub val_mul: f32,
    pub vignette_strength: f32,
    pub vignette_radius: f32,
    pub flip_rotate_mode: FlipRotateMode,
    pub gen_width: u32,
    pub gen_height: u32,
    pub gen_cell_size: u32,
    pub gen_vertical: bool,
    pub gen_color_a: [f32; 4],
    pub gen_color_b: [f32; 4],
    pub stripes_angle: f32,
    pub stripes_phase: f32,
    pub stripes_spacing: u32,
    pub stripes_thickness: u32,
    pub stripes_hard_edge: bool,
    pub pattern_invert: bool,
    pub pattern_binarize: bool,
    pub pattern_threshold: f32,
    pub pattern_contrast: f32,
    pub bars_softness: f32,
    pub warp_amount: f32,
    pub distort_scale: f32,
    pub scanline_spacing: u32,
    pub scanline_thickness: u32,
    pub scanline_strength: f32,
    pub scanline_vertical: bool,
    pub pattern_cells_w: u32,
    pub pattern_cells_h: u32,
    pub number_value: f32,
    pub displace_x_strength: f32,
    pub displace_y_strength: f32,
    pub displace_amount: f32,
    pub cb_shadows: f32,
    pub cb_midtones: f32,
    pub cb_highlights: f32,
    pub perspective_skew: f32,
    pub bit_crush_bits: u32,
    pub crop_x0: f32,
    pub crop_y0: f32,
    pub crop_x1: f32,
    pub crop_y1: f32,
    pub threshold_value: f32,
    pub palette_size: u32,
    pub convert_from: EditorDataType,
    pub convert_to: EditorDataType,
    pub map_is_pattern: bool,
    pub color_grid_interval: u32,
    pub color_grid_brightness_mix: f32,
    pub mask_invert: bool,
    pub sensor_kind: dither_core::dither::sensors::SensorKind,
    pub sensor_area: u32,
    pub sensor_gain: f32,
    pub sensor_gamma: f32,
    pub sensor_invert: bool,
    pub field_kind: dither_core::dither::sensors::FieldKind,
    pub field_cx: f32,
    pub field_cy: f32,
    pub field_angle: f32,
    pub field_phase: f32,
    pub field_scale: f32,
    pub mod_op: dither_core::dither::sensors::ModOp,
    pub mod_a_const: f32,
    pub mod_b_const: f32,
    pub mod_mix: f32,
    pub show_modulation: bool,
}

#[derive(Serialize, Deserialize)]
pub struct ProjectConnection {
    pub from_node: usize,
    pub from_port: String,
    pub to_node: usize,
    pub to_port: String,
}
