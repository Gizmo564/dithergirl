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

#[derive(Clone, Debug, Serialize, Deserialize)]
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
    /// Global linear-light (gamma-correct) dithering toggle.
    #[serde(default)]
    pub linear_dither: bool,
    /// Global soundtrack (Video panel).
    #[serde(default)]
    pub soundtrack_path: Option<PathBuf>,
    /// Labelled boxes drawn behind groups of nodes.
    #[serde(default)]
    pub frames: Vec<FrameBox>,
}

/// A frame/comment box around some nodes (by node uid). It follows its
/// nodes, so it never needs moving by itself.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FrameBox {
    pub title: String,
    pub color: [u8; 3],
    pub members: Vec<u64>,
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
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProjectNode {
    pub id: usize,
    /// The node's stable session identity (see `EditorNodeData::uid`);
    /// `0` in files saved before it existed.
    #[serde(default)]
    pub uid: u64,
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
    /// Curve node keyframe control points `(time, value)`.
    #[serde(default = "default_curve_points")]
    pub curve_points: Vec<(f32, f32)>,
    #[serde(default = "d_contour_bands")]
    pub contour_bands: u32,
    #[serde(default = "d_one")]
    pub contour_thickness: u32,
    #[serde(default)]
    pub contour_invert: bool,
    #[serde(default = "d_six")]
    pub halftone_cell: u32,
    #[serde(default = "d_45")]
    pub halftone_angle: f32,
    #[serde(default)]
    pub halftone_invert: bool,
    #[serde(default = "d_two_f")]
    pub chroma_amount: f32,
    #[serde(default = "d_bloom_threshold")]
    pub bloom_threshold: f32,
    #[serde(default = "d_one_f")]
    pub bloom_intensity: f32,
    #[serde(default = "d_channel_kind")]
    pub channel_kind: dither_core::dither::effects::ChannelKind,
    #[serde(default = "d_join_mode")]
    pub join_mode: dither_core::dither::effects::JoinMode,
    #[serde(default = "d_palette_preset")]
    pub palette_preset: dither_core::dither::palette::PalettePreset,
    #[serde(default = "d_six")]
    pub cmyk_cell: u32,
    #[serde(default)]
    pub error_serpentine: bool,
    #[serde(default = "d_six")]
    pub flow_spacing: u32,
    #[serde(default = "d_flow_length")]
    pub flow_length: f32,
    #[serde(default)]
    pub flow_invert: bool,
    #[serde(default = "d_ascii_cell")]
    pub ascii_cell: u32,
    #[serde(default)]
    pub ascii_invert: bool,
    #[serde(default = "d_jpeg_quality")]
    pub jpeg_quality: f32,
    #[serde(default)]
    pub jpeg_block_shift: u32,
    #[serde(default)]
    pub jpeg_corruption: f32,
    #[serde(default = "d_one")]
    pub jpeg_seed: u32,
    #[serde(default = "d_line_spacing")]
    pub line_spacing: u32,
    #[serde(default = "d_two")]
    pub line_thickness: u32,
    #[serde(default = "d_line_amount")]
    pub line_amount: f32,
    #[serde(default)]
    pub line_vertical: bool,
    #[serde(default)]
    pub line_invert: bool,
    #[serde(default)]
    pub line_dot_spacing: u32,
    #[serde(default)]
    pub line_noise_amount: f32,
    #[serde(default = "d_line_noise_length")]
    pub line_noise_length: f32,
    #[serde(default = "d_line_noise_speed")]
    pub line_noise_speed: f32,
    #[serde(default = "d_line_noise_spike")]
    pub line_noise_spike: f32,
    #[serde(default = "d_one")]
    pub line_noise_seed: u32,
    #[serde(default)]
    pub bypassed: bool,
    /// Extra settings on existing nodes (see `ext_params`); 0 = original behaviour.
    #[serde(default)]
    pub xp: [f32; 8],
    /// ASCII Dither: your own characters.
    #[serde(default)]
    pub ascii_chars: String,
    /// "Apply to" (right-click menu): 0 everything, else one colour component.
    #[serde(default)]
    pub apply_to: u8,
    /// The effect-mask input has been added (right-click > Add effect mask).
    #[serde(default)]
    pub effect_mask_on: bool,
    /// Effect mask settings (see `EditorNodeData::effect_mask_*`).
    #[serde(default)]
    pub effect_mask_invert: bool,
    #[serde(default)]
    pub effect_mask_feather: f32,
    #[serde(default = "d_one_f")]
    pub effect_mask_amount: f32,
    #[serde(default)]
    pub switch_use_b: bool,
    #[serde(default = "default_curve_points")]
    pub tone_curve_points: Vec<(f32, f32)>,
    #[serde(default = "d_tone_channel")]
    pub tone_channel: dither_core::dither::effects::ToneChannel,
    #[serde(default = "d_halftone_shape")]
    pub halftone_shape: dither_core::dither::effects::HalftoneShape,
    #[serde(default = "d_half")]
    pub warp_cx: f32,
    #[serde(default = "d_half")]
    pub warp_cy: f32,
    #[serde(default = "d_true")]
    pub polar_to_polar: bool,
    #[serde(default = "d_six")]
    pub kaleido_segments: u32,
    #[serde(default)]
    pub kaleido_angle: f32,
    #[serde(default = "d_twirl_strength")]
    pub twirl_strength: f32,
    #[serde(default = "d_twirl_radius")]
    pub twirl_radius: f32,
    #[serde(default = "d_temporal_scale")]
    pub temporal_scale: u32,
    #[serde(default = "d_one")]
    pub temporal_seed: u32,
    #[serde(default = "d_one_f")]
    pub temporal_speed: f32,
    #[serde(default = "d_feedback_decay")]
    pub feedback_decay: f32,
    #[serde(default = "d_feedback_mode")]
    pub feedback_mode: dither_core::dither::effects::FeedbackMode,
    #[serde(default = "d_mosh_block")]
    pub mosh_block: u32,
    #[serde(default = "d_mosh_search")]
    pub mosh_search: u32,
    #[serde(default = "d_one_f")]
    pub mosh_amplify: f32,
    #[serde(default)]
    pub mosh_residual: f32,
    #[serde(default)]
    pub mosh_heal: f32,
    #[serde(default)]
    pub mosh_start: u32,
    #[serde(default)]
    pub mosh_refresh: u32,
    #[serde(default = "d_modmix_mode")]
    pub modmix_mode: dither_core::dither::crossmod::MixMode,
    #[serde(default = "d_one_f")]
    pub modmix_amount: f32,
    #[serde(default)]
    pub modmix_invert: bool,
    #[serde(default = "d_sig_op")]
    pub sig_op: dither_core::dither::crossmod::SignalOp,
    #[serde(default = "d_one_f")]
    pub sig_depth: f32,
    #[serde(default = "d_sig_freq")]
    pub sig_freq: f32,
    #[serde(default)]
    pub sig_angle: f32,
    #[serde(default = "d_xfer_mode")]
    pub xfer_mode: dither_core::dither::crossmod::TransferMode,
    #[serde(default = "d_one_f")]
    pub xfer_amount: f32,
    #[serde(default = "d_xfer_radius")]
    pub xfer_radius: u32,
    #[serde(default = "d_lfo_shape")]
    pub lfo_shape: dither_core::dither::signals::LfoShape,
    #[serde(default = "d_one_f")]
    pub lfo_rate: f32,
    #[serde(default)]
    pub lfo_phase: f32,
    #[serde(default = "d_half")]
    pub lfo_duty: f32,
    #[serde(default)]
    pub lfo_min: f32,
    #[serde(default = "d_one_f")]
    pub lfo_max: f32,
    #[serde(default = "d_one")]
    pub lfo_seed: u32,
    #[serde(default = "d_half")]
    pub beat_sensitivity: f32,
    #[serde(default = "d_beat_gap")]
    pub beat_min_gap: f32,
    #[serde(default)]
    pub beat_use_bpm: bool,
    #[serde(default = "d_bpm")]
    pub beat_bpm: f32,
    #[serde(default = "d_beat_attack")]
    pub beat_attack: f32,
    #[serde(default = "d_beat_decay")]
    pub beat_decay: f32,
    #[serde(default = "d_stats_kind")]
    pub stats_kind: dither_core::dither::signals::StatKind,
    #[serde(default = "d_one_f")]
    pub stats_gain: f32,
    #[serde(default)]
    pub stats_invert: bool,
    #[serde(default = "d_slit_mode")]
    pub slit_mode: dither_core::dither::tape::SlitMode,
    #[serde(default = "d_slit_depth")]
    pub slit_depth: u32,
    #[serde(default = "d_slit_block")]
    pub slit_block: u32,
    #[serde(default = "d_true")]
    pub slit_smooth: bool,
    #[serde(default = "d_vhs_bleed")]
    pub vhs_bleed: f32,
    #[serde(default = "d_vhs_mid")]
    pub vhs_tracking: f32,
    #[serde(default = "d_vhs_mid")]
    pub vhs_noise: f32,
    #[serde(default = "d_half")]
    pub vhs_wobble: f32,
    #[serde(default = "d_vhs_mid")]
    pub vhs_fade: f32,
    #[serde(default = "d_one")]
    pub vhs_seed: u32,
    #[serde(default)]
    pub pattern_equalize: bool,
    /// Group node: the collapsed sub-graph, name and knob values.
    #[serde(default)]
    pub group_project: Option<Box<ProjectFile>>,
    #[serde(default)]
    pub group_name: String,
    #[serde(default = "d_knobs")]
    pub group_knobs: [f32; 4],
    #[serde(default)]
    pub knob_index: u8,
    #[serde(default = "d_half")]
    pub knob_value: f32,
    /// Parameter drivers ("animate any setting").
    #[serde(default)]
    pub drivers: Vec<ParamDriver>,
    #[serde(default)]
    pub picker_source_b: bool,
    #[serde(default)]
    pub picker_relative: bool,
    #[serde(default)]
    pub picker_frame: i32,
    #[serde(default)]
    pub video_trim_start: f32,
    #[serde(default)]
    pub video_trim_end: f32,
    #[serde(default = "d_mask_shape")]
    pub mask_shape: dither_core::dither::crossmod::MaskShape,
    #[serde(default = "d_half")]
    pub mask_cx: f32,
    #[serde(default = "d_half")]
    pub mask_cy: f32,
    #[serde(default = "d_mask_size")]
    pub mask_w: f32,
    #[serde(default = "d_mask_size")]
    pub mask_h: f32,
    #[serde(default)]
    pub mask_angle: f32,
    #[serde(default = "d_mask_feather")]
    pub mask_feather: f32,
    #[serde(default)]
    pub shape_invert: bool,
    #[serde(default)]
    pub paint_strokes: Vec<[f32; 4]>,
    #[serde(default = "d_mask_feather")]
    pub paint_soft: f32,
    #[serde(default = "d_brush")]
    pub paint_brush: f32,
    #[serde(default)]
    pub paint_invert: bool,
    #[serde(default = "d_script_r")]
    pub script_r: String,
    #[serde(default = "d_script_g")]
    pub script_g: String,
    #[serde(default = "d_script_b")]
    pub script_b: String,
    #[serde(default = "d_live_device")]
    pub live_device: String,
    #[serde(default = "d_live_w")]
    pub live_w: u32,
    #[serde(default = "d_live_h")]
    pub live_h: u32,
    #[serde(default = "d_live_fps")]
    pub live_fps: u32,
    #[serde(default)]
    pub ctrl_key: String,
    #[serde(default = "d_jitter_band")]
    pub jitter_band: u32,
    #[serde(default = "d_jitter_amount")]
    pub jitter_amount: f32,
    #[serde(default = "d_vhs_mid")]
    pub jitter_flicker: f32,
    #[serde(default = "d_one")]
    pub jitter_hold: u32,
    #[serde(default = "d_one")]
    pub jitter_seed: u32,
    #[serde(default)]
    pub fx: [f32; 8],
    #[serde(default)]
    pub fx_text: String,
    #[serde(default)]
    pub pal_colors: Vec<[f32; 4]>,
    #[serde(default)]
    pub pal_locks: Vec<bool>,
    #[serde(default = "d_pal_count")]
    pub pal_count: u32,
    #[serde(default = "d_pal_bits")]
    pub pal_bits: u32,
    #[serde(default)]
    pub pal_live: bool,
    #[serde(default)]
    pub rand_locks: Vec<String>,
    #[serde(default)]
    pub collapsed: bool,
    #[serde(default)]
    pub temporal_pattern: u32,
    #[serde(default = "d_noise_kind")]
    pub noise_kind: dither_core::dither::effects::NoiseKind,
    #[serde(default = "d_noise_scale")]
    pub noise_scale: u32,
    #[serde(default = "d_noise_octaves")]
    pub noise_octaves: u32,
    #[serde(default = "d_one")]
    pub noise_gen_seed: u32,
    #[serde(default = "d_one_f")]
    pub noise_speed: f32,
    #[serde(default = "d_ramp_stops")]
    pub ramp_stops: Vec<(f32, [f32; 4])>,
    #[serde(default)]
    pub lut_path: Option<PathBuf>,
    #[serde(default = "d_one_f")]
    pub lut_mix: f32,
    #[serde(default)]
    pub audio_path: Option<PathBuf>,
    #[serde(default = "d_audio_band")]
    pub audio_band: dither_core::dither::audio::AudioBand,
    #[serde(default = "d_one_f")]
    pub audio_gain: f32,
    #[serde(default = "d_audio_smooth")]
    pub audio_smooth: f32,
    #[serde(default)]
    pub audio_floor: f32,
    #[serde(default = "d_true")]
    pub audio_for_export: bool,
}

fn d_audio_band() -> dither_core::dither::audio::AudioBand {
    dither_core::dither::audio::AudioBand::Level
}
fn d_audio_smooth() -> f32 {
    0.2
}

fn d_noise_kind() -> dither_core::dither::effects::NoiseKind {
    dither_core::dither::effects::NoiseKind::Perlin
}
fn d_noise_scale() -> u32 {
    48
}
fn d_noise_octaves() -> u32 {
    4
}
fn d_ramp_stops() -> Vec<(f32, [f32; 4])> {
    vec![
        (0.0, [0.0, 0.0, 0.0, 1.0]),
        (0.55, [0.85, 0.15, 0.6, 1.0]),
        (1.0, [0.6, 1.0, 1.0, 1.0]),
    ]
}

fn d_tone_channel() -> dither_core::dither::effects::ToneChannel {
    dither_core::dither::effects::ToneChannel::Rgb
}
fn d_halftone_shape() -> dither_core::dither::effects::HalftoneShape {
    dither_core::dither::effects::HalftoneShape::Dot
}
fn d_half() -> f32 {
    0.5
}
fn d_true() -> bool {
    true
}
fn d_twirl_strength() -> f32 {
    120.0
}
fn d_twirl_radius() -> f32 {
    0.8
}
fn d_temporal_scale() -> u32 {
    24
}
fn d_feedback_decay() -> f32 {
    0.85
}
fn d_mosh_block() -> u32 {
    16
}
fn d_mosh_search() -> u32 {
    8
}
fn d_modmix_mode() -> dither_core::dither::crossmod::MixMode {
    dither_core::dither::crossmod::MixMode::Normal
}
fn d_sig_op() -> dither_core::dither::crossmod::SignalOp {
    dither_core::dither::crossmod::SignalOp::Ring
}
fn d_sig_freq() -> f32 {
    4.0
}
fn d_xfer_mode() -> dither_core::dither::crossmod::TransferMode {
    dither_core::dither::crossmod::TransferMode::ColorStats
}
/// One animated setting: `field` (a numeric setting name) sweeps from
/// `min` to `max` as the modulation node with uid `source_uid` goes 0..1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParamDriver {
    pub field: String,
    pub source_uid: u64,
    pub min: f32,
    pub max: f32,
    /// Keyframes (timeline position 0..1, value). When present they drive
    /// the setting instead of `source_uid`.
    #[serde(default)]
    pub keys: Vec<(f32, f32)>,
    /// Easing between keyframes: 0 linear, 1 ease in, 2 ease out,
    /// 3 ease in-out, 4 hold (step).
    #[serde(default)]
    pub ease: u8,
    /// A formula instead of a source node, e.g. `sin(t*6.28)*0.5+0.5`
    /// (t = 0..1 through the timeline, x = seconds, y = frame). Its 0..1
    /// result is mapped from `min` to `max` like a source.
    #[serde(default)]
    pub expr: String,
    /// Response curve applied to the 0..1 source value (1 = straight;
    /// above 1 eases in, below 1 eases out).
    #[serde(default = "d_one_f")]
    pub curve: f32,
}

fn d_mask_shape() -> dither_core::dither::crossmod::MaskShape {
    dither_core::dither::crossmod::MaskShape::Ellipse
}
fn d_mask_size() -> f32 {
    0.6
}
fn d_mask_feather() -> f32 {
    0.1
}
fn d_brush() -> f32 {
    0.04
}
fn d_script_r() -> String {
    "r".to_owned()
}
fn d_script_g() -> String {
    "g".to_owned()
}
fn d_script_b() -> String {
    "b".to_owned()
}
fn d_live_device() -> String {
    "0".to_owned()
}
fn d_live_w() -> u32 {
    960
}
fn d_live_h() -> u32 {
    540
}
fn d_live_fps() -> u32 {
    30
}
fn d_jitter_band() -> u32 {
    8
}
fn d_jitter_amount() -> f32 {
    6.0
}
fn d_line_noise_length() -> f32 {
    60.0
}
fn d_line_noise_speed() -> f32 {
    6.0
}
fn d_line_noise_spike() -> f32 {
    0.6
}
fn d_pal_count() -> u32 {
    8
}
fn d_pal_bits() -> u32 {
    8
}
fn d_knobs() -> [f32; 4] {
    [0.5; 4]
}
fn d_xfer_radius() -> u32 {
    4
}
fn d_lfo_shape() -> dither_core::dither::signals::LfoShape {
    dither_core::dither::signals::LfoShape::Sine
}
fn d_beat_gap() -> f32 {
    0.15
}
fn d_bpm() -> f32 {
    120.0
}
fn d_beat_attack() -> f32 {
    0.01
}
fn d_beat_decay() -> f32 {
    0.25
}
fn d_stats_kind() -> dither_core::dither::signals::StatKind {
    dither_core::dither::signals::StatKind::Brightness
}
fn d_slit_mode() -> dither_core::dither::tape::SlitMode {
    dither_core::dither::tape::SlitMode::Down
}
fn d_slit_depth() -> u32 {
    30
}
fn d_slit_block() -> u32 {
    32
}
fn d_vhs_bleed() -> f32 {
    4.0
}
fn d_vhs_mid() -> f32 {
    0.3
}
fn d_feedback_mode() -> dither_core::dither::effects::FeedbackMode {
    dither_core::dither::effects::FeedbackMode::Lighten
}

fn d_flow_length() -> f32 {
    8.0
}
fn d_ascii_cell() -> u32 {
    8
}
fn d_jpeg_quality() -> f32 {
    0.3
}
fn d_two() -> u32 {
    2
}
fn d_line_spacing() -> u32 {
    10
}
fn d_line_amount() -> f32 {
    40.0
}

fn default_curve_points() -> Vec<(f32, f32)> {
    vec![(0.0, 0.0), (1.0, 1.0)]
}
fn d_contour_bands() -> u32 {
    6
}
fn d_one() -> u32 {
    1
}
fn d_six() -> u32 {
    6
}
fn d_45() -> f32 {
    45.0
}
fn d_two_f() -> f32 {
    2.0
}
fn d_one_f() -> f32 {
    1.0
}
fn d_bloom_threshold() -> f32 {
    0.7
}
fn d_channel_kind() -> dither_core::dither::effects::ChannelKind {
    dither_core::dither::effects::ChannelKind::Luma
}
fn d_join_mode() -> dither_core::dither::effects::JoinMode {
    dither_core::dither::effects::JoinMode::Rgb
}
fn d_palette_preset() -> dither_core::dither::palette::PalettePreset {
    dither_core::dither::palette::PalettePreset::GameBoy
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProjectConnection {
    pub from_node: usize,
    pub from_port: String,
    pub to_node: usize,
    pub to_port: String,
}
