//! Phase 3: a visual node editor screen, built on `egui_node_editor` and
//! backed by the headless `dither-graph` engine.
//!
//! Division of labor: `egui_node_editor`'s `Graph` owns the *visual*
//! representation (node positions, wires, the finder UI, per-node
//! widgets like "Load Image" buttons and kernel dropdowns). It knows
//! nothing about dithering. `dither_graph::Graph` (aliased `dgraph`
//! below) owns *evaluation* -- topological order, dirty-flag caching,
//! the actual pixel math. `reevaluate()` is the bridge: it walks the
//! editor's graph and rebuilds an equivalent `dgraph::Graph` from
//! scratch, then evaluates whichever node the user picked as the
//! active output.
//!
//! Rebuilding the whole engine graph on every edit (rather than
//! incrementally patching it) is a deliberate simplification -- these
//! graphs are small, so it's cheap, and it sidesteps a much harder
//! problem (keeping two graph representations incrementally in sync)
//! for a real one (dither-graph's own dirty-flag caching still avoids
//! re-running unrelated node computations within a single evaluate()
//! call, since node identity is preserved by the id_map).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use dither_core::dither::composite::CompositeMode;
use dither_core::dither::error_diffusion;
use dither_core::dither::filters::FlipRotateMode;
use dither_core::{Buffer, Preset};
use dither_graph as dgraph;
use egui_node_editor as ene;
use serde::{Deserialize, Serialize};

use crate::project::{FrameBox, ParamDriver, ProjectConnection, ProjectFile, ProjectNode};
// `NodeTemplateTrait` provides `node_graph_label`/`user_data`/`build_node`,
// which `add_node_from_template` below calls directly on an
// `EditorNodeTemplate` value (outside of any context where the trait is
// already in scope via `ene::` qualification) -- needs an explicit import.
use egui_node_editor::NodeTemplateTrait;

mod extras;
mod help;
mod shell;

pub use shell::AppAction;

// ---------------------------------------------------------------------
// Data types carried on wires (mirrors dither_graph::Value, minus the
// variants Phase 3's UI doesn't expose yet -- Scalar/Color/Palette).
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EditorDataType {
    Image,
    Pattern,
    Color,
    Scalar,
    Palette,
    /// A raw per-pixel `[0, 1]` value field -- what `Sensor` outputs
    /// and what a warp/overlay's `modulation` input expects. See
    /// `dither_graph::Value::Modulation`.
    Modulation,
    /// A black/white image used as a mask (white = full effect). Carried
    /// as an image in the engine; its own wire type keeps masks going
    /// only where masks belong. Make one from any image with Luma Mask.
    Mask,
}

impl EditorDataType {
    pub const ALL: [EditorDataType; 7] = [
        EditorDataType::Image,
        EditorDataType::Pattern,
        EditorDataType::Color,
        EditorDataType::Scalar,
        EditorDataType::Palette,
        EditorDataType::Modulation,
        EditorDataType::Mask,
    ];

    fn label(&self) -> &'static str {
        match self {
            EditorDataType::Image => "Image",
            EditorDataType::Pattern => "Pattern",
            EditorDataType::Color => "Color",
            EditorDataType::Scalar => "Scalar",
            EditorDataType::Palette => "Palette",
            EditorDataType::Modulation => "Modulation",
            EditorDataType::Mask => "Mask",
        }
    }

    /// The default constant-value placeholder for a freshly (re)typed
    /// port of this type -- every port in this editor is connection-
    /// only (see `EditorValueType`'s doc comment), so this is never
    /// actually shown, just required by `add_input_param`'s signature.
    fn default_value(&self) -> EditorValueType {
        match self {
            EditorDataType::Image => EditorValueType::Image,
            EditorDataType::Pattern => EditorValueType::Pattern,
            EditorDataType::Color => EditorValueType::Color,
            EditorDataType::Scalar => EditorValueType::Scalar,
            EditorDataType::Palette => EditorValueType::Palette,
            EditorDataType::Modulation => EditorValueType::Modulation,
            EditorDataType::Mask => EditorValueType::Image,
        }
    }
}

/// Per-frame UI state handed to node widgets. `selected` mirrors the
/// editor's current selection so `bottom_ui` can show the solo
/// "Preview" button only on selected nodes.
#[derive(Default)]
pub struct EditorUserState {
    pub selected: Vec<ene::NodeId>,
    /// Modulation-source nodes (uid, label) for the parameter-driver picker.
    pub mod_sources: Vec<(u64, String)>,
    /// Timeline position (0..1) for keyframing.
    pub time: f32,
    /// Latest controller values (key -> 0..1) for Controller node readouts.
    pub ctrl_values: HashMap<String, f32>,
    /// Status of the MIDI/OSC listener.
    pub ctrl_info: String,
    /// Live capture devices (index, name).
    pub live_devices: Vec<(String, String)>,
    /// File name of the loaded video, for the Video Frame In node.
    pub video_name: Option<String>,
    /// Current UI theme (for node title colours).
    pub theme: u8,
    /// Per-node output thumbnails and "what's flowing out" text.
    pub node_thumbs: HashMap<ene::NodeId, (egui::TextureId, egui::Vec2)>,
    pub node_info: HashMap<ene::NodeId, String>,
    /// Live capture status per capture key (see `live_key`).
    pub live_status: HashMap<String, (bool, String)>,
}

impl ene::DataTypeTrait<EditorUserState> for EditorDataType {
    fn data_type_color(&self, _user_state: &mut EditorUserState) -> egui::Color32 {
        match self {
            EditorDataType::Image => egui::Color32::from_rgb(110, 170, 255),
            EditorDataType::Pattern => egui::Color32::from_rgb(255, 170, 90),
            EditorDataType::Color => egui::Color32::from_rgb(230, 110, 200),
            EditorDataType::Scalar => egui::Color32::from_rgb(140, 220, 120),
            EditorDataType::Palette => egui::Color32::from_rgb(230, 200, 60),
            EditorDataType::Modulation => egui::Color32::from_rgb(180, 130, 255),
            EditorDataType::Mask => egui::Color32::from_gray(225),
        }
    }

    fn name(&self) -> Cow<'_, str> {
        match self {
            EditorDataType::Image => Cow::Borrowed("Image"),
            EditorDataType::Pattern => Cow::Borrowed("Pattern"),
            EditorDataType::Color => Cow::Borrowed("Color"),
            EditorDataType::Scalar => Cow::Borrowed("Scalar"),
            EditorDataType::Palette => Cow::Borrowed("Palette"),
            EditorDataType::Modulation => Cow::Borrowed("Modulation"),
            EditorDataType::Mask => Cow::Borrowed("Mask"),
        }
    }
}

/// Placeholder value shown on unconnected ports. None of `Image`,
/// `Pattern`, or `Color` have a sensible "type in a constant" widget
/// here, so every port in this editor is connection-only (see
/// `InputParamKind::ConnectionOnly` throughout `build_node` below) and
/// this just renders a label -- constant values for things like Duotone's
/// colors are node parameters edited in `bottom_ui` instead (see
/// `EditorNodeData`), not per-port constants.
#[derive(Clone, Debug, Default)]
pub enum EditorValueType {
    #[default]
    Image,
    Pattern,
    Color,
    Scalar,
    Palette,
    Modulation,
}

impl ene::WidgetValueTrait for EditorValueType {
    type Response = EditorResponse;
    type UserState = EditorUserState;
    type NodeData = EditorNodeData;

    fn value_widget(
        &mut self,
        param_name: &str,
        _node_id: ene::NodeId,
        ui: &mut egui::Ui,
        _user_state: &mut EditorUserState,
        _node_data: &EditorNodeData,
    ) -> Vec<EditorResponse> {
        ui.label(format!("{param_name} (not connected)"));
        Vec::new()
    }
}

// ---------------------------------------------------------------------
// Error-diffusion kernel choice, exposed as a dropdown on ErrorDiffusion
// nodes rather than as a wire -- see the planning doc's node design:
// the kernel is "editable data", but v1's editor offers a curated set
// of named kernels rather than a full matrix editor widget.
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelChoice {
    FloydSteinberg,
    Atkinson,
    JarvisJudiceNinke,
    Stucki,
    Sierra,
    Burkes,
    SierraTwoRow,
    SierraLite,
    StevensonArce,
    FalseFloydSteinberg,
    Fan,
    ShiauFan,
    ShiauFan2,
    AtkinsonWide,
    Horizontal1D,
    Vertical1D,
}

impl KernelChoice {
    pub const ALL: [KernelChoice; 16] = [
        KernelChoice::FloydSteinberg,
        KernelChoice::Atkinson,
        KernelChoice::JarvisJudiceNinke,
        KernelChoice::Stucki,
        KernelChoice::Sierra,
        KernelChoice::Burkes,
        KernelChoice::SierraTwoRow,
        KernelChoice::SierraLite,
        KernelChoice::StevensonArce,
        KernelChoice::FalseFloydSteinberg,
        KernelChoice::Fan,
        KernelChoice::ShiauFan,
        KernelChoice::ShiauFan2,
        KernelChoice::AtkinsonWide,
        KernelChoice::Horizontal1D,
        KernelChoice::Vertical1D,
    ];

    fn label(&self) -> &'static str {
        match self {
            KernelChoice::FloydSteinberg => "Floyd-Steinberg",
            KernelChoice::Atkinson => "Atkinson",
            KernelChoice::JarvisJudiceNinke => "Jarvis-Judice-Ninke",
            KernelChoice::Stucki => "Stucki",
            KernelChoice::Sierra => "Sierra",
            KernelChoice::Burkes => "Burkes",
            KernelChoice::SierraTwoRow => "Sierra Two-Row",
            KernelChoice::SierraLite => "Sierra Lite",
            KernelChoice::StevensonArce => "Stevenson-Arce",
            KernelChoice::FalseFloydSteinberg => "False Floyd-Steinberg",
            KernelChoice::Fan => "Fan",
            KernelChoice::ShiauFan => "Shiau-Fan",
            KernelChoice::ShiauFan2 => "Shiau-Fan 2",
            KernelChoice::AtkinsonWide => "Atkinson Wide",
            KernelChoice::Horizontal1D => "1D horizontal (streaks)",
            KernelChoice::Vertical1D => "1D vertical (streaks)",
        }
    }

    fn kernel(&self) -> error_diffusion::Kernel {
        match self {
            KernelChoice::FloydSteinberg => error_diffusion::FLOYD_STEINBERG,
            KernelChoice::Atkinson => error_diffusion::ATKINSON,
            KernelChoice::JarvisJudiceNinke => error_diffusion::JARVIS_JUDICE_NINKE,
            KernelChoice::Stucki => error_diffusion::STUCKI,
            KernelChoice::Sierra => error_diffusion::SIERRA,
            KernelChoice::Burkes => error_diffusion::BURKES,
            KernelChoice::SierraTwoRow => error_diffusion::SIERRA_TWO_ROW,
            KernelChoice::SierraLite => error_diffusion::SIERRA_LITE,
            KernelChoice::StevensonArce => error_diffusion::STEVENSON_ARCE,
            KernelChoice::FalseFloydSteinberg => error_diffusion::FALSE_FLOYD_STEINBERG,
            KernelChoice::Fan => error_diffusion::FAN,
            KernelChoice::ShiauFan => error_diffusion::SHIAU_FAN,
            KernelChoice::ShiauFan2 => error_diffusion::SHIAU_FAN_2,
            KernelChoice::AtkinsonWide => error_diffusion::ATKINSON_WIDE,
            KernelChoice::Horizontal1D => error_diffusion::HORIZONTAL_1D,
            KernelChoice::Vertical1D => error_diffusion::VERTICAL_1D,
        }
    }
}

// ---------------------------------------------------------------------
// Node templates (what shows up in the right-click "add node" finder)
// and per-node data (what's stored on each placed node instance).
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EditorNodeTemplate {
    ImageInput,
    Grayscale,
    BayerPattern,
    OrderedDither,
    ErrorDiffusion,
    RandomThreshold,
    ModulatedDiffuse,
    Invert,
    Downscale,
    UpscaleNearest,
    Blend,
    Quantize,
    ClusteredDotPattern,
    MathExpr,
    SolidColor,
    SampleColor,
    Duotone,
    ChannelShift,
    PixelSort,
    BlockDisplace,
    NoiseOverlay,
    ImageOutput,
    Split,
    Composite,
    Blur,
    Sharpen,
    EdgeDetect,
    BrightnessContrast,
    Gamma,
    HsvAdjust,
    Vignette,
    FlipRotate,
    Checkerboard,
    Gradient,
    StripesPattern,
    PatternExpr,
    PatternWarp,
    DomainWarp,
    Scanlines,
    PatternPreview,
    ImageToPattern,
    Number,
    ColorToScalar,
    ScalarToColor,
    DisplaceImage,
    DisplacePattern,
    ColorDither,
    PaletteExtract,
    PaletteFromRegion,
    PaletteQuantize,
    PaletteDither,
    BlueNoisePattern,
    HueRotate,
    ColorBalance,
    Mosaic,
    Kuwahara,
    PinchBulge,
    Ripple,
    Sensor,
    SensorAdjust,
    Monitor,
    Field,
    ModMath,
    Curve,
    VideoFrameIn,
    VideoFrameOut,
    VideoFrameInB,
    ContourLines,
    Halftone,
    ChromaticAberration,
    Bloom,
    ExtractChannel,
    CombineChannels,
    BuiltinPalette,
    CmykHalftone,
    RiemersmaDither,
    FlowField,
    AsciiDither,
    GradientMap,
    JpegGlitch,
    LineContour,
    Switch,
    ToneCurve,
    PolarCoords,
    Kaleidoscope,
    Twirl,
    TemporalNoise,
    Feedback,
    Noise,
    ColorRamp,
    ApplyLut,
    AudioReactive,
    PerspectiveSkew,
    SliceGlitch,
    BitCrush,
    VoronoiCells,
    Crop,
    Tile,
    Levels,
    ThresholdHard,
    Emboss,
    Convert,
    Bars,
    ColorGrid,
    Mask,
    Datamosh,
    DatamoshTransition,
    MotionSmear,
    DatamoshBloom,
    MotionTransfer,
    ModMix,
    SignalMod,
    Transfer,
    Lfo,
    BeatPulse,
    ImageStats,
    TimeDisplace,
    Vhs,
    Group,
    GroupInputA,
    GroupInputB,
    GroupOutput,
    GroupKnob,
    VideoFramePicker,
    ShapeMask,
    PaintMask,
    PixelScript,
    LiveInput,
    Controller,
    ScanJitter,
    LineTaper,
    ParticleScatter,
    EdgeTraceLines,
    ChromaticLineSplit,
    Afterglow,
    DepthFromImage,
    SubjectIsolation,
    GlowStreaks,
    TextOverlay,
    HalftoneLines,
    DitherLab,
    PaletteEditor,
    ReactionDiffusion,
    CellularAutomata,
    ParticleFlow,
    CoherentDiffusion,
    MaskMerge,
    KeyMask,
    MaskMath,
    LumaMask,
    ChromaSubsample,
    DctCrush,
    WaveletCrush,
    StreamDamage,
    BitRot,
    Interlace,
    Aliasing,
    CodecRoundtrip,
    Stipple,
    DepthFromMotion,
    CustomKernel,
    ThresholdMap,
    Shader,
    ScopeLines,
    RerouteImage,
    RerouteMask,
    RerouteModulation,
}

impl EditorNodeTemplate {
    pub const ALL: [EditorNodeTemplate; 167] = [
        EditorNodeTemplate::ImageInput,
        EditorNodeTemplate::Grayscale,
        EditorNodeTemplate::BayerPattern,
        EditorNodeTemplate::OrderedDither,
        EditorNodeTemplate::ErrorDiffusion,
        EditorNodeTemplate::RandomThreshold,
        EditorNodeTemplate::ModulatedDiffuse,
        EditorNodeTemplate::Invert,
        EditorNodeTemplate::Downscale,
        EditorNodeTemplate::UpscaleNearest,
        EditorNodeTemplate::Blend,
        EditorNodeTemplate::Quantize,
        EditorNodeTemplate::ClusteredDotPattern,
        EditorNodeTemplate::MathExpr,
        EditorNodeTemplate::SolidColor,
        EditorNodeTemplate::SampleColor,
        EditorNodeTemplate::Duotone,
        EditorNodeTemplate::ChannelShift,
        EditorNodeTemplate::PixelSort,
        EditorNodeTemplate::BlockDisplace,
        EditorNodeTemplate::NoiseOverlay,
        EditorNodeTemplate::ImageOutput,
        EditorNodeTemplate::Split,
        EditorNodeTemplate::Composite,
        EditorNodeTemplate::Blur,
        EditorNodeTemplate::Sharpen,
        EditorNodeTemplate::EdgeDetect,
        EditorNodeTemplate::BrightnessContrast,
        EditorNodeTemplate::Gamma,
        EditorNodeTemplate::HsvAdjust,
        EditorNodeTemplate::Vignette,
        EditorNodeTemplate::FlipRotate,
        EditorNodeTemplate::Checkerboard,
        EditorNodeTemplate::Gradient,
        EditorNodeTemplate::StripesPattern,
        EditorNodeTemplate::PatternExpr,
        EditorNodeTemplate::PatternWarp,
        EditorNodeTemplate::DomainWarp,
        EditorNodeTemplate::Scanlines,
        EditorNodeTemplate::PatternPreview,
        EditorNodeTemplate::ImageToPattern,
        EditorNodeTemplate::Number,
        EditorNodeTemplate::ColorToScalar,
        EditorNodeTemplate::ScalarToColor,
        EditorNodeTemplate::DisplaceImage,
        EditorNodeTemplate::DisplacePattern,
        EditorNodeTemplate::ColorDither,
        EditorNodeTemplate::PaletteExtract,
        EditorNodeTemplate::PaletteFromRegion,
        EditorNodeTemplate::PaletteQuantize,
        EditorNodeTemplate::PaletteDither,
        EditorNodeTemplate::BlueNoisePattern,
        EditorNodeTemplate::HueRotate,
        EditorNodeTemplate::ColorBalance,
        EditorNodeTemplate::Mosaic,
        EditorNodeTemplate::Kuwahara,
        EditorNodeTemplate::PinchBulge,
        EditorNodeTemplate::Ripple,
        EditorNodeTemplate::Sensor,
        EditorNodeTemplate::SensorAdjust,
        EditorNodeTemplate::Monitor,
        EditorNodeTemplate::Field,
        EditorNodeTemplate::ModMath,
        EditorNodeTemplate::Curve,
        EditorNodeTemplate::VideoFrameIn,
        EditorNodeTemplate::VideoFrameOut,
        EditorNodeTemplate::VideoFrameInB,
        EditorNodeTemplate::ContourLines,
        EditorNodeTemplate::Halftone,
        EditorNodeTemplate::ChromaticAberration,
        EditorNodeTemplate::Bloom,
        EditorNodeTemplate::ExtractChannel,
        EditorNodeTemplate::CombineChannels,
        EditorNodeTemplate::BuiltinPalette,
        EditorNodeTemplate::CmykHalftone,
        EditorNodeTemplate::RiemersmaDither,
        EditorNodeTemplate::FlowField,
        EditorNodeTemplate::AsciiDither,
        EditorNodeTemplate::GradientMap,
        EditorNodeTemplate::JpegGlitch,
        EditorNodeTemplate::LineContour,
        EditorNodeTemplate::Switch,
        EditorNodeTemplate::ToneCurve,
        EditorNodeTemplate::PolarCoords,
        EditorNodeTemplate::Kaleidoscope,
        EditorNodeTemplate::Twirl,
        EditorNodeTemplate::TemporalNoise,
        EditorNodeTemplate::Feedback,
        EditorNodeTemplate::Noise,
        EditorNodeTemplate::ColorRamp,
        EditorNodeTemplate::ApplyLut,
        EditorNodeTemplate::AudioReactive,
        EditorNodeTemplate::PerspectiveSkew,
        EditorNodeTemplate::SliceGlitch,
        EditorNodeTemplate::BitCrush,
        EditorNodeTemplate::VoronoiCells,
        EditorNodeTemplate::Crop,
        EditorNodeTemplate::Tile,
        EditorNodeTemplate::Levels,
        EditorNodeTemplate::ThresholdHard,
        EditorNodeTemplate::Emboss,
        EditorNodeTemplate::Convert,
        EditorNodeTemplate::Bars,
        EditorNodeTemplate::ColorGrid,
        EditorNodeTemplate::Mask,
        EditorNodeTemplate::Datamosh,
        EditorNodeTemplate::DatamoshTransition,
        EditorNodeTemplate::MotionSmear,
        EditorNodeTemplate::DatamoshBloom,
        EditorNodeTemplate::MotionTransfer,
        EditorNodeTemplate::ModMix,
        EditorNodeTemplate::SignalMod,
        EditorNodeTemplate::Transfer,
        EditorNodeTemplate::Lfo,
        EditorNodeTemplate::BeatPulse,
        EditorNodeTemplate::ImageStats,
        EditorNodeTemplate::TimeDisplace,
        EditorNodeTemplate::Vhs,
        EditorNodeTemplate::Group,
        EditorNodeTemplate::GroupInputA,
        EditorNodeTemplate::GroupInputB,
        EditorNodeTemplate::GroupOutput,
        EditorNodeTemplate::GroupKnob,
        EditorNodeTemplate::VideoFramePicker,
        EditorNodeTemplate::ShapeMask,
        EditorNodeTemplate::PaintMask,
        EditorNodeTemplate::PixelScript,
        EditorNodeTemplate::LiveInput,
        EditorNodeTemplate::Controller,
        EditorNodeTemplate::ScanJitter,
        EditorNodeTemplate::LineTaper,
        EditorNodeTemplate::ParticleScatter,
        EditorNodeTemplate::EdgeTraceLines,
        EditorNodeTemplate::ChromaticLineSplit,
        EditorNodeTemplate::Afterglow,
        EditorNodeTemplate::DepthFromImage,
        EditorNodeTemplate::SubjectIsolation,
        EditorNodeTemplate::GlowStreaks,
        EditorNodeTemplate::TextOverlay,
        EditorNodeTemplate::HalftoneLines,
        EditorNodeTemplate::DitherLab,
        EditorNodeTemplate::PaletteEditor,
        EditorNodeTemplate::ReactionDiffusion,
        EditorNodeTemplate::CellularAutomata,
        EditorNodeTemplate::ParticleFlow,
        EditorNodeTemplate::CoherentDiffusion,
        EditorNodeTemplate::ScopeLines,
        EditorNodeTemplate::MaskMerge,
        EditorNodeTemplate::KeyMask,
        EditorNodeTemplate::MaskMath,
        EditorNodeTemplate::LumaMask,
        EditorNodeTemplate::ChromaSubsample,
        EditorNodeTemplate::DctCrush,
        EditorNodeTemplate::WaveletCrush,
        EditorNodeTemplate::StreamDamage,
        EditorNodeTemplate::BitRot,
        EditorNodeTemplate::Interlace,
        EditorNodeTemplate::Aliasing,
        EditorNodeTemplate::CodecRoundtrip,
        EditorNodeTemplate::Stipple,
        EditorNodeTemplate::DepthFromMotion,
        EditorNodeTemplate::CustomKernel,
        EditorNodeTemplate::ThresholdMap,
        EditorNodeTemplate::Shader,
        EditorNodeTemplate::RerouteImage,
        EditorNodeTemplate::RerouteMask,
        EditorNodeTemplate::RerouteModulation,
    ];

    fn label(&self) -> &'static str {
        match self {
            EditorNodeTemplate::RerouteImage => "Reroute (image)",
            EditorNodeTemplate::RerouteMask => "Reroute (mask)",
            EditorNodeTemplate::RerouteModulation => "Reroute (modulation)",
            EditorNodeTemplate::ImageInput => "Image Input",
            EditorNodeTemplate::Grayscale => "Grayscale",
            EditorNodeTemplate::BayerPattern => "Bayer Pattern",
            EditorNodeTemplate::OrderedDither => "Ordered Dither",
            EditorNodeTemplate::ErrorDiffusion => "Error Diffusion",
            EditorNodeTemplate::RandomThreshold => "Random Threshold",
            EditorNodeTemplate::ModulatedDiffuse => "Modulated Diffuse",
            EditorNodeTemplate::Invert => "Invert",
            EditorNodeTemplate::Downscale => "Downscale",
            EditorNodeTemplate::UpscaleNearest => "Upscale (Nearest)",
            EditorNodeTemplate::Blend => "Blend",
            EditorNodeTemplate::Quantize => "Quantize (N-level)",
            EditorNodeTemplate::ClusteredDotPattern => "Clustered-Dot Pattern",
            EditorNodeTemplate::MathExpr => "Math Expression",
            EditorNodeTemplate::SolidColor => "Solid Color",
            EditorNodeTemplate::SampleColor => "Sample Color",
            EditorNodeTemplate::Duotone => "Duotone",
            EditorNodeTemplate::ColorGrid => "Color Grid",
            EditorNodeTemplate::Mask => "Mask",
            EditorNodeTemplate::ChannelShift => "Channel Shift",
            EditorNodeTemplate::PixelSort => "Pixel Sort",
            EditorNodeTemplate::BlockDisplace => "Block Displace",
            EditorNodeTemplate::NoiseOverlay => "Noise Overlay",
            EditorNodeTemplate::ImageOutput => "Image Output",
            EditorNodeTemplate::Split => "Split",
            EditorNodeTemplate::Composite => "Composite",
            EditorNodeTemplate::Blur => "Blur",
            EditorNodeTemplate::Sharpen => "Sharpen",
            EditorNodeTemplate::EdgeDetect => "Edge Detect",
            EditorNodeTemplate::BrightnessContrast => "Brightness / Contrast",
            EditorNodeTemplate::Gamma => "Gamma",
            EditorNodeTemplate::HsvAdjust => "Hue / Saturation / Value",
            EditorNodeTemplate::Vignette => "Vignette",
            EditorNodeTemplate::FlipRotate => "Flip / Rotate",
            EditorNodeTemplate::Checkerboard => "Checkerboard",
            EditorNodeTemplate::Gradient => "Gradient",
            EditorNodeTemplate::Bars => "Bars",
            EditorNodeTemplate::StripesPattern => "Stripes Pattern",
            EditorNodeTemplate::PatternExpr => "Pattern Expression",
            EditorNodeTemplate::PatternWarp => "Pattern Warp",
            EditorNodeTemplate::DomainWarp => "Domain Warp",
            EditorNodeTemplate::Scanlines => "Scanlines",
            EditorNodeTemplate::PatternPreview => "Pattern Preview",
            EditorNodeTemplate::ImageToPattern => "Image To Pattern",
            EditorNodeTemplate::Number => "Number",
            EditorNodeTemplate::ColorToScalar => "Color To Scalar",
            EditorNodeTemplate::ScalarToColor => "Scalar To Color",
            EditorNodeTemplate::DisplaceImage => "Displace Image",
            EditorNodeTemplate::DisplacePattern => "Displace Pattern",
            EditorNodeTemplate::ColorDither => "Color Dither",
            EditorNodeTemplate::PaletteExtract => "Palette Extract",
            EditorNodeTemplate::PaletteFromRegion => "Palette From Region",
            EditorNodeTemplate::PaletteQuantize => "Palette Quantize",
            EditorNodeTemplate::PaletteDither => "Yliluoma Palette Dither",
            EditorNodeTemplate::BlueNoisePattern => "Blue Noise Pattern",
            EditorNodeTemplate::HueRotate => "Hue Rotate",
            EditorNodeTemplate::ColorBalance => "Color Balance",
            EditorNodeTemplate::Mosaic => "Mosaic / Cell Average",
            EditorNodeTemplate::Kuwahara => "Kuwahara Filter",
            EditorNodeTemplate::PinchBulge => "Pinch / Bulge",
            EditorNodeTemplate::Ripple => "Ripple",
            EditorNodeTemplate::Sensor => "Sensor",
            EditorNodeTemplate::SensorAdjust => "Sensor Adjust",
            EditorNodeTemplate::Monitor => "Monitor",
            EditorNodeTemplate::Field => "Field",
            EditorNodeTemplate::ModMath => "Mod Math",
            EditorNodeTemplate::Curve => "Curve",
            EditorNodeTemplate::VideoFrameIn => "Video Frame In",
            EditorNodeTemplate::VideoFrameOut => "Video Frame Out",
            EditorNodeTemplate::VideoFrameInB => "Video Frame In B",
            EditorNodeTemplate::ContourLines => "Contour Lines",
            EditorNodeTemplate::Halftone => "Halftone",
            EditorNodeTemplate::ChromaticAberration => "Chromatic Aberration",
            EditorNodeTemplate::Bloom => "Bloom",
            EditorNodeTemplate::ExtractChannel => "Extract Channel",
            EditorNodeTemplate::CombineChannels => "Combine Channels",
            EditorNodeTemplate::BuiltinPalette => "Built-in Palette",
            EditorNodeTemplate::CmykHalftone => "CMYK Halftone",
            EditorNodeTemplate::RiemersmaDither => "Riemersma Dither",
            EditorNodeTemplate::FlowField => "Flow Field",
            EditorNodeTemplate::AsciiDither => "ASCII Dither",
            EditorNodeTemplate::GradientMap => "Gradient Map",
            EditorNodeTemplate::JpegGlitch => "JPEG Glitch",
            EditorNodeTemplate::LineContour => "Line Contour",
            EditorNodeTemplate::Switch => "Switch (A/B)",
            EditorNodeTemplate::ToneCurve => "Tone Curve",
            EditorNodeTemplate::PolarCoords => "Polar Coordinates",
            EditorNodeTemplate::Kaleidoscope => "Kaleidoscope",
            EditorNodeTemplate::Twirl => "Twirl",
            EditorNodeTemplate::TemporalNoise => "Temporal Noise",
            EditorNodeTemplate::Feedback => "Feedback / Echo",
            EditorNodeTemplate::Noise => "Noise",
            EditorNodeTemplate::ColorRamp => "Color Ramp",
            EditorNodeTemplate::ApplyLut => "Apply LUT",
            EditorNodeTemplate::AudioReactive => "Audio Reactive",
            EditorNodeTemplate::PerspectiveSkew => "Perspective Skew",
            EditorNodeTemplate::SliceGlitch => "Slice Glitch",
            EditorNodeTemplate::BitCrush => "Bit Crush",
            EditorNodeTemplate::VoronoiCells => "Voronoi Cells",
            EditorNodeTemplate::Crop => "Crop",
            EditorNodeTemplate::Tile => "Tile",
            EditorNodeTemplate::Levels => "Levels",
            EditorNodeTemplate::ThresholdHard => "Threshold (Hard)",
            EditorNodeTemplate::Emboss => "Emboss",
            EditorNodeTemplate::Datamosh => "Datamosh",
            EditorNodeTemplate::DatamoshTransition => "Datamosh Transition",
            EditorNodeTemplate::MotionSmear => "Motion Smear",
            EditorNodeTemplate::DatamoshBloom => "Datamosh Bloom",
            EditorNodeTemplate::MotionTransfer => "Motion Transfer (Mosh A by B)",
            EditorNodeTemplate::ModMix => "Modulated Mix",
            EditorNodeTemplate::SignalMod => "Signal Mod (A x B)",
            EditorNodeTemplate::Transfer => "Transfer (B onto A)",
            EditorNodeTemplate::Lfo => "LFO",
            EditorNodeTemplate::BeatPulse => "Beat Pulse",
            EditorNodeTemplate::ImageStats => "Image Stats",
            EditorNodeTemplate::TimeDisplace => "Time Displace (Slit-scan)",
            EditorNodeTemplate::Vhs => "VHS / Tape",
            EditorNodeTemplate::Group => "Group",
            EditorNodeTemplate::GroupInputA => "Group Input A",
            EditorNodeTemplate::GroupInputB => "Group Input B",
            EditorNodeTemplate::GroupOutput => "Group Output",
            EditorNodeTemplate::GroupKnob => "Group Knob",
            EditorNodeTemplate::VideoFramePicker => "Video Frame Picker",
            EditorNodeTemplate::ShapeMask => "Shape Mask",
            EditorNodeTemplate::PaintMask => "Paint Mask",
            EditorNodeTemplate::PixelScript => "Pixel Script",
            EditorNodeTemplate::LiveInput => "Live Camera / Screen",
            EditorNodeTemplate::Controller => "Controller (MIDI / OSC)",
            EditorNodeTemplate::ScanJitter => "Scan Jitter",
            EditorNodeTemplate::LineTaper => "Line Taper / Fade",
            EditorNodeTemplate::ParticleScatter => "Particle Scatter",
            EditorNodeTemplate::EdgeTraceLines => "Edge Trace Lines",
            EditorNodeTemplate::ChromaticLineSplit => "Chromatic Line Split",
            EditorNodeTemplate::Afterglow => "Afterglow (Phosphor)",
            EditorNodeTemplate::DepthFromImage => "Depth from Image",
            EditorNodeTemplate::SubjectIsolation => "Subject Isolation",
            EditorNodeTemplate::GlowStreaks => "Glow Streaks",
            EditorNodeTemplate::TextOverlay => "Text / HUD",
            EditorNodeTemplate::HalftoneLines => "Halftone Lines (Engraving)",
            EditorNodeTemplate::DitherLab => "Dither Lab",
            EditorNodeTemplate::PaletteEditor => "Palette Editor",
            EditorNodeTemplate::ReactionDiffusion => "Reaction-Diffusion",
            EditorNodeTemplate::CellularAutomata => "Cellular Automata",
            EditorNodeTemplate::ParticleFlow => "Particle Flow",
            EditorNodeTemplate::CoherentDiffusion => "Coherent Diffusion",
            EditorNodeTemplate::MaskMerge => "Mask Merge",
            EditorNodeTemplate::KeyMask => "Key Mask (Luma / Colour)",
            EditorNodeTemplate::MaskMath => "Mask Math",
            EditorNodeTemplate::LumaMask => "Luma Mask (from image)",
            EditorNodeTemplate::ChromaSubsample => "Chroma Subsampling",
            EditorNodeTemplate::DctCrush => "DCT Crush (JPEG blocks)",
            EditorNodeTemplate::WaveletCrush => "Wavelet Crush",
            EditorNodeTemplate::StreamDamage => "Stream Damage",
            EditorNodeTemplate::BitRot => "Bit Rot",
            EditorNodeTemplate::Interlace => "Interlace",
            EditorNodeTemplate::Aliasing => "Aliasing / Moiré",
            EditorNodeTemplate::CodecRoundtrip => "Codec Round-trip",
            EditorNodeTemplate::Stipple => "Stipple",
            EditorNodeTemplate::DepthFromMotion => "Depth from Motion",
            EditorNodeTemplate::CustomKernel => "Custom Kernel",
            EditorNodeTemplate::ThresholdMap => "Custom Threshold Map",
            EditorNodeTemplate::Shader => "Shader (WGSL)",
            EditorNodeTemplate::ScopeLines => "Scope Lines",
            EditorNodeTemplate::Convert => "Convert",
        }
    }

    /// One-line description shown in the Node Library panel, so a node's
    /// purpose is visible before it's dragged onto the canvas.
    fn description(&self) -> &'static str {
        match self {
            EditorNodeTemplate::RerouteImage | EditorNodeTemplate::RerouteMask | EditorNodeTemplate::RerouteModulation => {
                "A small pass-through dot for tidying wires: whatever goes in comes out unchanged."
            }
            EditorNodeTemplate::ImageInput => "Loads a source image. Every graph starts here.",
            EditorNodeTemplate::Grayscale => "Desaturates to luminance (Rec. 601 weights).",
            EditorNodeTemplate::BayerPattern => "Generates a tileable Bayer threshold matrix.",
            EditorNodeTemplate::OrderedDither => "Thresholds an image against a Pattern.",
            EditorNodeTemplate::ErrorDiffusion => "Diffuses quantization error via a named kernel.",
            EditorNodeTemplate::RandomThreshold => "Per-pixel white-noise threshold.",
            EditorNodeTemplate::ModulatedDiffuse => "Wavy moire scanlines, warped by luminance.",
            EditorNodeTemplate::Invert => "Flips black and white (RGB only, alpha untouched).",
            EditorNodeTemplate::Downscale => "Shrinks by a factor (box-filter average).",
            EditorNodeTemplate::UpscaleNearest => "Grows by a factor (blocky, no smoothing).",
            EditorNodeTemplate::Blend => "Cross-fades two images by a mix amount.",
            EditorNodeTemplate::Quantize => "Multi-level (grayscale/N-bit) error-diffusion dither.",
            EditorNodeTemplate::ClusteredDotPattern => "Halftone-style growing-dot threshold matrix.",
            EditorNodeTemplate::MathExpr => "Runs a custom formula over each pixel's luminance.",
            EditorNodeTemplate::SolidColor => "A constant color, for tinting/duotone nodes.",
            EditorNodeTemplate::SampleColor => "Extracts a color from an image (average or a point).",
            EditorNodeTemplate::Duotone => "Recolors a black/white mask through two colors.",
            EditorNodeTemplate::ColorGrid => "Samples color area-by-area at a grid interval/radius, then \
                recolors the image with those sampled colors, modulated by the source image's own \
                brightness and blended back in by opacity.",
            EditorNodeTemplate::Mask => "Blends two images using a third mask's brightness as the per-pixel \
                blend amount -- bright mask = second image, dark mask = first. Mask accepts an Image or \
                Pattern.",
            EditorNodeTemplate::ChannelShift => "RGB-split glitch: offsets each color channel.",
            EditorNodeTemplate::PixelSort => "Sorts pixel runs by brightness (glitch look).",
            EditorNodeTemplate::BlockDisplace => "Randomly displaces image blocks (datamosh look).",
            EditorNodeTemplate::NoiseOverlay => "Adds random per-pixel luminance noise.",
            EditorNodeTemplate::ImageOutput => "A graph's exit point. Click a node's \"Preview\" \
                                                  button to make it active.",
            EditorNodeTemplate::Split => "Duplicates one image onto two outputs (organizational only \
                                           -- one output can already feed many inputs).",
            EditorNodeTemplate::Composite => "Combines two images with a paint-program blend mode.",
            EditorNodeTemplate::Blur => "Separable box blur.",
            EditorNodeTemplate::Sharpen => "Unsharp-mask sharpen.",
            EditorNodeTemplate::EdgeDetect => "Sobel edge-magnitude detector (grayscale output).",
            EditorNodeTemplate::BrightnessContrast => "Adjusts brightness and contrast.",
            EditorNodeTemplate::Gamma => "Gamma correction.",
            EditorNodeTemplate::HsvAdjust => "Adjusts hue, saturation, and value.",
            EditorNodeTemplate::Vignette => "Darkens the image toward the corners.",
            EditorNodeTemplate::FlipRotate => "Flips and/or rotates in 90-degree steps.",
            EditorNodeTemplate::Checkerboard => "Generates a checkerboard of two colors. No inputs.",
            EditorNodeTemplate::Gradient => "Generates a linear gradient between two colors. No inputs.",
            EditorNodeTemplate::Bars => "Generates clean solid black/white (or any two colors) bars at exact \
                pixel spacing/thickness/angle, rendered directly at full resolution -- no tiling seams. No \
                inputs.",
            EditorNodeTemplate::StripesPattern => "Generates a line/stripe threshold pattern at an angle.",
            EditorNodeTemplate::PatternExpr => "Generates a custom threshold pattern from a formula.",
            EditorNodeTemplate::PatternWarp => "Deforms a pattern with a sine-wave displacement.",
            EditorNodeTemplate::DomainWarp => "Deforms an image with a sine-wave displacement.",
            EditorNodeTemplate::Scanlines => "Darkens every Nth row/column (CRT scanline look).",
            EditorNodeTemplate::PatternPreview => "Renders a Pattern as a visible grayscale image.",
            EditorNodeTemplate::ImageToPattern => "Downsamples an image into a custom dither screen.",
            EditorNodeTemplate::Number => "A constant number, for driving other nodes' parameters.",
            EditorNodeTemplate::ColorToScalar => "Extracts a color's luminance as a number.",
            EditorNodeTemplate::ScalarToColor => "Builds a grayscale color from a number.",
            EditorNodeTemplate::DisplaceImage => "Pushes an image's pixels around using a second image's \
                                                    brightness (red = x push, green = y push) as a \
                                                    displacement map.",
            EditorNodeTemplate::DisplacePattern => "Pushes a pattern's cells apart/together using a second \
                                                      pattern's local gradient as a displacement map.",
            EditorNodeTemplate::ColorDither => "Real color dithering: diffuses quantization error on R, \
                                                  G, and B independently, instead of grayscale-first.",
            EditorNodeTemplate::PaletteExtract => "Median-cut color extraction: derives a palette from an image.",
            EditorNodeTemplate::PaletteFromRegion => "Extracts a palette from just part of an image.",
            EditorNodeTemplate::PaletteQuantize => "Maps every pixel to its nearest palette color, no dithering.",
            EditorNodeTemplate::PaletteDither => "Arbitrary-palette positional dithering (Yliluoma-style, \
                                                    simplified/greedy -- see node docs).",
            EditorNodeTemplate::BlueNoisePattern => "Approximate blue-noise threshold pattern -- less \
                                                       structured than Bayer at the same size.",
            EditorNodeTemplate::HueRotate => "Rotates every pixel's hue by a fixed angle.",
            EditorNodeTemplate::ColorBalance => "Shadows/midtones/highlights color grading.",
            EditorNodeTemplate::Mosaic => "Fills each cell with its average color at full resolution.",
            EditorNodeTemplate::Kuwahara => "Edge-preserving painterly smoothing filter.",
            EditorNodeTemplate::PinchBulge => "Radial pinch/bulge lens warp from a center point.",
            EditorNodeTemplate::Ripple => "Concentric circular wave displacement from a center point.",
            EditorNodeTemplate::Sensor => "Reads brightness, saturation, hue, a color channel, or edge contrast as a Modulation reading -- feed it into a warp/overlay's modulation input. Also passes its source image through unchanged on a second output, so it can sit inline in an image chain without a separate Split node.",
            EditorNodeTemplate::SensorAdjust => "Reshapes a sensor reading (or any Modulation field) with gain, gamma, smoothing, and invert.",
            EditorNodeTemplate::Monitor => "Splices into a Modulation line and shows its min/max values -- doesn't alter the signal.",
            EditorNodeTemplate::Field => "A location-based Modulation source: a linear, radial, or angular field whose value varies with position across the frame. No image input -- feed it straight into any modulation port to drive a parameter differently across the image.",
            EditorNodeTemplate::ModMath => "Combines two Modulation fields with a math op (add/subtract/multiply/divide/min/max/average/difference), then blends toward the first by mix. Leave an input unwired to use its constant instead -- so it also offsets/scales a single field, or turns a constant into a modulation line.",
            EditorNodeTemplate::Curve => "A time-based keyframe curve: outputs a Modulation value that follows the shape you draw across the video's duration. Drag the points; drag the working-frame slider (or render) to advance time. Combine with a Field/Sensor via Mod Math for animated + spatially-varying effects.",
            EditorNodeTemplate::VideoFrameIn => "The current video frame as an image source. While editing it's the frame you scrubbed to; during render it's each frame in turn. Use instead of Image Input when working on a video.",
            EditorNodeTemplate::VideoFrameOut => "The video's output. Works exactly like Image Output for the live preview; when you Render Video, whatever feeds this node becomes each written frame.",
            EditorNodeTemplate::VideoFrameInB => "A SECOND video source's current frame. Load a second clip with \"Load Video B\" in the Video panel. Use it to warp/drive frame A by frame B (e.g. feed it into a Displace map).",
            EditorNodeTemplate::ContourLines => "Iso-luminance contour lines: quantizes brightness into bands and draws the boundaries as flowing lines (topographic look). Key node for the Dither Boy reference aesthetic.",
            EditorNodeTemplate::Halftone => "Classic angled halftone screen: dots sized by local darkness, on a rotatable grid. The foundation of print/CMYK halftone looks.",
            EditorNodeTemplate::ChromaticAberration => "Radial RGB lens fringing that intensifies toward the edges.",
            EditorNodeTemplate::Bloom => "Glow: blurs the bright regions and screens them back in, so lit areas/dither dots bleed light.",
            EditorNodeTemplate::ExtractChannel => "Splits a single component out as grayscale: Red, Green, Blue, Luma, Hue, Saturation, or Value.",
            EditorNodeTemplate::CombineChannels => "Combines three grayscale sources into one image as R/G/B or H/S/V -- the inverse of Extract Channel.",
            EditorNodeTemplate::BuiltinPalette => "Outputs a ready-made retro palette (Game Boy, CGA, PICO-8, CMYK, etc). Feed it into Palette Quantize or Palette Dither.",
            EditorNodeTemplate::CmykHalftone => "Four-plane CMYK process halftone at the classic screen angles -- the full-color rosette print look.",
            EditorNodeTemplate::RiemersmaDither => "Error diffusion along a Hilbert space-filling curve: organic, no directional artifacts.",
            EditorNodeTemplate::FlowField => "Engraving/hatching look: short dark strokes drawn along the image's contours, denser where it's darker.",
            EditorNodeTemplate::AsciiDither => "Replaces cells with characters from a light-to-dark ramp based on local brightness.",
            EditorNodeTemplate::GradientMap => "Remaps luminance through a color ramp (the palette input) -- the clean way to duotone/tritone.",
            EditorNodeTemplate::JpegGlitch => "Classic blocky, banded low-quality-JPEG compression (great after lowering brightness). Corruption + Shift add optional datamosh row-tearing on top (both off by default).",
            EditorNodeTemplate::LineContour => "Straight lines (horizontal or vertical) deformed by brightness so they flow like iso-lines/topographic contours. Modulation scales the deform amount.",
            EditorNodeTemplate::Switch => "Routes input A or B to the output with one toggle -- wire two alternative chains and A/B compare them instantly. (Every image node also has a Bypass checkbox to skip it in place.)",
            EditorNodeTemplate::ToneCurve => "Remaps the image's brightness through an editable curve (RGB, luma, or a single channel). The staple contrast/level-shaping tool -- drag the points.",
            EditorNodeTemplate::PolarCoords => "Wraps the image around a circle (or unwraps it): turns straight Stripes/Contour/Line patterns into radial/circular ones.",
            EditorNodeTemplate::Kaleidoscope => "Folds the image into mirrored wedges around a center for radial symmetry.",
            EditorNodeTemplate::Twirl => "Swirls the image around a center; the twist falls off to zero at the radius. Modulation scales the strength.",
            EditorNodeTemplate::TemporalNoise => "Animated value-noise source that evolves over the video's duration (Dither Boy's temporal variation). Dither it, use as a Displace map, or overlay it.",
            EditorNodeTemplate::Feedback => "Video feedback/echo: mixes each frame with a decayed copy of the previous output for motion trails. Advances per rendered frame; Reset clears the trail.",
            EditorNodeTemplate::Noise => "Procedural noise source: Perlin (fBm), Ridged, Worley cells, or Worley edges. Set scale/octaves/seed; Speed animates it over a video. Dither it, use as a Displace map, or as a mask.",
            EditorNodeTemplate::ColorRamp => "Multi-stop gradient map: each pixel's brightness picks a color along an editable ramp. Click the bar to add stops, drag the dots, select one to recolor.",
            EditorNodeTemplate::ApplyLut => "Applies a color look-up table: a .cube file (1D or 3D, from Resolve/Photoshop/etc.) or a Hald CLUT image, with a mix slider. Make your own with Bake LUT in the Preview panel.",
            EditorNodeTemplate::AudioReactive => "Turns a music/audio file into a Modulation signal that follows its loudness (overall, bass, mids or treble) over the timeline. Wire it into any modulation input; tick Soundtrack to put the audio in your exported video.",
            EditorNodeTemplate::PerspectiveSkew => "Single-parameter keystone perspective skew.",
            EditorNodeTemplate::SliceGlitch => "Randomly offsets horizontal bands (slice glitch look).",
            EditorNodeTemplate::BitCrush => "Bit-mask color depth reduction (harsh banding).",
            EditorNodeTemplate::VoronoiCells => "Nearest-seed Voronoi cell mosaic (stained-glass look).",
            EditorNodeTemplate::Crop => "Crops to a normalized rectangle.",
            EditorNodeTemplate::Tile => "Repeats the image into a larger tiled canvas.",
            EditorNodeTemplate::Levels => "Black-point/white-point/gamma remap.",
            EditorNodeTemplate::ThresholdHard => "Hard luminance cutoff to black/white, no dithering.",
            EditorNodeTemplate::Emboss => "Directional edge-relief filter (carved-look).",
            EditorNodeTemplate::Datamosh => "Classic datamosh (video): from the start frame on, the picture stops refreshing and the last image is dragged around by the clip's own motion vectors -- blocky codec-style melting. Residual adds back real detail; heal slowly recovers. Start frame sets where the mosh begins.",
            EditorNodeTemplate::DatamoshTransition => "Datamosh into a chosen keyframe: at the start frame the picture becomes the 'keyframe' input (a still, or another clip), then that image is moved by the main input's motion -- the classic 'clip A melts into clip B's movement' transition.",
            EditorNodeTemplate::MotionSmear => "Liquid datamosh: smooth interpolated motion vectors and soft sampling, so the held picture smears and flows instead of breaking into blocks.",
            EditorNodeTemplate::DatamoshBloom => "Bloom datamosh: captures the first motion after the start frame and re-applies it every frame, so the image keeps swelling/streaming in that direction (the repeated P-frame effect).",
            EditorNodeTemplate::MotionTransfer => "Motion measured on the 'motion' input (e.g. Video Frame In B) is applied to the main input's held frame -- one clip's movement smears another clip's picture.",
            EditorNodeTemplate::ModMix => "Blend B onto A with a blend mode, where the amount varies per pixel: amount x mask brightness (optional image) x modulation (optional). Use another image as the mask to reveal B only in its bright areas.",
            EditorNodeTemplate::SignalMod => "Synth-style modulation of image A by image B: ring mod, AM (B scales A's brightness), FM (B's brightness shifts where A is sampled), interference fringes, heterodyne beats, or bitwise XOR. Modulation scales the depth.",
            EditorNodeTemplate::Transfer => "Moves one property of B onto A: overall colour mood, exact histogram, brightness, colour, or fine texture/detail.",
            EditorNodeTemplate::Lfo => "Low-frequency oscillator: a Modulation value that cycles over time (sine, triangle, saw, square, stepped or smooth random) between min and max. Wire into any modulation port to animate it.",
            EditorNodeTemplate::BeatPulse => "A Modulation pulse that jumps to 1 on each beat and decays: beats detected from an audio file (kick = Bass, snare = Mid, hats = Treble) or a steady BPM metronome.",
            EditorNodeTemplate::ImageStats => "Measures the whole image -- brightness, saturation, a colour channel, contrast, edge amount, or how much it moved since the last frame -- as a Modulation value. Lets the footage drive other effects.",
            EditorNodeTemplate::TimeDisplace => "Slit-scan / time displacement: each part of the frame shows a different moment from the last N frames (by rows, columns, radius, random blocks, or a map image's brightness). Builds up as you scrub or render.",
            EditorNodeTemplate::Group => "A collapsed chain of nodes (select nodes, then Cmd/Ctrl+G or the Group button). Inputs A/B and the output are the wires that crossed the selection edge; the four knobs drive any Group Knob nodes inside. Ungroup to edit the inside.",
            EditorNodeTemplate::GroupInputA => "Inside a group: the image wired into the group's 'in_a' port.",
            EditorNodeTemplate::GroupInputB => "Inside a group: the image wired into the group's 'in_b' port.",
            EditorNodeTemplate::GroupOutput => "Inside a group: whatever feeds this becomes the group's output.",
            EditorNodeTemplate::ShapeMask => "A white-on-black mask: rectangle, ellipse, linear or radial gradient, with position, size, angle and soft edge. Wire into Mask / Modulated Mix to apply an effect to part of the frame; animate it with Animate settings (keyframes). The optional 'size' input matches another image's size.",
            EditorNodeTemplate::PaintMask => "Paint a mask straight onto the preview: select this node, tick 'Paint on preview' and drag over the picture (Erase to remove). Brush strokes are saved with the project.",
            EditorNodeTemplate::PixelScript => "Write your own effect: one expression each for the new red, green and blue, using r g b (0..1), l (brightness), x y (position 0..1), t (time 0..1), the soundtrack's level bass mid treble and beat (0..1) and + - * / % ^, sin cos abs min max pow clamp...",
            EditorNodeTemplate::LiveInput => "A live webcam or screen as the image source (macOS, via ffmpeg). Pick the device; the preview updates continuously.",
            EditorNodeTemplate::LineTaper => "Fades lines out toward dark areas of a guide picture and breaks them into sparse dots as they fade -- the soft-ended lines of the references. Wire the lines into 'image' and the original picture into 'guide'.",
            EditorNodeTemplate::ParticleScatter => "Glowing particles scattered over the bright parts of the picture, twinkling and drifting over time. Combine with Composite (Add/Screen) on top of your lines.",
            EditorNodeTemplate::EdgeTraceLines => "Rings that follow the shapes' outlines outward, like a topographic map, instead of straight horizontal/vertical lines.",
            EditorNodeTemplate::ChromaticLineSplit => "Line contour drawn separately for red, green and blue, slightly offset from each other -- RGB-fringed neon lines.",
            EditorNodeTemplate::Afterglow => "Phosphor persistence: bright parts leave a short fading trail from frame to frame, like a CRT or hologram. Advances when you play/scrub/render.",
            EditorNodeTemplate::DepthFromImage => "A fake depth map (smooth large-scale shape + a little detail) from the picture. Feed it into Line Contour / Displace so lines bend around surfaces more like 3D.",
            EditorNodeTemplate::SubjectIsolation => "A quick cut-out: keeps bright / detailed areas and blacks out the flat background, so subjects sit on black like the references. Output the mask to use it elsewhere.",
            EditorNodeTemplate::GlowStreaks => "Anamorphic light streaks stretching sideways (or up/down) from the brightest points, tinted.",
            EditorNodeTemplate::TextOverlay => "Retro pixel-font text / HUD readouts drawn over the picture, with optional typewriter reveal and blinking cursor. Type the text in the box (Enter for new lines).",
            EditorNodeTemplate::DitherLab => "30 threshold-pattern dithers in one node (noise, Bayer 2-16, arithmetic, halftone dots, lines, crosshatch, rings, spirals, bricks...), with multi-level tones, per-channel colour, pattern size and angle. Step through them with < >.",
            EditorNodeTemplate::ReactionDiffusion => "Gray-Scott reaction-diffusion seeded by the picture: organic coral/fingerprint patterns grow out of the image and keep growing while you play.",
            EditorNodeTemplate::CellularAutomata => "Game-of-Life style cells seeded by the picture (Life, HighLife, Seeds, Day & Night), evolving every frame; 'reseed' keeps the picture recognisable.",
            EditorNodeTemplate::ParticleFlow => "Particles stream along the picture's contours (or toward brightness) leaving fading trails -- a real flowing particle field.",
            EditorNodeTemplate::MaskMerge => "Combine two chains by a mask: 'inside' shows where the mask is white, 'outside' where it is black. Leave mask empty and wire the original picture to 'source' for an automatic cut-out. Feather, grow/shrink, invert, amount; 'view' shows the mask or each layer. Tip: every effect node also has its own 'effect mask' input.",
            EditorNodeTemplate::KeyMask => "Makes a mask from a range of brightness, hue, saturation or one colour channel (luma key / colour key). Wire it into any node's 'effect mask' input, Mask Merge or Mask Math.",
            EditorNodeTemplate::LumaMask => "The classic mask from an image: white areas get the full effect, black none, greys in between. Pick brightness or one channel, set black / white points, bend the greys, soften and invert. Turns any picture into a Mask wire.",
            EditorNodeTemplate::ChromaSubsample => "Digital-video colour bleed: colour is stored at lower resolution than brightness (4:2:2, 4:2:0, 4:1:1), so colours smear and step at edges. Shift misaligns the colour like a bad cable.",
            EditorNodeTemplate::DctCrush => "Real JPEG maths: every 8x8 block is turned into frequencies and quantised. Low quality gives blocks and ringing; 'drop detail' throws away the finest frequencies; colour can be crushed separately.",
            EditorNodeTemplate::WaveletCrush => "JPEG 2000-style damage: instead of blocks, detail melts into soft smears and ringing at several scales.",
            EditorNodeTemplate::StreamDamage => "A damaged video stream: macroblocks freeze, slide, repeat or turn grey, and the damage builds until the next clean keyframe (packet-loss look). Best on video; on a still the damage is instant.",
            EditorNodeTemplate::BitRot => "Saves the frame as real JPEG bytes, flips random bits, then decodes whatever survives: colour shifts, smeared stripes, broken blocks. Unpredictable by design; change the seed for another result.",
            EditorNodeTemplate::Interlace => "Old video fields gone wrong: combing between frames, a dropped field (line doubling), swapped fields or a shifted field.",
            EditorNodeTemplate::Aliasing => "Samples the picture on a coarse grid with no smoothing, so fine patterns turn into shimmering moiré bands. A slightly rotated grid gives the biggest bands.",
            EditorNodeTemplate::CodecRoundtrip => "Really encodes the frame with ffmpeg (H.264, HEVC, MPEG-2, MPEG-4, MJPEG or VP8) at very low quality and decodes it again, for authentic codec artifacts. Slower than other nodes; needs ffmpeg.",
            EditorNodeTemplate::Stipple => "Pen-and-ink stippling: evenly spread dots, denser in dark areas. Pairs well with Plotter SVG export.",
            EditorNodeTemplate::DepthFromMotion => "A rough depth mask from how much each area moves between frames (moving = near = white). A guess from motion, not real depth; outputs a Mask. Needs video or animation.",
            EditorNodeTemplate::CustomKernel => "Type your own error-diffusion weights (numbers after the * on its row and on the rows below, e.g. Floyd-Steinberg is '* 7 / 3 5 1') or switch to convolution and type a blur / sharpen grid.",
            EditorNodeTemplate::ThresholdMap => "Type your own ordered-dither tile: rows of numbers, low numbers turn on first. The default is a 4x4 Bayer matrix.",
            EditorNodeTemplate::Shader => "Write your own per-pixel GPU effect in WGSL: edit the effect() function. Sliders p0-p7 are read with P(0u)..P(7u). Needs the GPU (Settings); without it the picture passes through. Compile errors show in the status line.",
            EditorNodeTemplate::MaskMath => "Combine and refine masks: add, intersect, subtract, difference or multiply mask A with mask B, then tighten (black / white point), grow / shrink, feather and invert.",
            EditorNodeTemplate::CoherentDiffusion => "Error diffusion with memory between frames: positive memory keeps dots still (calm video dither), negative makes them crawl and boil on purpose.",
            EditorNodeTemplate::ScopeLines => "Oscilloscope traces across the frame, bent by the picture and/or sine waves. Animate 'amplitude' from Audio Reactive or Beat Pulse for audio-to-image.",
            EditorNodeTemplate::PaletteEditor => "Make and edit a palette: grab the colours of the picture (source palette), load a preset or a .hex/.gpl file, edit each swatch, lock the ones you like and shuffle the rest, set colour depth. Wire it into Palette Dither / Palette Quantize / Gradient Map.",
            EditorNodeTemplate::HalftoneLines => "Engraving-style halftone: parallel lines whose thickness follows the darkness of the picture, at any angle, optionally wavy.",
            EditorNodeTemplate::ScanJitter => "Per-line noise, like an unstable hologram or CRT: cuts the frame into horizontal bands that each shift sideways and dim by a random amount, changing every frame (or every N frames with Hold). Set Band to your scan-line spacing so each line jitters as a unit.",
            EditorNodeTemplate::Controller => "A Modulation value from a MIDI controller (CC, notes, pitch bend) or OSC (UDP port 9000). Press Learn, then move a knob/fader.",
            EditorNodeTemplate::VideoFramePicker => "Outputs one chosen frame of the video (or Video B): a fixed frame number (freeze-frame, a keyframe for Datamosh Transition), or an offset from the current frame (e.g. -10 = ten frames ago, for echoes/delays).",
            EditorNodeTemplate::GroupKnob => "A Modulation value set by one of the enclosing group's four knobs (outside a group, by its own slider). Wire it into modulation ports inside a group to expose those settings on the group node.",
            EditorNodeTemplate::Vhs => "VHS tape emulation: chroma bleed, tracking-error bands, line wobble, head-switch noise at the bottom, snow and streaks, and faded colour. Animates over time.",
            EditorNodeTemplate::Convert => "Converts between any two wire types -- pick From/To from dropdowns.",
        }
    }

    /// This template's fixed input/output port names, in the same order
    /// `build_node` wires them up. A single source of truth used by the
    /// Node Library panel (to show ports before adding a node) and by
    /// project save (to walk a node's connections by name rather than by
    /// reading `egui_node_editor`'s internal port-name fields directly).
    fn ports(&self) -> (&'static [&'static str], &'static [&'static str]) {
        match self {
            EditorNodeTemplate::RerouteImage | EditorNodeTemplate::RerouteMask | EditorNodeTemplate::RerouteModulation => (&["in"], &["out"]),
            EditorNodeTemplate::ImageInput => (&[], &["image"]),
            EditorNodeTemplate::Grayscale => (&["image"], &["image"]),
            EditorNodeTemplate::BayerPattern => (&[], &["pattern"]),
            EditorNodeTemplate::OrderedDither => (&["image", "pattern"], &["image"]),
            EditorNodeTemplate::ErrorDiffusion => (&["image"], &["image"]),
            EditorNodeTemplate::RandomThreshold => (&["image"], &["image"]),
            EditorNodeTemplate::ModulatedDiffuse => (&["image", "mod_line", "mod_warp"], &["image"]),
            EditorNodeTemplate::Invert => (&["image"], &["image"]),
            EditorNodeTemplate::Downscale => (&["image", "mod_factor"], &["image"]),
            EditorNodeTemplate::UpscaleNearest => (&["image", "mod_factor"], &["image"]),
            EditorNodeTemplate::Blend => (&["a", "b", "mix_input"], &["image"]),
            EditorNodeTemplate::Quantize => (&["image", "mod_levels"], &["image"]),
            EditorNodeTemplate::ClusteredDotPattern => (&[], &["pattern"]),
            EditorNodeTemplate::MathExpr => (&["image"], &["image"]),
            EditorNodeTemplate::SolidColor => (&[], &["color"]),
            EditorNodeTemplate::SampleColor => (&["image"], &["color"]),
            EditorNodeTemplate::Duotone => (&["image", "shadow", "highlight"], &["image"]),
            EditorNodeTemplate::ColorGrid => (&["image", "mod_mix", "mod_opacity"], &["image"]),
            EditorNodeTemplate::Mask => (&["a", "b", "mask"], &["image"]),
            EditorNodeTemplate::ChannelShift => (&["image"], &["image"]),
            EditorNodeTemplate::PixelSort => (&["image"], &["image"]),
            EditorNodeTemplate::BlockDisplace => (&["image", "mod_offset"], &["image"]),
            EditorNodeTemplate::NoiseOverlay => (&["image", "modulation"], &["image"]),
            EditorNodeTemplate::ImageOutput => (&["image"], &[]),
            EditorNodeTemplate::Split => (&["image"], &["out_a", "out_b"]),
            EditorNodeTemplate::Composite => (&["a", "b"], &["image"]),
            EditorNodeTemplate::Blur => (&["image", "mod_radius"], &["image"]),
            EditorNodeTemplate::Sharpen => (&["image", "mod_amount"], &["image"]),
            EditorNodeTemplate::EdgeDetect => (&["image"], &["image"]),
            EditorNodeTemplate::BrightnessContrast => (&["image", "mod_brightness", "mod_contrast"], &["image"]),
            EditorNodeTemplate::Gamma => (&["image", "modulation"], &["image"]),
            EditorNodeTemplate::HsvAdjust => (&["image", "mod_hue", "mod_sat", "mod_val"], &["image"]),
            EditorNodeTemplate::Vignette => (&["image", "strength_input"], &["image"]),
            EditorNodeTemplate::FlipRotate => (&["image"], &["image"]),
            EditorNodeTemplate::Checkerboard => (&[], &["image"]),
            EditorNodeTemplate::Gradient => (&[], &["image"]),
            EditorNodeTemplate::Bars => (&[], &["image"]),
            EditorNodeTemplate::StripesPattern => (&[], &["pattern"]),
            EditorNodeTemplate::PatternExpr => (&[], &["pattern"]),
            EditorNodeTemplate::PatternWarp => (&["pattern"], &["pattern"]),
            EditorNodeTemplate::DomainWarp => (&["image", "mod_amount"], &["image"]),
            EditorNodeTemplate::Scanlines => (&["image", "mod_strength"], &["image"]),
            EditorNodeTemplate::PatternPreview => (&["pattern"], &["image"]),
            EditorNodeTemplate::ImageToPattern => (&["image"], &["pattern"]),
            EditorNodeTemplate::Number => (&[], &["value"]),
            EditorNodeTemplate::ColorToScalar => (&["color"], &["value"]),
            EditorNodeTemplate::ScalarToColor => (&["value"], &["color"]),
            EditorNodeTemplate::DisplaceImage => (&["image", "map", "mod_strength"], &["image"]),
            EditorNodeTemplate::DisplacePattern => (&["pattern", "map"], &["pattern"]),
            EditorNodeTemplate::ColorDither => (&["image"], &["image"]),
            EditorNodeTemplate::PaletteExtract => (&["image"], &["palette"]),
            EditorNodeTemplate::PaletteFromRegion => (&["image"], &["palette"]),
            EditorNodeTemplate::PaletteQuantize => (&["image", "palette"], &["image"]),
            EditorNodeTemplate::PaletteDither => (&["image", "palette"], &["image"]),
            EditorNodeTemplate::BlueNoisePattern => (&[], &["pattern"]),
            EditorNodeTemplate::HueRotate => (&["image", "modulation"], &["image"]),
            EditorNodeTemplate::ColorBalance => (
                &["image", "mod_shadows", "mod_midtones", "mod_highlights"],
                &["image"],
            ),
            EditorNodeTemplate::Mosaic => (&["image", "mod_cell"], &["image"]),
            EditorNodeTemplate::Kuwahara => (&["image", "mod_radius"], &["image"]),
            EditorNodeTemplate::PinchBulge => (&["image", "modulation"], &["image"]),
            EditorNodeTemplate::Ripple => (&["image", "modulation"], &["image"]),
            EditorNodeTemplate::Sensor => (&["image"], &["modulation", "image"]),
            EditorNodeTemplate::SensorAdjust => (&["modulation"], &["modulation"]),
            EditorNodeTemplate::Monitor => (&["modulation"], &["modulation"]),
            EditorNodeTemplate::Field => (&[], &["modulation"]),
            EditorNodeTemplate::ModMath => (&["a", "b"], &["modulation"]),
            EditorNodeTemplate::Curve => (&[], &["modulation"]),
            EditorNodeTemplate::VideoFrameIn => (&[], &["image"]),
            EditorNodeTemplate::VideoFrameOut => (&["image"], &[]),
            EditorNodeTemplate::VideoFrameInB => (&[], &["image"]),
            EditorNodeTemplate::ContourLines => (&["image"], &["image"]),
            EditorNodeTemplate::Halftone => (&["image"], &["image"]),
            EditorNodeTemplate::ChromaticAberration => (&["image"], &["image"]),
            EditorNodeTemplate::Bloom => (&["image"], &["image"]),
            EditorNodeTemplate::ExtractChannel => (&["image"], &["image"]),
            EditorNodeTemplate::CombineChannels => (&["a", "b", "c"], &["image"]),
            EditorNodeTemplate::BuiltinPalette => (&[], &["palette"]),
            EditorNodeTemplate::CmykHalftone => (&["image"], &["image"]),
            EditorNodeTemplate::RiemersmaDither => (&["image"], &["image"]),
            EditorNodeTemplate::FlowField => (&["image"], &["image"]),
            EditorNodeTemplate::AsciiDither => (&["image"], &["image"]),
            EditorNodeTemplate::GradientMap => (&["image", "palette"], &["image"]),
            EditorNodeTemplate::JpegGlitch => (&["image"], &["image"]),
            EditorNodeTemplate::LineContour => (&["image", "modulation"], &["image"]),
            EditorNodeTemplate::Switch => (&["a", "b"], &["image"]),
            EditorNodeTemplate::ToneCurve => (&["image"], &["image"]),
            EditorNodeTemplate::PolarCoords => (&["image"], &["image"]),
            EditorNodeTemplate::Kaleidoscope => (&["image"], &["image"]),
            EditorNodeTemplate::Twirl => (&["image", "modulation"], &["image"]),
            EditorNodeTemplate::TemporalNoise => (&[], &["image"]),
            EditorNodeTemplate::Feedback => (&["image"], &["image"]),
            EditorNodeTemplate::Noise => (&[], &["image"]),
            EditorNodeTemplate::ColorRamp => (&["image"], &["image"]),
            EditorNodeTemplate::ApplyLut => (&["image"], &["image"]),
            EditorNodeTemplate::AudioReactive => (&[], &["modulation"]),
            EditorNodeTemplate::PerspectiveSkew => (&["image", "mod_skew"], &["image"]),
            EditorNodeTemplate::SliceGlitch => (&["image", "mod_offset"], &["image"]),
            EditorNodeTemplate::BitCrush => (&["image", "mod_bits"], &["image"]),
            EditorNodeTemplate::VoronoiCells => (&["image", "mod_cells"], &["image"]),
            EditorNodeTemplate::Crop => (&["image"], &["image"]),
            EditorNodeTemplate::Tile => (&["image", "mod_repeat"], &["image"]),
            EditorNodeTemplate::Levels => (&["image", "mod_black", "mod_white", "mod_gamma"], &["image"]),
            EditorNodeTemplate::ThresholdHard => (&["image", "modulation"], &["image"]),
            EditorNodeTemplate::Emboss => (&["image", "mod_strength"], &["image"]),
            EditorNodeTemplate::Datamosh | EditorNodeTemplate::MotionSmear | EditorNodeTemplate::DatamoshBloom => (&["image", "keyframe", "trigger"], &["image"]),
            EditorNodeTemplate::DatamoshTransition => (&["image", "keyframe", "trigger"], &["image"]),
            EditorNodeTemplate::MotionTransfer => (&["image", "motion", "keyframe", "trigger"], &["image"]),
            EditorNodeTemplate::ModMix => (&["a", "b", "mask", "modulation"], &["image"]),
            EditorNodeTemplate::SignalMod => (&["a", "b", "modulation"], &["image"]),
            EditorNodeTemplate::Transfer => (&["a", "b"], &["image"]),
            EditorNodeTemplate::Lfo | EditorNodeTemplate::BeatPulse => (&[], &["modulation"]),
            EditorNodeTemplate::ImageStats => (&["image"], &["modulation"]),
            EditorNodeTemplate::TimeDisplace => (&["image", "map"], &["image"]),
            EditorNodeTemplate::Vhs => (&["image"], &["image"]),
            EditorNodeTemplate::Group => (&["in_a", "in_b"], &["image"]),
            EditorNodeTemplate::GroupInputA | EditorNodeTemplate::GroupInputB => (&[], &["image"]),
            EditorNodeTemplate::GroupOutput => (&["image"], &[]),
            EditorNodeTemplate::GroupKnob => (&[], &["modulation"]),
            EditorNodeTemplate::VideoFramePicker => (&[], &["image"]),
            EditorNodeTemplate::ShapeMask | EditorNodeTemplate::PaintMask => (&["size"], &["image"]),
            EditorNodeTemplate::PixelScript => (&["image"], &["image"]),
            EditorNodeTemplate::LiveInput => (&[], &["image"]),
            EditorNodeTemplate::Controller => (&[], &["modulation"]),
            EditorNodeTemplate::ScanJitter => (&["image"], &["image"]),
            EditorNodeTemplate::LineTaper => (&["image", "guide"], &["image"]),
            EditorNodeTemplate::PaletteEditor => (&["image"], &["palette"]),
            EditorNodeTemplate::ParticleScatter | EditorNodeTemplate::EdgeTraceLines | EditorNodeTemplate::ChromaticLineSplit | EditorNodeTemplate::Afterglow | EditorNodeTemplate::DepthFromImage | EditorNodeTemplate::SubjectIsolation | EditorNodeTemplate::GlowStreaks | EditorNodeTemplate::TextOverlay | EditorNodeTemplate::HalftoneLines
            | EditorNodeTemplate::DitherLab
            | EditorNodeTemplate::ReactionDiffusion
            | EditorNodeTemplate::CellularAutomata
            | EditorNodeTemplate::ParticleFlow
            | EditorNodeTemplate::CoherentDiffusion
            | EditorNodeTemplate::ScopeLines => (&["image"], &["image"]),
            EditorNodeTemplate::MaskMerge => (&["inside", "outside", "mask", "source"], &["image"]),
            EditorNodeTemplate::KeyMask => (&["image"], &["image"]),
            EditorNodeTemplate::MaskMath => (&["a", "b"], &["image"]),
            EditorNodeTemplate::LumaMask => (&["image"], &["image"]),
            EditorNodeTemplate::ChromaSubsample => (&["image"], &["image"]),
            EditorNodeTemplate::DctCrush => (&["image"], &["image"]),
            EditorNodeTemplate::WaveletCrush => (&["image"], &["image"]),
            EditorNodeTemplate::StreamDamage => (&["image"], &["image"]),
            EditorNodeTemplate::BitRot => (&["image"], &["image"]),
            EditorNodeTemplate::Interlace => (&["image"], &["image"]),
            EditorNodeTemplate::Aliasing => (&["image"], &["image"]),
            EditorNodeTemplate::CodecRoundtrip => (&["image"], &["image"]),
            EditorNodeTemplate::Stipple => (&["image"], &["image"]),
            EditorNodeTemplate::DepthFromMotion => (&["image"], &["image"]),
            EditorNodeTemplate::CustomKernel => (&["image"], &["image"]),
            EditorNodeTemplate::ThresholdMap => (&["image"], &["image"]),
            EditorNodeTemplate::Shader => (&["image"], &["image"]),
            // Port names stay fixed ("input"/"output") even though their
            // *types* are chosen at runtime via dropdowns -- see
            // `retype_input_port`/`retype_output_port`.
            EditorNodeTemplate::Convert => (&["input"], &["output"]),
        }
    }

    /// A node can be "bypassed" (passthrough its first input) only if it
    /// actually transforms an image: it has at least one input and its
    /// first output is an image. Sources (no input), pure generators, and
    /// the final Image Output are excluded -- bypassing them is
    /// meaningless. Switch is excluded too (it's already a selector).
    fn is_bypassable(&self) -> bool {
        if matches!(self, EditorNodeTemplate::Switch) {
            return false;
        }
        let (inputs, outputs) = self.ports();
        !inputs.is_empty() && outputs.first() == Some(&"image")
    }

    /// The Fx effect behind the generic Fx node templates.
    fn fx_kind(&self) -> Option<dither_core::dither::fx::FxKind> {
        use dither_core::dither::fx::FxKind as K;
        Some(match self {
            EditorNodeTemplate::LineTaper => K::LineTaper,
            EditorNodeTemplate::ParticleScatter => K::ParticleScatter,
            EditorNodeTemplate::EdgeTraceLines => K::EdgeTraceLines,
            EditorNodeTemplate::ChromaticLineSplit => K::ChromaticLineSplit,
            EditorNodeTemplate::Afterglow => K::Afterglow,
            EditorNodeTemplate::DepthFromImage => K::DepthFromImage,
            EditorNodeTemplate::SubjectIsolation => K::SubjectIsolation,
            EditorNodeTemplate::GlowStreaks => K::GlowStreaks,
            EditorNodeTemplate::TextOverlay => K::TextOverlay,
            EditorNodeTemplate::HalftoneLines => K::HalftoneLines,
            EditorNodeTemplate::DitherLab => K::DitherLab,
            EditorNodeTemplate::ReactionDiffusion => K::ReactionDiffusion,
            EditorNodeTemplate::CellularAutomata => K::CellularAutomata,
            EditorNodeTemplate::ParticleFlow => K::ParticleFlow,
            EditorNodeTemplate::CoherentDiffusion => K::CoherentDiffusion,
            EditorNodeTemplate::MaskMerge => K::MaskMerge,
            EditorNodeTemplate::KeyMask => K::KeyMask,
            EditorNodeTemplate::MaskMath => K::MaskMath,
            EditorNodeTemplate::LumaMask => K::LumaMask,
            EditorNodeTemplate::ChromaSubsample => K::ChromaSubsample,
            EditorNodeTemplate::DctCrush => K::DctCrush,
            EditorNodeTemplate::WaveletCrush => K::WaveletCrush,
            EditorNodeTemplate::StreamDamage => K::StreamDamage,
            EditorNodeTemplate::BitRot => K::BitRot,
            EditorNodeTemplate::Interlace => K::Interlace,
            EditorNodeTemplate::Aliasing => K::Aliasing,
            EditorNodeTemplate::CodecRoundtrip => K::CodecRoundtrip,
            EditorNodeTemplate::Stipple => K::Stipple,
            EditorNodeTemplate::DepthFromMotion => K::DepthFromMotion,
            EditorNodeTemplate::CustomKernel => K::CustomKernel,
            EditorNodeTemplate::ThresholdMap => K::ThresholdMap,
            EditorNodeTemplate::Shader => K::Shader,
            EditorNodeTemplate::ScopeLines => K::ScopeLines,
            _ => return None,
        })
    }

    /// The datamosh variant for the five datamosh templates.
    fn mosh_variant(&self) -> Option<dither_core::dither::crossmod::MoshVariant> {
        use dither_core::dither::crossmod::MoshVariant as V;
        match self {
            EditorNodeTemplate::Datamosh => Some(V::Classic),
            EditorNodeTemplate::DatamoshTransition => Some(V::Transition),
            EditorNodeTemplate::MotionSmear => Some(V::Smear),
            EditorNodeTemplate::DatamoshBloom => Some(V::Bloom),
            EditorNodeTemplate::MotionTransfer => Some(V::Transfer),
            _ => None,
        }
    }

    /// The port a bypassed node forwards -- its first input port name.
    /// Superseded nodes: still load and work in old projects, but hidden
    /// from the library, node finder and add menu so there's one obvious
    /// choice. Temporal Noise -> Noise (Speed); Random Threshold -> Dither
    /// Lab (White noise); Mask -> Mask Merge / any node's effect mask.
    fn is_legacy(&self) -> bool {
        matches!(self, EditorNodeTemplate::TemporalNoise | EditorNodeTemplate::RandomThreshold | EditorNodeTemplate::Mask)
    }

    /// Templates offered in the library / finder / add menu.
    fn listed() -> impl Iterator<Item = EditorNodeTemplate> {
        EditorNodeTemplate::ALL.into_iter().filter(|t| !t.is_legacy())
    }

    /// Effect nodes get an extra "effect mask" input that limits where the
    /// effect shows (see `wrap_effect_mask`). Mask tools and containers don't.
    fn has_effect_mask(&self) -> bool {
        self.is_bypassable()
            && !matches!(
                self,
                EditorNodeTemplate::Mask
                    | EditorNodeTemplate::MaskMerge
                    | EditorNodeTemplate::MaskMath
                    | EditorNodeTemplate::ModMix
                    | EditorNodeTemplate::Group
                    | EditorNodeTemplate::GroupOutput
            )
    }

    /// Nodes whose output is a Mask wire.
    fn outputs_mask(&self) -> bool {
        matches!(
            self,
            EditorNodeTemplate::ShapeMask
                | EditorNodeTemplate::PaintMask
                | EditorNodeTemplate::KeyMask
                | EditorNodeTemplate::MaskMath
                | EditorNodeTemplate::LumaMask
                | EditorNodeTemplate::DepthFromMotion
                | EditorNodeTemplate::RerouteMask
        )
    }

    /// Inputs that take a Mask wire.
    fn is_mask_input(&self, port: &str) -> bool {
        port == EFFECT_MASK_PORT
            || (port == "mask" && matches!(self, EditorNodeTemplate::MaskMerge | EditorNodeTemplate::ModMix))
            || (matches!(self, EditorNodeTemplate::MaskMath) && (port == "a" || port == "b"))
            || (port == "in" && matches!(self, EditorNodeTemplate::RerouteMask))
    }

    fn primary_input_port(&self) -> &'static str {
        self.ports().0.first().copied().unwrap_or("image")
    }

    /// Which Node Library section this template is filed under. Used only
    /// by the carousel's grouping (see the Node Library panel) -- purely
    /// a browsing/organization concern, nothing about evaluation depends
    /// on it. Every variant maps to exactly one category; the match is
    /// exhaustive so adding a node kind is a compile error until it's
    /// filed somewhere, same discipline as `ports`/`label`/`description`.
    fn category(&self) -> NodeCategory {
        use EditorNodeTemplate as T;
        use NodeCategory as C;
        match self {
            T::RerouteImage | T::RerouteMask | T::RerouteModulation => C::Utility,
            // Nodes with no image input that originate a signal.
            T::ImageInput | T::Checkerboard | T::Gradient | T::Bars | T::SolidColor | T::Number => {
                C::Sources
            }
            T::ImageOutput => C::Output,
            // Threshold/quantize nodes -- the actual "dithering" step.
            T::OrderedDither
            | T::ErrorDiffusion
            | T::RandomThreshold
            | T::ModulatedDiffuse
            | T::ColorDither
            | T::PaletteDither
            | T::ThresholdHard
            | T::Quantize => C::Dither,
            // Pattern (threshold-matrix) generators and pattern-domain ops.
            T::BayerPattern
            | T::ClusteredDotPattern
            | T::StripesPattern
            | T::PatternExpr
            | T::BlueNoisePattern
            | T::PatternWarp
            | T::PatternPreview
            | T::ImageToPattern
            | T::DisplacePattern => C::Patterns,
            // Color/tone adjustments that keep the image an image.
            T::Grayscale
            | T::Invert
            | T::BrightnessContrast
            | T::Gamma
            | T::HsvAdjust
            | T::HueRotate
            | T::ColorBalance
            | T::Levels
            | T::Duotone
            | T::Vignette
            | T::ColorGrid
            | T::SampleColor
            | T::ColorToScalar
            | T::ScalarToColor => C::ColorTone,
            T::PaletteExtract | T::PaletteFromRegion | T::PaletteQuantize => C::Palette,
            T::Blur | T::Sharpen | T::EdgeDetect | T::Emboss | T::Mosaic | T::Kuwahara | T::VoronoiCells => {
                C::Stylize
            }
            T::DomainWarp
            | T::DisplaceImage
            | T::PinchBulge
            | T::Ripple
            | T::PerspectiveSkew
            | T::FlipRotate
            | T::Crop
            | T::Tile
            | T::Downscale
            | T::UpscaleNearest => C::Distort,
            T::ChannelShift
            | T::PixelSort
            | T::BlockDisplace
            | T::NoiseOverlay
            | T::SliceGlitch
            | T::BitCrush
            | T::Scanlines => C::Glitch,
            T::Sensor | T::SensorAdjust | T::Monitor | T::Field | T::ModMath | T::Curve | T::AudioReactive => C::Modulation,
            T::VideoFrameIn | T::VideoFrameInB => C::Sources,
            T::VideoFrameOut => C::Output,
            T::ContourLines | T::Halftone => C::Dither,
            T::ChromaticAberration => C::Glitch,
            T::Bloom => C::Stylize,
            T::ExtractChannel | T::CombineChannels => C::ColorTone,
            T::CmykHalftone | T::RiemersmaDither | T::FlowField | T::AsciiDither | T::LineContour => C::Dither,
            T::JpegGlitch => C::Compression,
            T::GradientMap => C::ColorTone,
            T::BuiltinPalette => C::Palette,
            T::Blend | T::Composite | T::Split | T::MathExpr | T::Switch => C::Combine,
            T::Mask => C::Masks,
            T::ToneCurve | T::ColorRamp | T::ApplyLut => C::ColorTone,
            T::PolarCoords | T::Kaleidoscope | T::Twirl => C::Distort,
            T::TemporalNoise | T::Noise => C::Sources,
            T::Feedback => C::Glitch,
            T::Datamosh | T::DatamoshTransition | T::MotionSmear | T::DatamoshBloom | T::MotionTransfer => C::Glitch,
            T::ModMix | T::SignalMod | T::Transfer => C::Combine,
            T::Lfo | T::BeatPulse | T::ImageStats => C::Modulation,
            T::TimeDisplace | T::Vhs => C::Glitch,
            T::Group | T::GroupInputA | T::GroupInputB | T::GroupOutput => C::Utility,
            T::GroupKnob => C::Modulation,
            T::VideoFramePicker => C::Sources,
            T::ShapeMask | T::PaintMask => C::Masks,
            T::LiveInput => C::Sources,
            T::PixelScript => C::ColorTone,
            T::Controller => C::Modulation,
            T::ScanJitter => C::Glitch,
            T::LineTaper => C::Stylize,
            T::ParticleScatter => C::Stylize,
            T::EdgeTraceLines => C::Stylize,
            T::ChromaticLineSplit => C::Stylize,
            T::Afterglow => C::Glitch,
            T::DepthFromImage => C::Utility,
            T::SubjectIsolation => C::Masks,
            T::GlowStreaks => C::Stylize,
            T::TextOverlay => C::Utility,
            T::HalftoneLines => C::Dither,
            T::DitherLab => C::Dither,
            T::PaletteEditor => C::Palette,
            T::ReactionDiffusion => C::Patterns,
            T::CellularAutomata => C::Patterns,
            T::ParticleFlow => C::Stylize,
            T::CoherentDiffusion => C::Dither,
            T::MaskMerge | T::KeyMask | T::MaskMath | T::LumaMask => C::Masks,
            T::ChromaSubsample | T::DctCrush | T::WaveletCrush | T::StreamDamage | T::BitRot | T::Interlace | T::Aliasing | T::CodecRoundtrip => C::Compression,
            T::Stipple => C::Dither,
            T::DepthFromMotion => C::Masks,
            T::CustomKernel | T::ThresholdMap | T::Shader => C::Advanced,
            T::ScopeLines => C::Stylize,
            T::Convert => C::Utility,
        }
    }

    /// The per-variable Modulation input port names this node kind can
    /// optionally expose, in port order -- empty for every node that
    /// has no modulatable parameter. These ports are hidden by default
    /// and only added to the live node when its "Modulation inputs"
    /// drawer is expanded (`EditorNodeData::show_modulation`), which is
    /// the actual show/hide-the-inputs-on-click behavior (Round 16c),
    /// replacing Round 15's cosmetic-only info panel. Kept as one source
    /// of truth so `build_node`, the drawer toggle handler, and the
    /// wire-preservation guard all agree on exactly which ports these
    /// are. Note these are a subset of `ports()` (which lists every port
    /// a node can ever have, for the carousel and save walk); the
    /// difference is precisely the toggle-able modulation ports.
    fn modulation_ports(&self) -> &'static [&'static str] {
        match self {
            EditorNodeTemplate::Gamma
            | EditorNodeTemplate::HueRotate
            | EditorNodeTemplate::ThresholdHard => &["modulation"],
            EditorNodeTemplate::BrightnessContrast => &["mod_brightness", "mod_contrast"],
            EditorNodeTemplate::ColorBalance => &["mod_shadows", "mod_midtones", "mod_highlights"],
            EditorNodeTemplate::Levels => &["mod_black", "mod_white", "mod_gamma"],
            EditorNodeTemplate::HsvAdjust => &["mod_hue", "mod_sat", "mod_val"],
            EditorNodeTemplate::Sharpen => &["mod_amount"],
            EditorNodeTemplate::BitCrush => &["mod_bits"],
            EditorNodeTemplate::Scanlines => &["mod_strength"],
            EditorNodeTemplate::Emboss => &["mod_strength"],
            EditorNodeTemplate::DomainWarp => &["mod_amount"],
            EditorNodeTemplate::ColorGrid => &["mod_mix", "mod_opacity"],
            EditorNodeTemplate::ModulatedDiffuse => &["mod_line", "mod_warp"],
            // Per-time (scalar) modulation on geometric params -- driven
            // by a Curve for keyframing over the video (16g).
            EditorNodeTemplate::Blur => &["mod_radius"],
            EditorNodeTemplate::Mosaic => &["mod_cell"],
            EditorNodeTemplate::PerspectiveSkew => &["mod_skew"],
            EditorNodeTemplate::Quantize => &["mod_levels"],
            EditorNodeTemplate::Kuwahara => &["mod_radius"],
            EditorNodeTemplate::Downscale => &["mod_factor"],
            EditorNodeTemplate::UpscaleNearest => &["mod_factor"],
            EditorNodeTemplate::BlockDisplace => &["mod_offset"],
            EditorNodeTemplate::SliceGlitch => &["mod_offset"],
            EditorNodeTemplate::VoronoiCells => &["mod_cells"],
            EditorNodeTemplate::Tile => &["mod_repeat"],
            EditorNodeTemplate::DisplaceImage => &["mod_strength"],
            _ => &[],
        }
    }
}

/// The Node Library's browsing sections. Ordered top-to-bottom as they
/// appear in the panel (roughly source -> transform -> combine ->
/// output), so a new user reads the carousel as a rough left-to-right
/// pipeline. Nothing in evaluation depends on this -- it's organization
/// only. See `EditorNodeTemplate::category`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NodeCategory {
    Sources,
    Patterns,
    Dither,
    ColorTone,
    Palette,
    Stylize,
    Distort,
    Glitch,
    Modulation,
    Combine,
    Masks,
    Compression,
    Advanced,
    Utility,
    Output,
}

impl NodeCategory {
    /// Display order in the Node Library panel.
    pub const ALL: [NodeCategory; 15] = [
        NodeCategory::Sources,
        NodeCategory::Patterns,
        NodeCategory::Dither,
        NodeCategory::ColorTone,
        NodeCategory::Palette,
        NodeCategory::Stylize,
        NodeCategory::Distort,
        NodeCategory::Glitch,
        NodeCategory::Modulation,
        NodeCategory::Combine,
        NodeCategory::Masks,
        NodeCategory::Compression,
        NodeCategory::Advanced,
        NodeCategory::Utility,
        NodeCategory::Output,
    ];

    fn label(&self) -> &'static str {
        match self {
            NodeCategory::Sources => "Sources",
            NodeCategory::Patterns => "Patterns",
            NodeCategory::Dither => "Dither",
            NodeCategory::ColorTone => "Color & Tone",
            NodeCategory::Palette => "Palette",
            NodeCategory::Stylize => "Blur & Stylize",
            NodeCategory::Distort => "Distort & Warp",
            NodeCategory::Glitch => "Glitch",
            NodeCategory::Modulation => "Modulation",
            NodeCategory::Combine => "Combine",
            NodeCategory::Masks => "Masks",
            NodeCategory::Compression => "Compression & Errors",
            NodeCategory::Advanced => "Advanced",
            NodeCategory::Utility => "Utility",
            NodeCategory::Output => "Output",
        }
    }
}

/// A node's runtime-only data that isn't part of a saved project: loaded
/// image + its path, GIF frames + current frame, feedback trail.
type RuntimeData = (Option<Buffer>, Option<PathBuf>, Option<Vec<(Buffer, u16)>>, usize, Option<dgraph::ImageRef>);

static NEXT_NODE_UID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A fresh node uid (see `EditorNodeData::uid`).
fn next_node_uid() -> u64 {
    NEXT_NODE_UID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Make sure freshly allocated uids never collide with `uid`, one that
/// came from a loaded project/snapshot.
fn reserve_node_uid(uid: u64) {
    NEXT_NODE_UID.fetch_max(uid + 1, std::sync::atomic::Ordering::Relaxed);
}

#[derive(Clone, Debug)]
pub struct EditorNodeData {
    pub template: EditorNodeTemplate,
    /// Stable per-node identity (unique for the session, saved in
    /// projects). Lets undo/redo/delete rebuild the graph from a snapshot
    /// and still hand each node back its runtime-only data -- loaded
    /// images, GIF frames, feedback trails -- without reloading or
    /// copying them.
    pub uid: u64,
    /// ImageInput only: the loaded source image.
    pub image: Option<Buffer>,
    /// ImageInput only: path, kept just to display the file name.
    pub image_path: Option<PathBuf>,
    /// ImageInput only, Phase 7: every decoded frame (plus each one's
    /// original GIF delay, in hundredths of a second) when the loaded
    /// file was a multi-frame GIF -- `None` for a plain static image.
    /// `image` above is always just whichever single frame
    /// `gif_frame_index` currently selects, so every other node keeps
    /// working with a single `Buffer` exactly as before; only the
    /// Export Animated GIF action and the frame scrubber know about
    /// this at all. Deliberately *not* saved in `ProjectFile` (same
    /// policy as the source image's own pixel data never being saved --
    /// see `project.rs`'s doc comment): reopening a project with a GIF
    /// source needs the file reloaded, same limitation a plain image
    /// source already has.
    pub gif_frames: Option<Vec<(Buffer, u16)>>,
    pub gif_frame_index: usize,
    /// ErrorDiffusion only.
    pub kernel_choice: KernelChoice,
    /// BayerPattern only.
    pub bayer_size: u32,
    /// ModulatedDiffuse only: wave period in pixels and luminance-warp
    /// strength -- see `dither_core::dither::wave::modulated_diffuse`.
    pub line_scale: f32,
    pub warp_scale: f32,
    /// Downscale only.
    pub downscale_factor: u32,
    /// UpscaleNearest only.
    pub upscale_factor: u32,
    /// Blend only: 0.0 = all of input `a`, 1.0 = all of input `b`.
    pub blend_mix: f32,
    /// Quantize only (also reuses `kernel_choice` above for its kernel).
    pub quantize_levels: u32,
    /// MathExpr only -- see `dither_core::dither::expr` for the grammar.
    pub expression: String,
    /// SolidColor only, as `[r, g, b, a]` in `0.0..=1.0`.
    pub solid_color: [f32; 4],
    /// SampleColor only: point-samples at `(sample_x, sample_y)` instead
    /// of averaging the whole image when `sample_use_point` is set.
    pub sample_use_point: bool,
    pub sample_x: f32,
    pub sample_y: f32,
    /// SampleColor only: widens the point sample from a single nearest
    /// pixel into a `(2*radius+1)`-square block average -- "pixel-chunk"
    /// extraction. `0` is the original single-pixel behavior.
    pub sample_chunk_radius: u32,
    /// Duotone only: fallback colors used whenever its `shadow`/
    /// `highlight` inputs aren't wired to something else.
    pub duotone_shadow: [f32; 4],
    pub duotone_highlight: [f32; 4],
    /// ChannelShift only: each channel's own `(dx, dy)` pixel offset.
    pub shift_r: (i32, i32),
    pub shift_g: (i32, i32),
    pub shift_b: (i32, i32),
    /// PixelSort only.
    pub pixel_sort_low: f32,
    pub pixel_sort_high: f32,
    pub pixel_sort_vertical: bool,
    /// BlockDisplace only.
    pub block_size: u32,
    pub block_max_offset: u32,
    pub block_seed: u32,
    /// NoiseOverlay only.
    pub noise_amount: f32,
    pub noise_seed: u32,
    /// Composite only.
    pub composite_mode: CompositeMode,
    /// Blur only (also reused as Sharpen's blur radius).
    pub blur_radius: u32,
    /// Sharpen only.
    pub sharpen_amount: f32,
    /// BrightnessContrast only.
    pub brightness: f32,
    pub contrast: f32,
    /// Gamma only.
    pub gamma_value: f32,
    /// HsvAdjust only.
    pub hue_shift: f32,
    pub sat_mul: f32,
    pub val_mul: f32,
    /// Vignette only.
    pub vignette_strength: f32,
    pub vignette_radius: f32,
    /// FlipRotate only.
    pub flip_rotate_mode: FlipRotateMode,
    /// Checkerboard/Gradient only: fixed output canvas size.
    pub gen_width: u32,
    pub gen_height: u32,
    /// Checkerboard only.
    pub gen_cell_size: u32,
    /// Gradient only.
    pub gen_vertical: bool,
    /// Checkerboard/Gradient/Bars only: the two colors (also reuses
    /// `gen_width`/`gen_height` above for Bars' canvas size).
    pub gen_color_a: [f32; 4],
    pub gen_color_b: [f32; 4],
    /// StripesPattern only (also reuses `bayer_size` for its grid size).
    pub stripes_angle: f32,
    pub stripes_phase: f32,
    /// StripesPattern only: repeat distance between bands and on-band
    /// width, both in cells, plus whether the output is a smooth ramp
    /// or pure black/white bands. See
    /// `dither_core::dither::patterns::stripes_matrix`. Bars also
    /// reuses `stripes_angle`/`stripes_spacing`/`stripes_thickness` for
    /// its own angle/spacing/thickness (in pixels rather than cells,
    /// but the field shape is identical and each node instance gets its
    /// own copy).
    pub stripes_spacing: u32,
    pub stripes_thickness: u32,
    pub stripes_hard_edge: bool,
    /// Bars only: anti-aliasing width in pixels for each bar edge (`0`
    /// = pure hard edge). See `dither_core::dither::generators::bars`.
    pub bars_softness: f32,
    /// Shared by every pattern-generator node (BayerPattern,
    /// ClusteredDotPattern, StripesPattern, PatternExpr,
    /// BlueNoisePattern): invert/binarize/threshold/contrast post-
    /// processing. See
    /// `dither_core::dither::patterns::apply_pattern_adjustments`.
    /// Named `pattern_*` to avoid colliding with `contrast` above
    /// (BrightnessContrast's field, a different node entirely).
    pub pattern_invert: bool,
    pub pattern_binarize: bool,
    pub pattern_threshold: f32,
    pub pattern_contrast: f32,
    /// PatternWarp/DomainWarp only (shared field name, separate node
    /// instances each get their own copy). Named `distort_*` rather than
    /// reusing `warp_scale` -- that name was already taken by
    /// ModulatedDiffuse's own field above, which caused a duplicate-
    /// field compile error the first time this round shipped.
    pub warp_amount: f32,
    pub distort_scale: f32,
    /// Scanlines only.
    pub scanline_spacing: u32,
    pub scanline_thickness: u32,
    pub scanline_strength: f32,
    pub scanline_vertical: bool,
    /// ImageToPattern only.
    pub pattern_cells_w: u32,
    pub pattern_cells_h: u32,
    /// Number only.
    pub number_value: f32,
    /// DisplaceImage only: pixel strength of the map's red/green
    /// channels' push. See `dither_core::dither::filters::displace`.
    pub displace_x_strength: f32,
    pub displace_y_strength: f32,
    /// DisplacePattern only: how far the map's local gradient pushes
    /// neighboring cells, in cells. See
    /// `dither_core::dither::patterns::displace_grid`.
    pub displace_amount: f32,
    /// ColorBalance only.
    pub cb_shadows: f32,
    pub cb_midtones: f32,
    pub cb_highlights: f32,
    /// PerspectiveSkew only.
    pub perspective_skew: f32,
    /// BitCrush only: bits kept per channel, 1..=8.
    pub bit_crush_bits: u32,
    /// Crop only: normalized rectangle corners.
    pub crop_x0: f32,
    pub crop_y0: f32,
    pub crop_x1: f32,
    pub crop_y1: f32,
    /// ThresholdHard only.
    pub threshold_value: f32,
    /// PaletteExtract/PaletteFromRegion only: how many colors to pull out.
    pub palette_size: u32,
    /// Convert only: this instance's current input/output wire types --
    /// also what its "input"/"output" ports are actually typed as right
    /// now (kept in sync by `retype_input_port`/`retype_output_port`
    /// whenever the dropdowns change).
    pub convert_from: EditorDataType,
    pub convert_to: EditorDataType,
    /// DisplaceImage/DisplacePattern only: whether the "map" port is
    /// currently typed as Pattern (true) or Image (false) -- kept in
    /// sync by `retype_input_port` the same way as `convert_from`/`to`.
    /// Mask reuses this same field/mechanism for its own switchable
    /// "mask" port (see `SetMaskIsPattern`).
    pub map_is_pattern: bool,
    /// ColorGrid only: grid spacing in pixels (also reuses
    /// `sample_chunk_radius` for the per-point averaging radius and
    /// `blend_mix` for the final opacity blend against the source
    /// image). See `dither_core::dither::color::color_grid`.
    pub color_grid_interval: u32,
    pub color_grid_brightness_mix: f32,
    /// Mask only: flips the mask (`1 - v`) before blending. See
    /// `dither_core::dither::color::mask_blend`.
    pub mask_invert: bool,
    /// Sensor only: which quantity to read. See
    /// `dither_core::dither::sensors::SensorKind`.
    pub sensor_kind: dither_core::dither::sensors::SensorKind,
    /// Sensor only: by-pixel (`<= 1`) or by-area block-averaging size.
    pub sensor_area: u32,
    /// SensorAdjust only (also reuses `blur_radius` above for its
    /// smoothing radius, and a fresh `sensor_invert` rather than
    /// `pattern_invert` -- that field's doc comments are specifically
    /// about the pattern-generator family's shared adjustments, and
    /// reusing it here would make those doc comments misleading). See
    /// `dither_core::dither::sensors::sensor_adjust`.
    pub sensor_gain: f32,
    pub sensor_gamma: f32,
    pub sensor_invert: bool,
    /// Monitor only: the min/max of whatever Modulation value last
    /// flowed through it, refreshed after every `reevaluate` from
    /// `dgraph::Graph::cached` -- `None` until it's actually been
    /// evaluated (e.g. not yet wired into the active output's chain).
    pub monitor_range: Option<(f32, f32)>,
    /// Field only: which spatial pattern, its center (`field_cx`/
    /// `field_cy`, `0..1`), orientation (`field_angle`, degrees), phase
    /// shift (`0..1`) and repeat count (`field_scale`, `>= 1`). Field
    /// reuses `gen_width`/`gen_height` above for its output size.
    pub field_kind: dither_core::dither::sensors::FieldKind,
    pub field_cx: f32,
    pub field_cy: f32,
    pub field_angle: f32,
    pub field_phase: f32,
    pub field_scale: f32,
    /// ModMath only: the op, the two per-input constant fallbacks used
    /// when a given input is left unwired, and the final blend-back
    /// amount toward input `a`.
    pub mod_op: dither_core::dither::sensors::ModOp,
    pub mod_a_const: f32,
    pub mod_b_const: f32,
    pub mod_mix: f32,
    /// The six per-variable-modulation nodes only (Gamma, Hue Rotate,
    /// Threshold Hard, Brightness/Contrast, Color Balance, Levels):
    /// whether this node's Modulation input ports are currently exposed.
    /// `false` (the default) hides them entirely -- the ports aren't even
    /// added in `build_node` -- and the node's "Modulation inputs" drawer
    /// toggles this, actually adding/removing the ports. Ignored by every
    /// other node kind (`modulation_ports()` is empty for them).
    pub show_modulation: bool,
    /// Curve node only: keyframe control points `(time, value)`, each in
    /// `[0, 1]`, kept sorted by time. Defaults to a straight 0->1 ramp.
    pub curve_points: Vec<(f32, f32)>,
    /// ContourLines only.
    pub contour_bands: u32,
    pub contour_thickness: u32,
    pub contour_invert: bool,
    /// Halftone only (angle reuses nothing; dedicated).
    pub halftone_cell: u32,
    pub halftone_angle: f32,
    pub halftone_invert: bool,
    /// ChromaticAberration only.
    pub chroma_amount: f32,
    /// Bloom only (radius reuses `blur_radius`).
    pub bloom_threshold: f32,
    pub bloom_intensity: f32,
    /// ExtractChannel only.
    pub channel_kind: dither_core::dither::effects::ChannelKind,
    /// CombineChannels only.
    pub join_mode: dither_core::dither::effects::JoinMode,
    /// BuiltinPalette only.
    pub palette_preset: dither_core::dither::palette::PalettePreset,
    /// CmykHalftone only.
    pub cmyk_cell: u32,
    /// ErrorDiffusion only: serpentine (boustrophedon) scanning.
    pub error_serpentine: bool,
    /// FlowField only.
    pub flow_spacing: u32,
    pub flow_length: f32,
    pub flow_invert: bool,
    /// AsciiDither only.
    pub ascii_cell: u32,
    pub ascii_invert: bool,
    /// JpegGlitch only.
    pub jpeg_quality: f32,
    pub jpeg_block_shift: u32,
    pub jpeg_corruption: f32,
    pub jpeg_seed: u32,
    /// LineContour only.
    pub line_spacing: u32,
    pub line_thickness: u32,
    pub line_amount: f32,
    pub line_vertical: bool,
    pub line_invert: bool,
    pub line_dot_spacing: u32,
    /// Line Contour per-line wobble: px, bump length px, speed, spikiness, seed.
    pub line_noise_amount: f32,
    pub line_noise_length: f32,
    pub line_noise_speed: f32,
    pub line_noise_spike: f32,
    pub line_noise_seed: u32,
    /// Any bypassable node: when true, this node passes its input through
    /// unchanged (see `is_bypassable` / the build bridge).
    pub bypassed: bool,
    /// Extra settings added to existing nodes (see `ext_params`).
    pub xp: [f32; 8],
    /// ASCII Dither: your own characters (empty = built-in ramp).
    pub ascii_chars: String,
    /// "Apply to" (right-click): 0 everything, else keep one colour component
    /// of the result (see `fx_extra::APPLY_TO`).
    pub apply_to: u8,
    /// The "effect mask" input has been added to this node.
    pub effect_mask_on: bool,
    /// Show the Animate / Randomise panels (right-click > Animate settings).
    pub show_drivers: bool,
    /// Effect mask (any effect node): when a mask is wired into the node's
    /// "effect mask" input, the effect only shows where the mask is white.
    pub effect_mask_invert: bool,
    pub effect_mask_feather: f32,
    pub effect_mask_amount: f32,
    /// Switch node: false = pass input A, true = pass input B.
    pub switch_use_b: bool,
    /// ToneCurve node: control points + which channel(s) to remap.
    pub tone_curve_points: Vec<(f32, f32)>,
    pub tone_channel: dither_core::dither::effects::ToneChannel,
    /// Halftone node: mark shape.
    pub halftone_shape: dither_core::dither::effects::HalftoneShape,
    /// Shared warp center (PolarCoords / Kaleidoscope / Twirl).
    pub warp_cx: f32,
    pub warp_cy: f32,
    /// PolarCoords: true = rect->polar, false = polar->rect.
    pub polar_to_polar: bool,
    /// Kaleidoscope.
    pub kaleido_segments: u32,
    pub kaleido_angle: f32,
    /// Twirl.
    pub twirl_strength: f32,
    pub twirl_radius: f32,
    /// TemporalNoise (reuses `gen_width`/`gen_height` for size).
    pub temporal_scale: u32,
    pub temporal_seed: u32,
    pub temporal_speed: f32,
    /// Feedback node: decay + mix mode, plus the (non-serialized) previous
    /// frame it echoes.
    pub feedback_decay: f32,
    pub feedback_mode: dither_core::dither::effects::FeedbackMode,
    pub feedback_prev: Option<dgraph::ImageRef>,
    /// Datamosh family: settings plus non-serialized state (previous
    /// motion-source frame, held output, bloom pair, compute capture).
    pub mosh_block: u32,
    pub mosh_search: u32,
    pub mosh_amplify: f32,
    pub mosh_residual: f32,
    pub mosh_heal: f32,
    pub mosh_start: u32,
    pub mosh_refresh: u32,
    pub mosh_prev: Option<Buffer>,
    pub mosh_held: Option<Buffer>,
    pub mosh_pair: Option<(Buffer, Buffer)>,
    pub mosh_capture: std::sync::Arc<std::sync::Mutex<dgraph::MoshCapture>>,
    /// Modulated Mix.
    pub modmix_mode: dither_core::dither::crossmod::MixMode,
    pub modmix_amount: f32,
    pub modmix_invert: bool,
    /// Signal Mod.
    pub sig_op: dither_core::dither::crossmod::SignalOp,
    pub sig_depth: f32,
    pub sig_freq: f32,
    pub sig_angle: f32,
    /// Transfer.
    pub xfer_mode: dither_core::dither::crossmod::TransferMode,
    pub xfer_amount: f32,
    pub xfer_radius: u32,
    /// LFO.
    pub lfo_shape: dither_core::dither::signals::LfoShape,
    pub lfo_rate: f32,
    pub lfo_phase: f32,
    pub lfo_duty: f32,
    pub lfo_min: f32,
    pub lfo_max: f32,
    pub lfo_seed: u32,
    /// Beat Pulse (audio itself reuses `audio_path`/`audio_env`/`audio_band`).
    pub beat_sensitivity: f32,
    pub beat_min_gap: f32,
    pub beat_use_bpm: bool,
    pub beat_bpm: f32,
    pub beat_attack: f32,
    pub beat_decay: f32,
    /// Image Stats (Motion reuses `mosh_prev`/`mosh_capture`).
    pub stats_kind: dither_core::dither::signals::StatKind,
    pub stats_gain: f32,
    pub stats_invert: bool,
    /// Time Displace; `slit_history` is runtime (previous frames, newest first).
    pub slit_mode: dither_core::dither::tape::SlitMode,
    pub slit_depth: u32,
    pub slit_block: u32,
    pub slit_smooth: bool,
    pub slit_history: Vec<std::sync::Arc<Buffer>>,
    /// VHS.
    pub vhs_bleed: f32,
    pub vhs_tracking: f32,
    pub vhs_noise: f32,
    pub vhs_wobble: f32,
    pub vhs_fade: f32,
    pub vhs_seed: u32,
    /// Image To Pattern: rank-equalize thresholds.
    pub pattern_equalize: bool,
    /// Group: the collapsed sub-graph, display name and four knobs.
    pub group_project: Option<std::sync::Arc<ProjectFile>>,
    pub group_name: String,
    pub group_knobs: [f32; 4],
    /// Group Knob: which knob (0..3) and its value outside a group.
    pub knob_index: u8,
    pub knob_value: f32,
    /// Parameter drivers: settings animated by modulation sources.
    pub drivers: Vec<ParamDriver>,
    /// Video Frame Picker: source (A/B), fixed vs offset mode, frame.
    pub picker_source_b: bool,
    pub picker_relative: bool,
    pub picker_frame: i32,
    /// Video Frame In: trim range in seconds (end 0 = to the end).
    pub video_trim_start: f32,
    pub video_trim_end: f32,
    /// Shape Mask.
    pub mask_shape: dither_core::dither::crossmod::MaskShape,
    pub mask_cx: f32,
    pub mask_cy: f32,
    pub mask_w: f32,
    pub mask_h: f32,
    pub mask_angle: f32,
    pub mask_feather: f32,
    pub shape_invert: bool,
    /// Paint Mask: brush dabs [x, y, radius, erase], brush settings, and
    /// (not saved) whether painting on the preview is active / erasing.
    pub paint_strokes: Vec<[f32; 4]>,
    pub paint_soft: f32,
    pub paint_brush: f32,
    pub paint_invert: bool,
    pub paint_active: bool,
    pub paint_erase: bool,
    /// Pixel Script expressions.
    pub script_r: String,
    pub script_g: String,
    pub script_b: String,
    /// Live Camera / Screen.
    pub live_device: String,
    pub live_w: u32,
    pub live_h: u32,
    pub live_fps: u32,
    /// Controller key (e.g. "midi:cc:1:7", "osc:/fader1").
    pub ctrl_key: String,
    /// Scan Jitter.
    pub jitter_band: u32,
    pub jitter_amount: f32,
    pub jitter_flicker: f32,
    pub jitter_hold: u32,
    pub jitter_seed: u32,
    /// Fx nodes: generic parameter block (see `fx::FxKind::params`) and text.
    pub fx: [f32; 8],
    pub fx_text: String,
    /// Palette Editor: swatches, per-swatch locks, colours to grab from the
    /// picture, bits per channel, follow the picture live.
    pub pal_colors: Vec<[f32; 4]>,
    pub pal_locks: Vec<bool>,
    pub pal_count: u32,
    pub pal_bits: u32,
    pub pal_live: bool,
    /// Settings kept fixed by "Randomise".
    pub rand_locks: Vec<String>,
    /// Node shown collapsed (settings hidden).
    pub collapsed: bool,
    /// Temporal Noise pattern (see `effects::TEMPORAL_PATTERNS`).
    pub temporal_pattern: u32,
    /// Noise node (reuses `gen_width`/`gen_height` for size).
    pub noise_kind: dither_core::dither::effects::NoiseKind,
    pub noise_scale: u32,
    pub noise_octaves: u32,
    pub noise_gen_seed: u32,
    pub noise_speed: f32,
    /// ColorRamp node: `(position 0..1, rgba 0..1)` stops, unsorted (the
    /// editor keeps indices stable while dragging; evaluation sorts).
    pub ramp_stops: Vec<(f32, [f32; 4])>,
    /// ApplyLut: source file (saved) + parsed table (runtime) + mix.
    pub lut_path: Option<PathBuf>,
    pub lut: Option<std::sync::Arc<dither_core::dither::lut::Lut>>,
    pub lut_mix: f32,
    /// AudioReactive: source file (saved), analyzed envelopes (runtime),
    /// band, gain, smoothing, floor, and whether it's the export soundtrack.
    pub audio_path: Option<PathBuf>,
    pub audio_env: Option<std::sync::Arc<dither_core::dither::audio::AudioEnvelope>>,
    pub audio_band: dither_core::dither::audio::AudioBand,
    pub audio_gain: f32,
    pub audio_smooth: f32,
    pub audio_floor: f32,
    pub audio_for_export: bool,
}

/// Custom events bubbled up from a node's inline UI (button clicks,
/// dropdown changes) that the editor screen needs to react to outside
/// of the node-drawing code itself -- e.g. opening a native file dialog
/// isn't something `bottom_ui` can safely do while mid-draw.
/// Datamosh node knobs, bundled for `EditorResponse::SetMosh`.
#[derive(Clone, Copy, Debug)]
pub struct MoshSettings {
    pub block: u32,
    pub search: u32,
    pub amplify: f32,
    pub residual: f32,
    pub heal: f32,
    pub start: u32,
    pub refresh: u32,
}

#[derive(Clone, Debug)]
pub enum EditorResponse {
    LoadImage(ene::NodeId),
    /// Phase 7: switches which decoded GIF frame is currently loaded
    /// into `image` (the index into `gif_frames`).
    SetGifFrame(ene::NodeId, usize),
    /// Phase 7: runs every one of this Image Input's decoded GIF
    /// frames through the current graph and re-encodes the results as
    /// a new animated GIF, preserving each frame's original delay.
    ExportAnimatedGif(ene::NodeId),
    SetKernel(ene::NodeId, KernelChoice),
    SetBayerSize(ene::NodeId, u32),
    SetModulatedDiffuseParams(ene::NodeId, f32, f32),
    SetDownscaleFactor(ene::NodeId, u32),
    SetUpscaleFactor(ene::NodeId, u32),
    SetBlendMix(ene::NodeId, f32),
    SetQuantizeLevels(ene::NodeId, u32),
    SetExpression(ene::NodeId, String),
    SetSolidColor(ene::NodeId, [f32; 4]),
    SetSampleParams(ene::NodeId, bool, f32, f32, u32),
    SetDuotoneColors(ene::NodeId, [f32; 4], [f32; 4]),
    SetChannelShift(ene::NodeId, (i32, i32), (i32, i32), (i32, i32)),
    SetPixelSort(ene::NodeId, f32, f32, bool),
    SetBlockDisplace(ene::NodeId, u32, u32, u32),
    SetNoiseOverlay(ene::NodeId, f32, u32),
    SetActiveOutput(ene::NodeId),
    SetCompositeMode(ene::NodeId, CompositeMode),
    SetBlur(ene::NodeId, u32),
    SetSharpen(ene::NodeId, f32, u32),
    SetBrightnessContrast(ene::NodeId, f32, f32),
    SetGamma(ene::NodeId, f32),
    SetHsvAdjust(ene::NodeId, f32, f32, f32),
    SetVignette(ene::NodeId, f32, f32),
    SetFlipRotate(ene::NodeId, FlipRotateMode),
    SetCheckerboard(ene::NodeId, u32, u32, u32, [f32; 4], [f32; 4]),
    SetGradient(ene::NodeId, u32, u32, bool, [f32; 4], [f32; 4]),
    /// width, height, angle, spacing, thickness, softness, color_a, color_b.
    SetBars(ene::NodeId, u32, u32, f32, u32, u32, f32, [f32; 4], [f32; 4]),
    SetStripesPattern(ene::NodeId, u32, f32, f32, u32, u32, bool),
    SetPatternExpr(ene::NodeId, u32, String),
    /// Shared by all 5 pattern-generator nodes: invert, binarize,
    /// threshold, contrast.
    SetPatternAdjustments(ene::NodeId, bool, bool, f32, f32),
    SetWarp(ene::NodeId, f32, f32),
    SetScanlines(ene::NodeId, u32, u32, f32, bool),
    SetPatternPreviewSize(ene::NodeId, u32, u32),
    SetImageToPatternCells(ene::NodeId, u32, u32),
    SetNumberValue(ene::NodeId, f32),
    /// kind, cx, cy, angle, phase, scale (Field reuses gen_width/height,
    /// set via the same size DragValues as the image generators).
    SetField(
        ene::NodeId,
        dither_core::dither::sensors::FieldKind,
        u32,
        u32,
        f32,
        f32,
        f32,
        f32,
        f32,
    ),
    /// op, a_const, b_const, mix.
    SetModMath(ene::NodeId, dither_core::dither::sensors::ModOp, f32, f32, f32),
    /// Round 16c: show (`true`) or hide (`false`) a per-variable-
    /// modulation node's Modulation input ports. Handled specially (like
    /// `SetConvertTypes`) because it rebuilds the node's ports directly
    /// via `add_input_param`/`remove_input_param`, not just a `user_data`
    /// field write.
    ToggleModulation(ene::NodeId, bool),
    /// Curve node: replace its keyframe control points. The `bool` is
    /// `commit` -- true means reevaluate the graph now (drag released),
    /// false means just store the points (mid-drag, no heavy reeval).
    SetCurve(ene::NodeId, Vec<(f32, f32)>, bool),
    /// bands, thickness, invert.
    SetContourLines(ene::NodeId, u32, u32, bool),
    /// cell, angle, invert.
    SetHalftone(ene::NodeId, u32, f32, dither_core::dither::effects::HalftoneShape, bool),
    /// ToneCurve: points + commit flag (same drag semantics as Curve).
    SetToneCurve(ene::NodeId, Vec<(f32, f32)>, bool),
    SetToneChannel(ene::NodeId, dither_core::dither::effects::ToneChannel),
    /// PolarCoords: to_polar, cx, cy.
    SetPolar(ene::NodeId, bool, f32, f32),
    /// Kaleidoscope: segments, angle, cx, cy.
    SetKaleidoscope(ene::NodeId, u32, f32, f32, f32),
    /// Twirl: strength, radius, cx, cy.
    SetTwirl(ene::NodeId, f32, f32, f32, f32),
    /// TemporalNoise: width, height, scale, seed, speed.
    SetTemporalNoise(ene::NodeId, u32, u32, u32, u32, f32),
    /// Feedback: decay, mode.
    SetFeedback(ene::NodeId, f32, dither_core::dither::effects::FeedbackMode),
    ResetFeedback(ene::NodeId),
    /// Noise: width, height, kind, scale, octaves, seed, speed.
    SetNoise(ene::NodeId, u32, u32, dither_core::dither::effects::NoiseKind, u32, u32, u32, f32),
    /// ColorRamp: stops + commit flag (drag = live store, release = eval).
    SetRampStops(ene::NodeId, Vec<(f32, [f32; 4])>, bool),
    /// ApplyLut: open a file dialog and load a .cube / Hald CLUT.
    LoadLut(ene::NodeId),
    SetLutMix(ene::NodeId, f32),
    LoadAudio(ene::NodeId),
    /// band, gain, smooth, floor, use-as-soundtrack.
    SetAudio(ene::NodeId, dither_core::dither::audio::AudioBand, f32, f32, f32, bool),
    SetChromaticAberration(ene::NodeId, f32),
    /// threshold, radius, intensity.
    SetBloom(ene::NodeId, f32, u32, f32),
    SetExtractChannel(ene::NodeId, dither_core::dither::effects::ChannelKind),
    SetCombineChannels(ene::NodeId, dither_core::dither::effects::JoinMode),
    SetBuiltinPalette(ene::NodeId, dither_core::dither::palette::PalettePreset),
    SetCmykHalftone(ene::NodeId, u32),
    SetErrorSerpentine(ene::NodeId, bool),
    /// spacing, length, invert.
    SetFlowField(ene::NodeId, u32, f32, bool),
    SetAsciiDither(ene::NodeId, u32, bool),
    /// quality, block_shift, corruption, seed.
    SetJpegGlitch(ene::NodeId, f32, u32, f32, u32),
    /// spacing, thickness, amount, vertical, invert, dot_spacing.
    SetLineContour(ene::NodeId, u32, u32, f32, bool, bool, u32),
    /// Line Contour wobble: [amount, length, speed, spike], seed.
    SetLineNoise(ene::NodeId, [f32; 4], u32),
    /// Toggle a node's Bypass (pass input straight through).
    SetBypass(ene::NodeId, bool),
    /// Extra settings + ASCII characters (see `ext_params`).
    SetXp(ene::NodeId, [f32; 8], String),
    /// invert, feather (px), amount
    SetEffectMask(ene::NodeId, bool, f32, f32),
    /// Switch node: false = pass A, true = pass B.
    SetSwitch(ene::NodeId, bool),
    SetDisplaceImage(ene::NodeId, f32, f32),
    SetDisplacePattern(ene::NodeId, f32),
    SetColorDither(ene::NodeId, u32, KernelChoice),
    SetPaletteExtract(ene::NodeId, u32),
    SetPaletteFromRegion(ene::NodeId, f32, f32, u32, u32),
    SetPaletteDither(ene::NodeId, u32),
    SetBlueNoise(ene::NodeId, u32, u32),
    SetHueRotate(ene::NodeId, f32),
    SetColorBalance(ene::NodeId, f32, f32, f32),
    SetMosaic(ene::NodeId, u32),
    SetKuwahara(ene::NodeId, u32),
    SetPinchBulge(ene::NodeId, f32, f32, f32, f32),
    SetRipple(ene::NodeId, f32, f32, f32, f32),
    SetSensor(ene::NodeId, dither_core::dither::sensors::SensorKind, u32),
    /// gain, gamma, smooth_radius (reuses `blur_radius`), invert.
    SetSensorAdjust(ene::NodeId, f32, f32, u32, bool),
    SetPerspectiveSkew(ene::NodeId, f32),
    SetSliceGlitch(ene::NodeId, u32, u32, u32),
    SetBitCrush(ene::NodeId, u32),
    SetVoronoiCells(ene::NodeId, u32, u32),
    SetCrop(ene::NodeId, f32, f32, f32, f32),
    SetTile(ene::NodeId, u32, u32),
    SetLevels(ene::NodeId, f32, f32, f32),
    SetThresholdHard(ene::NodeId, f32),
    SetEmboss(ene::NodeId, f32, f32),
    /// Datamosh settings / reset state / set start frame = current frame.
    SetMosh(ene::NodeId, MoshSettings),
    ResetMosh(ene::NodeId),
    SetMoshStartHere(ene::NodeId),
    SetModMix(ene::NodeId, dither_core::dither::crossmod::MixMode, f32, bool),
    SetSignalMod(ene::NodeId, dither_core::dither::crossmod::SignalOp, f32, f32, f32),
    SetTransfer(ene::NodeId, dither_core::dither::crossmod::TransferMode, f32, u32),
    /// LFO: shape, [rate, phase, duty, min, max], seed.
    SetLfo(ene::NodeId, dither_core::dither::signals::LfoShape, [f32; 5], u32),
    /// Beat Pulse: band, [sensitivity, min gap, bpm, attack, decay], use bpm.
    SetBeat(ene::NodeId, dither_core::dither::audio::AudioBand, [f32; 5], bool),
    SetStats(ene::NodeId, dither_core::dither::signals::StatKind, f32, bool),
    SetSlit(ene::NodeId, dither_core::dither::tape::SlitMode, u32, u32, bool),
    ResetSlit(ene::NodeId),
    /// VHS: [bleed, tracking, noise, wobble, fade], seed.
    SetVhs(ene::NodeId, [f32; 5], u32),
    SetPatternEqualize(ene::NodeId, bool),
    SetGroup(ene::NodeId, String, [f32; 4]),
    Ungroup(ene::NodeId),
    SetKnob(ene::NodeId, u8, f32),
    SetDrivers(ene::NodeId, Vec<ParamDriver>),
    OpenGroup(ene::NodeId),
    SetAudioExport(ene::NodeId, bool),
    /// Video Frame Picker: source B, offset mode, frame.
    SetPicker(ene::NodeId, bool, bool, i32),
    SetPickerHere(ene::NodeId),
    /// Video Frame In trim (seconds); `TrimHere(node, is_end)`.
    SetVideoTrim(ene::NodeId, f32, f32),
    SetVideoTrimHere(ene::NodeId, bool),
    /// Shape Mask: shape, [cx, cy, w, h, angle, feather], invert.
    SetMask(ene::NodeId, dither_core::dither::crossmod::MaskShape, [f32; 6], bool),
    /// Paint Mask: brush size, softness, invert, painting active, erase.
    SetPaint(ene::NodeId, f32, f32, bool, bool, bool),
    ClearPaint(ene::NodeId),
    SetScript(ene::NodeId, String, String, String),
    SetLive(ene::NodeId, String, u32, u32, u32),
    RefreshDevices,
    /// Restart a Live Camera / Screen node's capture.
    RetryLive(ene::NodeId),
    SetController(ene::NodeId, String),
    /// Video Frame In (false) / In B (true) asked to load a video.
    LoadVideoFromNode(bool),
    /// Scan Jitter: band, amount, flicker, hold, seed.
    SetJitter(ene::NodeId, u32, f32, f32, u32, u32),
    /// Fx node parameters and text.
    SetFx(ene::NodeId, [f32; 8], String),
    /// Palette Editor: swatches, locks, count, bits, live.
    SetPaletteEditor(ene::NodeId, Vec<[f32; 4]>, Vec<bool>, u32, u32, bool),
    /// Palette Editor actions: 0 shuffle, 1 from picture, 2 import, 3 export.
    PaletteAction(ene::NodeId, u8),
    RandomiseNode(ene::NodeId),
    SetRandLocks(ene::NodeId, Vec<String>),
    ToggleCollapse(ene::NodeId),
    SetTemporalPattern(ene::NodeId, u32),
    LearnController(ene::NodeId),
    /// Rebuilds a Convert node's "input"/"output" ports to new types
    /// (see `retype_input_port`/`retype_output_port`) -- unlike every
    /// other `Set*` response, this one can't be handled by just writing
    /// to `node.user_data`, since it also has to touch `graph.inputs`/
    /// `graph.outputs` directly.
    SetConvertTypes(ene::NodeId, EditorDataType, EditorDataType),
    /// Rebuilds DisplaceImage's/DisplacePattern's "map" port to Pattern
    /// (`true`) or Image (`false`). Same "touches the graph directly"
    /// shape as `SetConvertTypes`, just for one port instead of two.
    SetMapIsPattern(ene::NodeId, bool),
    /// interval, sample_radius (reused `sample_chunk_radius`), brightness_mix, opacity (reused `blend_mix`).
    SetColorGrid(ene::NodeId, u32, u32, f32, f32),
    SetMaskInvert(ene::NodeId, bool),
    /// Same idea as `SetMapIsPattern` but retypes Mask's "mask" port
    /// specifically (Displace's "map" port and Mask's "mask" port have
    /// different names, so this can't share that response).
    SetMaskIsPattern(ene::NodeId, bool),
}

impl ene::UserResponseTrait for EditorResponse {}

impl ene::NodeDataTrait for EditorNodeData {
    type Response = EditorResponse;
    type UserState = EditorUserState;
    type DataType = EditorDataType;
    type ValueType = EditorValueType;

    /// A small "(i)" hoverable label in each node's title row, showing
    /// the same one-line description the Node Library carousel already
    /// uses -- so a blurb is available by hovering a node actually
    /// placed on the canvas, not only its carousel card. `top_bar_ui` is
    /// a real hook in `NodeDataTrait` (default no-op) called right in
    /// the title row alongside the node's name, confirmed directly from
    /// `egui_node_editor`'s own source (`editor_ui.rs`'s
    /// `show_graph_node`, the title-row `ui.horizontal` block that calls
    /// `user_data.top_bar_ui(...)` between the title label and the
    /// close-button spacing).
    fn top_bar_ui(
        &self,
        ui: &mut egui::Ui,
        _node_id: ene::NodeId,
        _graph: &ene::Graph<EditorNodeData, EditorDataType, EditorValueType>,
        _user_state: &mut EditorUserState,
    ) -> Vec<ene::NodeResponse<EditorResponse, EditorNodeData>> {
        ui.label(egui::RichText::new("(i)").weak().small())
            .on_hover_text(self.template.description());
        Vec::new()
    }

    fn titlebar_color(
        &self,
        _ui: &egui::Ui,
        _node_id: ene::NodeId,
        _graph: &ene::Graph<EditorNodeData, EditorDataType, EditorValueType>,
        user_state: &mut EditorUserState,
    ) -> Option<egui::Color32> {
        Some(category_color(self.template.category(), user_state.theme))
    }

    fn bottom_ui(
        &self,
        ui: &mut egui::Ui,
        node_id: ene::NodeId,
        _graph: &ene::Graph<EditorNodeData, EditorDataType, EditorValueType>,
        user_state: &mut EditorUserState,
    ) -> Vec<ene::NodeResponse<EditorResponse, EditorNodeData>> {
        let mut responses = Vec::new();
        // The node library lays nodes out in a fixed 200 px-wide box that
        // doesn't follow the zoom, so full-width items (separators, wrapped
        // labels, headers) kept nodes the same width at every zoom while
        // everything else shrank/grew -- the "lateral stretch". Pin this
        // section's width to the zoomed size instead.
        let z = node_zoom(ui);
        ui.set_max_width(NODE_BODY_WIDTH * z);
        // Collapse toggle, output info and live thumbnail.
        ui.horizontal(|ui| {
            let label = if self.collapsed { "+ show settings" } else { "- hide" };
            if ui.small_button(label).on_hover_text("Collapse / expand this node's settings").clicked() {
                responses.push(ene::NodeResponse::User(EditorResponse::ToggleCollapse(node_id)));
            }
            if let Some(info) = user_state.node_info.get(&node_id) {
                ui.label(egui::RichText::new(info).small().weak().monospace());
            }
        });
        if let Some((tex, size)) = user_state.node_thumbs.get(&node_id) {
            let w = (NODE_BODY_WIDTH - 24.0) * z;
            let h = (w * size.y / size.x.max(1.0)).min(110.0 * z);
            ui.add(egui::Image::new((*tex, egui::vec2(w, h))).corner_radius(4));
        }
        if self.collapsed {
            return responses;
        }
        // The node library scales most spacing with the zoom but not the
        // dropdown width, so combo boxes stayed full-size and stretched the
        // node when zoomed out. Scale it here (egui's default is 100 px).
        ui.spacing_mut().combo_width = 100.0 * z;

        // Solo preview: any node that outputs an image gets a one-click
        // "Preview" button that makes it the active preview output, so you
        // can inspect any stage of the chain without wiring an Image
        // Output. (ImageOutput has its own "Preview This Output" button.)
        if self.template != EditorNodeTemplate::ImageOutput
            && self.template.ports().1.first() == Some(&"image")
            && user_state.selected.contains(&node_id)
            && ui
                .button("Preview")
                .on_hover_text("Preview this node's output (solo). Shortcut: select a node and press P. Switch back with an Image Output's Preview.")
                .clicked()
        {
            responses.push(ene::NodeResponse::User(EditorResponse::SetActiveOutput(node_id)));
        }

        // Per-node Bypass toggle: when on, this node passes its input
        // straight through (see the build bridge in `reevaluate_scaled`),
        // so you can A/B a block in or out without unwiring it. Shown only
        // on nodes it makes sense for (image transforms).
        // Bypass lives in the right-click menu; just say when it's on.
        if self.bypassed {
            ui.label(egui::RichText::new("bypassed (right-click to turn off)").small().weak());
        }
        if self.apply_to > 0 {
            let name = dither_core::dither::fx_extra::APPLY_TO.get(self.apply_to as usize).copied().unwrap_or("");
            ui.label(egui::RichText::new(format!("applies to: {name}")).small().weak());
        }

        // Extra settings added to existing nodes.
        let ext = ext_params(self.template);
        if !ext.is_empty() {
            let mut xp = self.xp;
            let mut chars = self.ascii_chars.clone();
            let mut changed = false;
            for (i, spec) in ext.iter().enumerate() {
                let r = if spec.int {
                    let mut n = xp[i].round() as i32;
                    let r = ui.add(egui::DragValue::new(&mut n).range(spec.min as i32..=spec.max as i32).prefix(format!("{} ", spec.name)));
                    if r.changed() {
                        xp[i] = n as f32;
                    }
                    r
                } else {
                    ui.add(egui::Slider::new(&mut xp[i], spec.min..=spec.max).text(spec.name))
                };
                changed |= if spec.help.is_empty() { r } else { r.on_hover_text(spec.help) }.changed();
            }
            if self.template == EditorNodeTemplate::AsciiDither {
                changed |= ui
                    .add(egui::TextEdit::singleline(&mut chars).hint_text("your characters, e.g.  .:-=+*#%@").desired_width(190.0 * z))
                    .on_hover_text("Leave empty for the built-in ramp. Letters, digits and most symbols work; they're sorted light to dark automatically.")
                    .changed();
            }
            if changed {
                responses.push(ene::NodeResponse::User(EditorResponse::SetXp(node_id, xp, chars)));
            }
        }

        // Effect mask controls, shown once a mask is wired in.
        if self.effect_mask_on && self.template.has_effect_mask() {
            let (mut inv, mut feather, mut amount) = (self.effect_mask_invert, self.effect_mask_feather, self.effect_mask_amount);
            let mut changed = false;
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Effect mask").small().strong());
                changed |= ui.checkbox(&mut inv, "invert").changed();
            });
            changed |= ui.add(egui::Slider::new(&mut feather, 0.0..=80.0).text("feather px")).changed();
            changed |= ui.add(egui::Slider::new(&mut amount, 0.0..=1.0).text("amount")).changed();
            if changed {
                responses.push(ene::NodeResponse::User(EditorResponse::SetEffectMask(node_id, inv, feather, amount)));
            }
        }

        // Parameter drivers ("animate any setting"), shown on selected nodes.
        let driver_fields = self.template.driver_fields();
        if !driver_fields.is_empty() && (self.show_drivers || !self.drivers.is_empty()) {
            let mut drivers = self.drivers.clone();
            let mut changed = false;
            egui::CollapsingHeader::new(format!("Animate settings ({})", drivers.len()))
                .id_salt(("drivers", node_id))
                .show(ui, |ui| {
                    let mut remove = None;
                    for (i, d) in drivers.iter_mut().enumerate() {
                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt(("drv_field", node_id, i))
                                .selected_text(pretty_field_for(self.template, &d.field))
                                .show_ui(ui, |ui| {
                                    for f in driver_fields {
                                        changed |= ui.selectable_value(&mut d.field, f.to_string(), pretty_field_for(self.template, f)).changed();
                                    }
                                });
                            if ui.small_button("x").clicked() {
                                remove = Some(i);
                            }
                        });
                        let src_label = user_state
                            .mod_sources
                            .iter()
                            .find(|(u, _)| *u == d.source_uid)
                            .map(|(_, l)| l.clone())
                            .unwrap_or_else(|| "(pick a source)".to_owned());
                        egui::ComboBox::from_id_salt(("drv_src", node_id, i))
                            .selected_text(src_label)
                            .show_ui(ui, |ui| {
                                for (u, l) in &user_state.mod_sources {
                                    changed |= ui.selectable_value(&mut d.source_uid, *u, l.as_str()).changed();
                                }
                            });
                        changed |= ui
                            .add(
                                egui::TextEdit::singleline(&mut d.expr)
                                    .hint_text("or a formula: sin(t*6.28)*0.5+0.5")
                                    .font(egui::TextStyle::Monospace)
                                    .desired_width(200.0 * node_zoom(ui)),
                            )
                            .on_hover_text("A formula replaces the source. t = 0..1 through the timeline, x = seconds, y = frame number. Functions: sin cos abs sqrt floor ceil min max pow clamp. The 0..1 result sweeps from 'from' to 'to'.")
                            .changed();
                        if d.keys.is_empty() {
                            ui.horizontal(|ui| {
                                changed |= ui.add(egui::DragValue::new(&mut d.min).speed(0.01).prefix("from ")).changed();
                                changed |= ui.add(egui::DragValue::new(&mut d.max).speed(0.01).prefix("to ")).changed();
                                changed |= ui
                                    .add(egui::DragValue::new(&mut d.curve).speed(0.02).range(0.1..=8.0).prefix("curve "))
                                    .on_hover_text("1 = straight. Above 1 the setting stays low longer; below 1 it rises quickly.")
                                    .changed();
                            });
                        }
                        // Keyframes: set the node's slider, move the timeline,
                        // press "Key here"; keys override the source.
                        ui.horizontal(|ui| {
                            if ui
                                .small_button("Key here")
                                .on_hover_text("Record this setting's current value at the current time. Once a setting has keyframes it follows them (linear in between) instead of the source.")
                                .clicked()
                            {
                                let val = get_driver_field(self, &d.field);
                                let t = user_state.time;
                                d.keys.retain(|(kt, _)| (kt - t).abs() > 1e-4);
                                d.keys.push((t, val));
                                d.keys.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                                changed = true;
                            }
                            if !d.keys.is_empty() && ui.small_button("Clear keys").clicked() {
                                d.keys.clear();
                                changed = true;
                            }
                            if !d.keys.is_empty() {
                                let names = ["Linear", "Ease in", "Ease out", "Ease in-out", "Hold"];
                                egui::ComboBox::from_id_salt(("drv_ease", node_id, i))
                                    .selected_text(names[(d.ease as usize).min(4)])
                                    .show_ui(ui, |ui| {
                                        for (k, n) in names.iter().enumerate() {
                                            changed |= ui.selectable_value(&mut d.ease, k as u8, *n).changed();
                                        }
                                    });
                            }
                        });
                        if !d.keys.is_empty() {
                            let zz = node_zoom(ui);
                            let (rect, _) = ui.allocate_exact_size(egui::vec2(200.0, 12.0) * zz, egui::Sense::hover());
                            let painter = ui.painter_at(rect);
                            painter.rect_filled(rect, egui::CornerRadius::same(2), egui::Color32::from_gray(25));
                            for (kt, _) in &d.keys {
                                let x = rect.left() + kt.clamp(0.0, 1.0) * rect.width();
                                painter.circle_filled(egui::pos2(x, rect.center().y), 3.0 * zz, egui::Color32::from_rgb(255, 200, 80));
                            }
                            let px = rect.left() + user_state.time.clamp(0.0, 1.0) * rect.width();
                            painter.line_segment([egui::pos2(px, rect.top()), egui::pos2(px, rect.bottom())], egui::Stroke::new(1.0_f32, egui::Color32::WHITE));
                        }
                        ui.separator();
                    }
                    if let Some(i) = remove {
                        drivers.remove(i);
                        changed = true;
                    }
                    if ui
                        .button("+ Animate a setting")
                        .on_hover_text("Drive one of this node's settings from an LFO, Beat Pulse, Curve, Audio Reactive, Image Stats or other modulation node: the setting sweeps from 'from' to 'to' as the source goes 0 -> 1.")
                        .clicked()
                    {
                        let f = driver_fields[0];
                        let cur = get_driver_field(self, f);
                        drivers.push(ParamDriver {
                            field: f.to_owned(),
                            source_uid: user_state.mod_sources.first().map(|(u, _)| *u).unwrap_or(0),
                            min: cur,
                            max: if cur == 0.0 { 1.0 } else { cur * 2.0 },
                            keys: Vec::new(),
                            ease: 0,
                            expr: String::new(),
                            curve: 1.0,
                        });
                        changed = true;
                    }
                    if user_state.mod_sources.is_empty() {
                        ui.label(
                            egui::RichText::new("Add an LFO, Beat Pulse, Curve, Audio Reactive or Image Stats node to use as a source.")
                                .weak()
                                .small(),
                        );
                    }
                });
            if changed {
                responses.push(ene::NodeResponse::User(EditorResponse::SetDrivers(node_id, drivers)));
            }
        }
        if !driver_fields.is_empty() && self.show_drivers {
            egui::CollapsingHeader::new("Randomise")
                .id_salt(("randomise", node_id))
                .show(ui, |ui| {
                    if ui
                        .button("Randomise settings")
                        .on_hover_text("Shake up this node's settings (Shift+R does all selected nodes). Locked ones stay put; Cmd/Ctrl+Z undoes.")
                        .clicked()
                    {
                        responses.push(ene::NodeResponse::User(EditorResponse::RandomiseNode(node_id)));
                    }
                    let mut locks = self.rand_locks.clone();
                    let mut lchanged = false;
                    for f in driver_fields {
                        let mut on = locks.iter().any(|l| l == f);
                        if ui.checkbox(&mut on, format!("lock {}", pretty_field_for(self.template, f))).changed() {
                            if on {
                                locks.push(f.to_string());
                            } else {
                                locks.retain(|l| l != f);
                            }
                            lchanged = true;
                        }
                    }
                    if lchanged {
                        responses.push(ene::NodeResponse::User(EditorResponse::SetRandLocks(node_id, locks)));
                    }
                });
        }

        match self.template {
            EditorNodeTemplate::ImageInput => {
                let label = self
                    .image_path
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "(no image loaded)".to_owned());
                ui.label(label);
                if ui.button("Load Image...").clicked() {
                    responses.push(ene::NodeResponse::User(EditorResponse::LoadImage(node_id)));
                }

                // Phase 7: if the loaded file was a multi-frame GIF,
                // `gif_frames` holds every decoded frame -- `image`
                // itself (used by every other node) is always just
                // whichever single frame this scrubber last selected,
                // so the rest of the graph doesn't need to know
                // anything about animation at all.
                if let Some(frames) = &self.gif_frames {
                    let mut index = self.gif_frame_index;
                    ui.horizontal(|ui| {
                        ui.label(format!("Frame {} / {}", index + 1, frames.len()));
                        if ui
                            .add(egui::Slider::new(&mut index, 0..=frames.len().saturating_sub(1)).show_value(false))
                            .changed()
                        {
                            responses.push(ene::NodeResponse::User(EditorResponse::SetGifFrame(node_id, index)));
                        }
                    });
                    ui.label(
                        egui::RichText::new(
                            "Scrub to preview how a specific frame dithers. \"Export Animated GIF\" runs \
                             every frame through this graph and re-encodes the result with the original \
                             timing.",
                        )
                        .small()
                        .weak(),
                    );
                    if ui.button("Export Animated GIF...").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::ExportAnimatedGif(node_id)));
                    }
                }
            }

            EditorNodeTemplate::ErrorDiffusion => {
                let mut choice = self.kernel_choice;
                // Step through the algorithms with < >.
                ui.horizontal(|ui| {
                    let all = KernelChoice::ALL;
                    let i = all.iter().position(|k| *k == choice).unwrap_or(0);
                    if ui.small_button("<").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::SetKernel(node_id, all[(i + all.len() - 1) % all.len()])));
                    }
                    if ui.small_button(">").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::SetKernel(node_id, all[(i + 1) % all.len()])));
                    }
                    ui.label(egui::RichText::new(format!("{}/{}", i + 1, all.len())).small().weak());
                });
                egui::ComboBox::from_id_salt(("kernel_choice", node_id))
                    .selected_text(choice.label())
                    .show_ui(ui, |ui| {
                        for candidate in KernelChoice::ALL {
                            if ui
                                .selectable_value(&mut choice, candidate, candidate.label())
                                .changed()
                            {
                                responses.push(ene::NodeResponse::User(EditorResponse::SetKernel(
                                    node_id, candidate,
                                )));
                            }
                        }
                    });
                let mut serp = self.error_serpentine;
                if ui.checkbox(&mut serp, "Serpentine").changed() {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetErrorSerpentine(node_id, serp)));
                }
            }

            EditorNodeTemplate::BayerPattern => {
                let mut size = self.bayer_size;
                egui::ComboBox::from_id_salt(("bayer_size", node_id))
                    .selected_text(format!("{size}x{size}"))
                    .show_ui(ui, |ui| {
                        for candidate in [2u32, 4, 8, 16] {
                            if ui
                                .selectable_value(&mut size, candidate, format!("{candidate}x{candidate}"))
                                .changed()
                            {
                                responses.push(ene::NodeResponse::User(EditorResponse::SetBayerSize(
                                    node_id, candidate,
                                )));
                            }
                        }
                    });
                pattern_adjustments_ui(self, ui, node_id, &mut responses);
            }

            EditorNodeTemplate::ModulatedDiffuse => {
                let mut line_scale = self.line_scale;
                let mut warp_scale = self.warp_scale;
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("Line scale");
                    changed |= ui
                        .add(egui::DragValue::new(&mut line_scale).range(0.5..=64.0).speed(0.1))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Warp scale");
                    changed |= ui
                        .add(egui::DragValue::new(&mut warp_scale).range(0.0..=8.0).speed(0.05))
                        .changed();
                });

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetModulatedDiffuseParams(
                        node_id, line_scale, warp_scale,
                    )));
                }
                modulation_drawer_ui(
                    self.show_modulation,
                    ui,
                    node_id,
                    &[("line scale", "mod_line"), ("warp scale", "mod_warp")],
                    &mut responses,
                );
            }

            EditorNodeTemplate::Downscale => {
                let mut factor = self.downscale_factor;
                if ui
                    .add(egui::DragValue::new(&mut factor).range(1..=32).prefix("Factor "))
                    .changed()
                {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetDownscaleFactor(
                        node_id, factor,
                    )));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("factor (per-time)", "mod_factor")], &mut responses);
            }

            EditorNodeTemplate::UpscaleNearest => {
                let mut factor = self.upscale_factor;
                if ui
                    .add(egui::DragValue::new(&mut factor).range(1..=32).prefix("Factor "))
                    .changed()
                {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetUpscaleFactor(
                        node_id, factor,
                    )));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("factor (per-time)", "mod_factor")], &mut responses);
            }

            EditorNodeTemplate::Blend => {
                let mut mix = self.blend_mix;
                if ui
                    .add(egui::Slider::new(&mut mix, 0.0..=1.0).text("mix (a -> b)"))
                    .changed()
                {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetBlendMix(node_id, mix)));
                }
            }

            EditorNodeTemplate::Quantize => {
                let mut choice = self.kernel_choice;
                let mut levels = self.quantize_levels;
                let mut changed = false;

                egui::ComboBox::from_id_salt(("kernel_choice", node_id))
                    .selected_text(choice.label())
                    .show_ui(ui, |ui| {
                        for candidate in KernelChoice::ALL {
                            if ui
                                .selectable_value(&mut choice, candidate, candidate.label())
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });
                ui.horizontal(|ui| {
                    ui.label("Levels");
                    changed |= ui
                        .add(egui::DragValue::new(&mut levels).range(2..=32))
                        .changed();
                });

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetKernel(node_id, choice)));
                    responses.push(ene::NodeResponse::User(EditorResponse::SetQuantizeLevels(
                        node_id, levels,
                    )));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("levels (per-time)", "mod_levels")], &mut responses);
            }

            EditorNodeTemplate::ClusteredDotPattern => {
                let mut size = self.bayer_size;
                egui::ComboBox::from_id_salt(("clustered_size", node_id))
                    .selected_text(format!("{size}x{size}"))
                    .show_ui(ui, |ui| {
                        for candidate in [2u32, 4, 6, 8, 16] {
                            if ui
                                .selectable_value(&mut size, candidate, format!("{candidate}x{candidate}"))
                                .changed()
                            {
                                responses.push(ene::NodeResponse::User(EditorResponse::SetBayerSize(
                                    node_id, candidate,
                                )));
                            }
                        }
                    });
                pattern_adjustments_ui(self, ui, node_id, &mut responses);
            }

            EditorNodeTemplate::MathExpr => {
                let mut expression = self.expression.clone();
                ui.label(egui::RichText::new("vars: l, x, y  fns: sin cos abs sqrt floor ceil min max pow clamp").small().weak());
                let response = ui.add(
                    egui::TextEdit::singleline(&mut expression)
                        .desired_width(220.0 * node_zoom(ui))
                        .hint_text("e.g. l + sin(x*20)*0.1"),
                );
                if response.changed() {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetExpression(
                        node_id, expression,
                    )));
                }
            }

            EditorNodeTemplate::SolidColor => {
                let mut color = to_color32(self.solid_color);
                if color_field(ui, (node_id, "solid"), "", &mut color) {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetSolidColor(
                        node_id,
                        from_color32(color),
                    )));
                }
            }

            EditorNodeTemplate::SampleColor => {
                let mut use_point = self.sample_use_point;
                let mut x = self.sample_x;
                let mut y = self.sample_y;
                let mut chunk_radius = self.sample_chunk_radius;
                let mut changed = false;

                changed |= ui.checkbox(&mut use_point, "Sample a point (off = average)").changed();
                if use_point {
                    ui.horizontal(|ui| {
                        ui.label("x");
                        changed |= ui.add(egui::DragValue::new(&mut x).range(0.0..=1.0).speed(0.01)).changed();
                        ui.label("y");
                        changed |= ui.add(egui::DragValue::new(&mut y).range(0.0..=1.0).speed(0.01)).changed();
                    });
                    ui.horizontal(|ui| {
                        ui.label("Chunk radius");
                        changed |= ui
                            .add(egui::DragValue::new(&mut chunk_radius).range(0..=64))
                            .changed();
                    });
                    ui.label(
                        egui::RichText::new("0 = single nearest pixel; higher averages a block \
                                              around the point instead.")
                            .small()
                            .weak(),
                    );
                }

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetSampleParams(
                        node_id, use_point, x, y, chunk_radius,
                    )));
                }
            }

            EditorNodeTemplate::DisplaceImage => {
                let mut x_strength = self.displace_x_strength;
                let mut y_strength = self.displace_y_strength;
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("X strength");
                    changed |= ui
                        .add(egui::DragValue::new(&mut x_strength).range(0.0..=200.0).speed(0.5))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Y strength");
                    changed |= ui
                        .add(egui::DragValue::new(&mut y_strength).range(0.0..=200.0).speed(0.5))
                        .changed();
                });
                ui.label(
                    egui::RichText::new("Map's red channel pushes x, green pushes y (mid-gray = no push).")
                        .small()
                        .weak(),
                );

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetDisplaceImage(
                        node_id, x_strength, y_strength,
                    )));
                }

                let mut map_is_pattern = self.map_is_pattern;
                ui.horizontal(|ui| {
                    ui.label("Map port type");
                    egui::ComboBox::from_id_salt(("map_type", node_id))
                        .selected_text(if map_is_pattern { "Pattern" } else { "Image" })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut map_is_pattern, false, "Image");
                            ui.selectable_value(&mut map_is_pattern, true, "Pattern");
                        });
                });
                if map_is_pattern != self.map_is_pattern {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetMapIsPattern(
                        node_id,
                        map_is_pattern,
                    )));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("strength (per-time)", "mod_strength")], &mut responses);
            }

            EditorNodeTemplate::DisplacePattern => {
                let mut amount = self.displace_amount;
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("Amount");
                    changed |= ui.add(egui::DragValue::new(&mut amount).range(0.0..=64.0).speed(0.1)).changed();
                });
                ui.label(
                    egui::RichText::new("Pushed by the map's local gradient, not its raw value.")
                        .small()
                        .weak(),
                );

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetDisplacePattern(node_id, amount)));
                }

                let mut map_is_pattern = self.map_is_pattern;
                ui.horizontal(|ui| {
                    ui.label("Map port type");
                    egui::ComboBox::from_id_salt(("map_type", node_id))
                        .selected_text(if map_is_pattern { "Pattern" } else { "Image" })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut map_is_pattern, false, "Image");
                            ui.selectable_value(&mut map_is_pattern, true, "Pattern");
                        });
                });
                if map_is_pattern != self.map_is_pattern {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetMapIsPattern(
                        node_id,
                        map_is_pattern,
                    )));
                }
            }

            EditorNodeTemplate::ColorDither => {
                let mut levels = self.quantize_levels;
                let mut kernel_choice = self.kernel_choice;
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("Levels/channel");
                    changed |= ui.add(egui::DragValue::new(&mut levels).range(2..=16)).changed();
                });
                egui::ComboBox::from_id_salt(("color_dither_kernel", node_id))
                    .selected_text(kernel_choice.label())
                    .show_ui(ui, |ui| {
                        for choice in KernelChoice::ALL {
                            changed |= ui
                                .selectable_value(&mut kernel_choice, choice, choice.label())
                                .changed();
                        }
                    });

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetColorDither(
                        node_id, levels, kernel_choice,
                    )));
                }
            }

            EditorNodeTemplate::Convert => {
                let mut from = self.convert_from;
                let mut to = self.convert_to;

                ui.horizontal(|ui| {
                    ui.label("From");
                    egui::ComboBox::from_id_salt(("convert_from", node_id))
                        .selected_text(from.label())
                        .show_ui(ui, |ui| {
                            for candidate in EditorDataType::ALL {
                                ui.selectable_value(&mut from, candidate, candidate.label());
                            }
                        });
                });
                ui.horizontal(|ui| {
                    ui.label("To");
                    egui::ComboBox::from_id_salt(("convert_to", node_id))
                        .selected_text(to.label())
                        .show_ui(ui, |ui| {
                            for candidate in EditorDataType::ALL {
                                ui.selectable_value(&mut to, candidate, candidate.label());
                            }
                        });
                });
                if from != self.convert_from || to != self.convert_to {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetConvertTypes(node_id, from, to)));
                }

                // The handful of conversions that need a size/count
                // reuse the same fields (and therefore the same
                // response types) other nodes already use for an
                // identically-shaped parameter, rather than adding new
                // ones -- this project's established field-reuse
                // convention.
                let needs_grid_size = matches!(from, EditorDataType::Image)
                    || matches!(to, EditorDataType::Pattern)
                    || matches!(from, EditorDataType::Color | EditorDataType::Scalar | EditorDataType::Palette)
                        && matches!(to, EditorDataType::Pattern);
                if needs_grid_size {
                    let mut cells_w = self.pattern_cells_w;
                    let mut cells_h = self.pattern_cells_h;
                    let mut changed = false;
                    ui.horizontal(|ui| {
                        ui.label("Grid size");
                        changed |= ui.add(egui::DragValue::new(&mut cells_w).range(1..=64)).changed();
                        changed |= ui.add(egui::DragValue::new(&mut cells_h).range(1..=64)).changed();
                    });
                    if changed {
                        responses.push(ene::NodeResponse::User(EditorResponse::SetImageToPatternCells(
                            node_id, cells_w, cells_h,
                        )));
                    }
                }
                let needs_render_size = matches!(to, EditorDataType::Image) && !matches!(from, EditorDataType::Image);
                if needs_render_size {
                    let mut width = self.gen_width;
                    let mut height = self.gen_height;
                    let mut changed = false;
                    ui.horizontal(|ui| {
                        ui.label("Render size");
                        changed |= ui.add(egui::DragValue::new(&mut width).range(1..=2048)).changed();
                        changed |= ui.add(egui::DragValue::new(&mut height).range(1..=2048)).changed();
                    });
                    if changed {
                        responses.push(ene::NodeResponse::User(EditorResponse::SetPatternPreviewSize(
                            node_id, width, height,
                        )));
                    }
                }
                if matches!(to, EditorDataType::Palette) {
                    let mut colors = self.palette_size;
                    let mut changed = false;
                    ui.horizontal(|ui| {
                        ui.label("Colors");
                        changed |= ui.add(egui::DragValue::new(&mut colors).range(1..=32)).changed();
                    });
                    if changed {
                        responses.push(ene::NodeResponse::User(EditorResponse::SetPaletteExtract(node_id, colors)));
                    }
                }
            }

            EditorNodeTemplate::PaletteExtract => {
                let mut colors = self.palette_size;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Colors");
                    changed |= ui.add(egui::DragValue::new(&mut colors).range(2..=32)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPaletteExtract(node_id, colors)));
                }
            }

            EditorNodeTemplate::PaletteFromRegion => {
                let mut x = self.sample_x;
                let mut y = self.sample_y;
                let mut radius = self.sample_chunk_radius;
                let mut colors = self.palette_size;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("x");
                    changed |= ui.add(egui::DragValue::new(&mut x).range(0.0..=1.0).speed(0.01)).changed();
                    ui.label("y");
                    changed |= ui.add(egui::DragValue::new(&mut y).range(0.0..=1.0).speed(0.01)).changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Radius");
                    changed |= ui.add(egui::DragValue::new(&mut radius).range(1..=200)).changed();
                    ui.label("Colors");
                    changed |= ui.add(egui::DragValue::new(&mut colors).range(2..=32)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPaletteFromRegion(
                        node_id, x, y, radius, colors,
                    )));
                }
            }

            EditorNodeTemplate::PaletteQuantize => {
                ui.label(
                    egui::RichText::new("Wire an Image and a Palette (e.g. from Palette Extract).")
                        .small()
                        .weak(),
                );
            }

            EditorNodeTemplate::PaletteDither => {
                let mut matrix_size = self.bayer_size;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Matrix size");
                    changed |= ui.add(egui::DragValue::new(&mut matrix_size).range(2..=8)).changed();
                });
                ui.label(
                    egui::RichText::new("Wire an Image and a Palette. Simplified/greedy Yliluoma-style dither.")
                        .small()
                        .weak(),
                );
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPaletteDither(node_id, matrix_size)));
                }
            }

            EditorNodeTemplate::BlueNoisePattern => {
                let mut size = self.bayer_size;
                let mut seed = self.block_seed;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Size");
                    changed |= ui.add(egui::DragValue::new(&mut size).range(2..=64)).changed();
                    ui.label("Seed");
                    changed |= ui.add(egui::DragValue::new(&mut seed).range(0..=9999)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetBlueNoise(node_id, size, seed)));
                }
                pattern_adjustments_ui(self, ui, node_id, &mut responses);
            }

            EditorNodeTemplate::HueRotate => {
                let mut degrees = self.hue_shift;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut degrees, -180.0..=180.0).text("degrees")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetHueRotate(node_id, degrees)));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("degrees", "modulation")], &mut responses);
            }

            EditorNodeTemplate::ColorBalance => {
                let mut shadows = self.cb_shadows;
                let mut midtones = self.cb_midtones;
                let mut highlights = self.cb_highlights;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut shadows, -1.0..=1.0).text("shadows")).changed();
                changed |= ui.add(egui::Slider::new(&mut midtones, -1.0..=1.0).text("midtones")).changed();
                changed |= ui.add(egui::Slider::new(&mut highlights, -1.0..=1.0).text("highlights")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetColorBalance(
                        node_id, shadows, midtones, highlights,
                    )));
                }
                modulation_drawer_ui(
                    self.show_modulation,
                    ui,
                    node_id,
                    &[
                        ("shadows", "mod_shadows"),
                        ("midtones", "mod_midtones"),
                        ("highlights", "mod_highlights"),
                    ],
                    &mut responses,
                );
            }

            EditorNodeTemplate::Mosaic => {
                let mut cell_size = self.gen_cell_size;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Cell size");
                    changed |= ui.add(egui::DragValue::new(&mut cell_size).range(2..=128)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetMosaic(node_id, cell_size)));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("cell size (per-time)", "mod_cell")], &mut responses);
            }

            EditorNodeTemplate::Kuwahara => {
                let mut radius = self.blur_radius;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Radius");
                    changed |= ui.add(egui::DragValue::new(&mut radius).range(1..=12)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetKuwahara(node_id, radius)));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("radius (per-time)", "mod_radius")], &mut responses);
            }

            EditorNodeTemplate::PinchBulge => {
                let mut strength = self.warp_amount;
                let mut radius = self.vignette_radius;
                let mut cx = self.sample_x;
                let mut cy = self.sample_y;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut strength, -1.0..=1.0).text("strength")).changed();
                changed |= ui.add(egui::Slider::new(&mut radius, 0.05..=1.0).text("radius")).changed();
                ui.horizontal(|ui| {
                    ui.label("center x");
                    changed |= ui.add(egui::DragValue::new(&mut cx).range(0.0..=1.0).speed(0.01)).changed();
                    ui.label("center y");
                    changed |= ui.add(egui::DragValue::new(&mut cy).range(0.0..=1.0).speed(0.01)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPinchBulge(
                        node_id, strength, radius, cx, cy,
                    )));
                }
            }

            EditorNodeTemplate::Ripple => {
                let mut amplitude = self.warp_amount;
                let mut wavelength = self.distort_scale.max(1.0) * 100.0;
                let mut cx = self.sample_x;
                let mut cy = self.sample_y;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut amplitude, 0.0..=60.0).text("amplitude")).changed();
                changed |= ui.add(egui::Slider::new(&mut wavelength, 4.0..=400.0).text("wavelength")).changed();
                ui.horizontal(|ui| {
                    ui.label("center x");
                    changed |= ui.add(egui::DragValue::new(&mut cx).range(0.0..=1.0).speed(0.01)).changed();
                    ui.label("center y");
                    changed |= ui.add(egui::DragValue::new(&mut cy).range(0.0..=1.0).speed(0.01)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetRipple(
                        node_id, amplitude, wavelength, cx, cy,
                    )));
                }
            }

            EditorNodeTemplate::Sensor => {
                let mut kind = self.sensor_kind;
                let mut area = self.sensor_area;
                let mut changed = false;
                egui::ComboBox::from_id_salt(("sensor_kind", node_id))
                    .selected_text(kind.label())
                    .show_ui(ui, |ui| {
                        for k in dither_core::dither::sensors::SensorKind::ALL {
                            if ui.selectable_label(kind == k, k.label()).clicked() {
                                kind = k;
                                changed = true;
                            }
                        }
                    });
                ui.horizontal(|ui| {
                    ui.label("area (1 = per-pixel)");
                    changed |= ui.add(egui::DragValue::new(&mut area).range(1..=64)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetSensor(node_id, kind, area)));
                }
            }

            EditorNodeTemplate::SensorAdjust => {
                let mut gain = self.sensor_gain;
                let mut gamma = self.sensor_gamma;
                let mut smooth_radius = self.blur_radius;
                let mut invert = self.sensor_invert;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut gain, 0.0..=4.0).text("gain")).changed();
                changed |= ui.add(egui::Slider::new(&mut gamma, 0.1..=4.0).text("gamma")).changed();
                ui.horizontal(|ui| {
                    ui.label("smooth radius");
                    changed |= ui.add(egui::DragValue::new(&mut smooth_radius).range(0..=32)).changed();
                });
                changed |= ui.checkbox(&mut invert, "invert").changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetSensorAdjust(
                        node_id,
                        gain,
                        gamma,
                        smooth_radius,
                        invert,
                    )));
                }
            }

            EditorNodeTemplate::Monitor => {
                match self.monitor_range {
                    Some((min, max)) => {
                        ui.label(format!("min: {min:.3}"));
                        ui.label(format!("max: {max:.3}"));
                    }
                    None => {
                        ui.label(egui::RichText::new("(not evaluated)").weak());
                    }
                }
            }

            EditorNodeTemplate::Field => {
                let mut kind = self.field_kind;
                let mut width = self.gen_width;
                let mut height = self.gen_height;
                let mut cx = self.field_cx;
                let mut cy = self.field_cy;
                let mut angle = self.field_angle;
                let mut phase = self.field_phase;
                let mut scale = self.field_scale;
                let mut changed = false;
                egui::ComboBox::from_id_salt(("field_kind", node_id))
                    .selected_text(kind.label())
                    .show_ui(ui, |ui| {
                        for k in dither_core::dither::sensors::FieldKind::ALL {
                            if ui.selectable_label(kind == k, k.label()).clicked() {
                                kind = k;
                                changed = true;
                            }
                        }
                    });
                ui.horizontal(|ui| {
                    ui.label("Size");
                    changed |= ui.add(egui::DragValue::new(&mut width).range(1..=4096)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut height).range(1..=4096)).changed();
                });
                changed |= ui.add(egui::Slider::new(&mut angle, 0.0..=360.0).text("angle")).changed();
                changed |= ui.add(egui::Slider::new(&mut phase, 0.0..=1.0).text("phase")).changed();
                changed |= ui.add(egui::Slider::new(&mut scale, 0.1..=8.0).text("scale")).changed();
                ui.horizontal(|ui| {
                    ui.label("center");
                    changed |= ui.add(egui::Slider::new(&mut cx, 0.0..=1.0)).changed();
                    changed |= ui.add(egui::Slider::new(&mut cy, 0.0..=1.0)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetField(
                        node_id, kind, width, height, cx, cy, angle, phase, scale,
                    )));
                }
            }

            EditorNodeTemplate::ModMath => {
                let mut op = self.mod_op;
                let mut a_const = self.mod_a_const;
                let mut b_const = self.mod_b_const;
                let mut mix = self.mod_mix;
                let mut changed = false;
                egui::ComboBox::from_id_salt(("mod_op", node_id))
                    .selected_text(op.label())
                    .show_ui(ui, |ui| {
                        for candidate in dither_core::dither::sensors::ModOp::ALL {
                            if ui.selectable_label(op == candidate, candidate.label()).clicked() {
                                op = candidate;
                                changed = true;
                            }
                        }
                    });
                ui.label(egui::RichText::new("constants used when an input is unwired").small().weak());
                changed |= ui.add(egui::Slider::new(&mut a_const, 0.0..=1.0).text("a const")).changed();
                changed |= ui.add(egui::Slider::new(&mut b_const, 0.0..=1.0).text("b const")).changed();
                changed |= ui.add(egui::Slider::new(&mut mix, 0.0..=1.0).text("mix")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetModMath(
                        node_id, op, a_const, b_const, mix,
                    )));
                }
            }

            EditorNodeTemplate::PerspectiveSkew => {
                let mut skew = self.perspective_skew;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut skew, -1.0..=1.0).text("skew")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPerspectiveSkew(node_id, skew)));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("skew (per-time)", "mod_skew")], &mut responses);
            }

            EditorNodeTemplate::SliceGlitch => {
                let mut slice_height = self.block_size;
                let mut max_offset = self.block_max_offset;
                let mut seed = self.block_seed;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Slice height");
                    changed |= ui.add(egui::DragValue::new(&mut slice_height).range(1..=200)).changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Max offset");
                    changed |= ui.add(egui::DragValue::new(&mut max_offset).range(0..=400)).changed();
                    ui.label("Seed");
                    changed |= ui.add(egui::DragValue::new(&mut seed).range(0..=9999)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetSliceGlitch(
                        node_id,
                        slice_height,
                        max_offset,
                        seed,
                    )));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("max offset (per-time)", "mod_offset")], &mut responses);
            }

            EditorNodeTemplate::BitCrush => {
                let mut bits = self.bit_crush_bits;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Bits/channel");
                    changed |= ui.add(egui::DragValue::new(&mut bits).range(1..=8)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetBitCrush(node_id, bits)));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("bits", "mod_bits")], &mut responses);
            }

            EditorNodeTemplate::VoronoiCells => {
                let mut cell_count = self.pattern_cells_w;
                let mut seed = self.block_seed;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Cells");
                    changed |= ui.add(egui::DragValue::new(&mut cell_count).range(2..=500)).changed();
                    ui.label("Seed");
                    changed |= ui.add(egui::DragValue::new(&mut seed).range(0..=9999)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetVoronoiCells(
                        node_id, cell_count, seed,
                    )));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("cells (per-time)", "mod_cells")], &mut responses);
            }

            EditorNodeTemplate::Crop => {
                let mut x0 = self.crop_x0;
                let mut y0 = self.crop_y0;
                let mut x1 = self.crop_x1;
                let mut y1 = self.crop_y1;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("x0");
                    changed |= ui.add(egui::DragValue::new(&mut x0).range(0.0..=1.0).speed(0.01)).changed();
                    ui.label("y0");
                    changed |= ui.add(egui::DragValue::new(&mut y0).range(0.0..=1.0).speed(0.01)).changed();
                });
                ui.horizontal(|ui| {
                    ui.label("x1");
                    changed |= ui.add(egui::DragValue::new(&mut x1).range(0.0..=1.0).speed(0.01)).changed();
                    ui.label("y1");
                    changed |= ui.add(egui::DragValue::new(&mut y1).range(0.0..=1.0).speed(0.01)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetCrop(node_id, x0, y0, x1, y1)));
                }
            }

            EditorNodeTemplate::Tile => {
                let mut repeat_x = self.pattern_cells_w;
                let mut repeat_y = self.pattern_cells_h;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Repeat x");
                    changed |= ui.add(egui::DragValue::new(&mut repeat_x).range(1..=10)).changed();
                    ui.label("Repeat y");
                    changed |= ui.add(egui::DragValue::new(&mut repeat_y).range(1..=10)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetTile(node_id, repeat_x, repeat_y)));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("repeat (per-time)", "mod_repeat")], &mut responses);
            }

            EditorNodeTemplate::Levels => {
                let mut black_point = self.brightness.clamp(0.0, 1.0);
                let mut white_point = self.contrast.clamp(0.0, 1.0).max(black_point + 0.01);
                let mut gamma = self.gamma_value;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut black_point, 0.0..=1.0).text("black point")).changed();
                changed |= ui.add(egui::Slider::new(&mut white_point, 0.0..=1.0).text("white point")).changed();
                changed |= ui.add(egui::Slider::new(&mut gamma, 0.1..=4.0).text("gamma")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetLevels(
                        node_id,
                        black_point,
                        white_point,
                        gamma,
                    )));
                }
                modulation_drawer_ui(
                    self.show_modulation,
                    ui,
                    node_id,
                    &[("black point", "mod_black"), ("white point", "mod_white"), ("gamma", "mod_gamma")],
                    &mut responses,
                );
            }

            EditorNodeTemplate::ThresholdHard => {
                let mut threshold = self.threshold_value;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut threshold, 0.0..=1.0).text("threshold")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetThresholdHard(node_id, threshold)));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("threshold", "modulation")], &mut responses);
            }

            EditorNodeTemplate::Datamosh
            | EditorNodeTemplate::DatamoshTransition
            | EditorNodeTemplate::MotionSmear
            | EditorNodeTemplate::DatamoshBloom
            | EditorNodeTemplate::MotionTransfer => {
                let mut st = MoshSettings {
                    block: self.mosh_block,
                    search: self.mosh_search,
                    amplify: self.mosh_amplify,
                    residual: self.mosh_residual,
                    heal: self.mosh_heal,
                    start: self.mosh_start,
                    refresh: self.mosh_refresh,
                };
                let mut changed = false;
                changed |= ui
                    .add(egui::Slider::new(&mut st.block, 4..=64).text("block size"))
                    .on_hover_text("Motion block size in pixels. Big = chunky codec blocks, small = finer motion (slower).")
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut st.search, 0..=48).text("search range"))
                    .on_hover_text("How far (pixels) to look for each block's motion. Raise for fast movement.")
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut st.amplify, 0.0..=4.0).text("amplify"))
                    .on_hover_text("Multiplies the motion each frame. >1 exaggerates the smear.")
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut st.residual, 0.0..=1.0).text("residual"))
                    .on_hover_text("0 = pure mosh. Higher adds back the codec 'difference' so real detail bleeds through.")
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut st.heal, 0.0..=0.5).text("heal"))
                    .on_hover_text("Blend toward the real frame each step, so the mosh slowly recovers.")
                    .changed();
                ui.horizontal(|ui| {
                    ui.label("start frame");
                    changed |= ui
                        .add(egui::DragValue::new(&mut st.start).range(0..=1_000_000))
                        .on_hover_text("Frames before this pass through untouched; at this frame the keyframe is taken, then moshing begins.")
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("new keyframe every");
                    changed |= ui
                        .add(egui::DragValue::new(&mut st.refresh).range(0..=10_000).suffix(" frames"))
                        .on_hover_text("Take a fresh keyframe (I-frame) every N frames so the mosh resets and melts again. 0 = only once. \
                                        Or wire a Beat Pulse / Controller into 'trigger' to reset on the beat.")
                        .changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetMosh(node_id, st)));
                }
                ui.horizontal(|ui| {
                    if ui.button("Start here").on_hover_text("Set the start frame to the current working frame.").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::SetMoshStartHere(node_id)));
                    }
                    if ui.button("Reset").on_hover_text("Drop the held picture: the next frame becomes a fresh keyframe.").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::ResetMosh(node_id)));
                    }
                });
                let hint = match self.template {
                    EditorNodeTemplate::DatamoshTransition => "Wire the picture to melt into the 'keyframe' port.",
                    EditorNodeTemplate::MotionTransfer => "Wire the clip whose motion you want into 'motion'.",
                    _ => "Advances per frame: scrub or render the video.",
                };
                ui.label(egui::RichText::new(hint).weak().small());
            }

            EditorNodeTemplate::ModMix => {
                let mut mode = self.modmix_mode;
                let mut amount = self.modmix_amount;
                let mut invert = self.modmix_invert;
                let mut changed = false;
                egui::ComboBox::from_id_salt(("modmix_mode", node_id))
                    .selected_text(mode.label())
                    .show_ui(ui, |ui| {
                        for cand in dither_core::dither::crossmod::MixMode::ALL {
                            changed |= ui.selectable_value(&mut mode, cand, cand.label()).changed();
                        }
                    });
                changed |= ui.add(egui::Slider::new(&mut amount, 0.0..=1.0).text("amount")).changed();
                changed |= ui.checkbox(&mut invert, "Invert mask").changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetModMix(node_id, mode, amount, invert)));
                }
            }

            EditorNodeTemplate::SignalMod => {
                use dither_core::dither::crossmod::SignalOp;
                let mut op = self.sig_op;
                let mut depth = self.sig_depth;
                let mut freq = self.sig_freq;
                let mut angle = self.sig_angle;
                let mut changed = false;
                egui::ComboBox::from_id_salt(("sig_op", node_id))
                    .selected_text(op.label())
                    .show_ui(ui, |ui| {
                        for cand in SignalOp::ALL {
                            changed |= ui.selectable_value(&mut op, cand, cand.label()).changed();
                        }
                    });
                changed |= ui.add(egui::Slider::new(&mut depth, 0.0..=1.0).text("depth")).changed();
                if matches!(op, SignalOp::Fm | SignalOp::Interference | SignalOp::Heterodyne) {
                    changed |= ui.add(egui::Slider::new(&mut freq, 0.25..=32.0).logarithmic(true).text("frequency")).changed();
                }
                if op == SignalOp::Fm {
                    changed |= ui.add(egui::Slider::new(&mut angle, 0.0..=360.0).text("direction")).changed();
                }
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetSignalMod(node_id, op, depth, freq, angle)));
                }
            }

            EditorNodeTemplate::Transfer => {
                use dither_core::dither::crossmod::TransferMode;
                let mut mode = self.xfer_mode;
                let mut amount = self.xfer_amount;
                let mut radius = self.xfer_radius;
                let mut changed = false;
                egui::ComboBox::from_id_salt(("xfer_mode", node_id))
                    .selected_text(mode.label())
                    .show_ui(ui, |ui| {
                        for cand in TransferMode::ALL {
                            changed |= ui.selectable_value(&mut mode, cand, cand.label()).changed();
                        }
                    });
                changed |= ui.add(egui::Slider::new(&mut amount, 0.0..=2.0).text("amount")).changed();
                if mode == TransferMode::DetailFromB {
                    changed |= ui.add(egui::Slider::new(&mut radius, 1..=32).text("detail radius")).changed();
                }
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetTransfer(node_id, mode, amount, radius)));
                }
            }

            EditorNodeTemplate::Lfo => {
                use dither_core::dither::signals::LfoShape;
                let mut shape = self.lfo_shape;
                let mut v = [self.lfo_rate, self.lfo_phase, self.lfo_duty, self.lfo_min, self.lfo_max];
                let mut seed = self.lfo_seed;
                let mut changed = false;
                egui::ComboBox::from_id_salt(("lfo_shape", node_id))
                    .selected_text(shape.label())
                    .show_ui(ui, |ui| {
                        for cand in LfoShape::ALL {
                            changed |= ui.selectable_value(&mut shape, cand, cand.label()).changed();
                        }
                    });
                changed |= ui
                    .add(egui::Slider::new(&mut v[0], 0.01..=20.0).logarithmic(true).text("rate (Hz)"))
                    .on_hover_text("Cycles per second of timeline time.")
                    .changed();
                changed |= ui.add(egui::Slider::new(&mut v[1], 0.0..=1.0).text("phase")).changed();
                if shape == LfoShape::Square {
                    changed |= ui.add(egui::Slider::new(&mut v[2], 0.0..=1.0).text("duty")).changed();
                }
                changed |= ui.add(egui::Slider::new(&mut v[3], 0.0..=1.0).text("min")).changed();
                changed |= ui.add(egui::Slider::new(&mut v[4], 0.0..=1.0).text("max")).changed();
                if matches!(shape, LfoShape::SampleHold | LfoShape::SmoothRandom) {
                    changed |= ui.add(egui::DragValue::new(&mut seed).prefix("Seed ")).changed();
                }
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetLfo(node_id, shape, v, seed)));
                }
            }

            EditorNodeTemplate::BeatPulse => {
                let mut band = self.audio_band;
                let mut v = [self.beat_sensitivity, self.beat_min_gap, self.beat_bpm, self.beat_attack, self.beat_decay];
                let mut use_bpm = self.beat_use_bpm;
                let mut changed = false;
                changed |= ui.checkbox(&mut use_bpm, "Metronome (BPM) instead of audio").changed();
                if use_bpm {
                    ui.horizontal(|ui| {
                        ui.label("BPM");
                        changed |= ui.add(egui::DragValue::new(&mut v[2]).range(20.0..=400.0).speed(0.5)).changed();
                    });
                } else {
                    let name = self
                        .audio_path
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "(no audio loaded)".to_owned());
                    ui.label(name);
                    ui.horizontal(|ui| {
                        if ui.button("Load Audio...").clicked() {
                            responses.push(ene::NodeResponse::User(EditorResponse::LoadAudio(node_id)));
                        }
                        let mut exp = self.audio_for_export;
                        if ui
                            .checkbox(&mut exp, "Soundtrack")
                            .on_hover_text("Use this audio as the soundtrack of rendered videos/animations.")
                            .changed()
                        {
                            responses.push(ene::NodeResponse::User(EditorResponse::SetAudioExport(node_id, exp)));
                        }
                    });
                    if self.audio_path.is_none() {
                        ui.label(egui::RichText::new("No file: uses the Video panel soundtrack, if set.").weak().small());
                    }
                    egui::ComboBox::from_id_salt(("beat_band", node_id))
                        .selected_text(band.label())
                        .show_ui(ui, |ui| {
                            for cand in dither_core::dither::audio::AudioBand::ALL {
                                changed |= ui.selectable_value(&mut band, cand, cand.label()).changed();
                            }
                        });
                    changed |= ui
                        .add(egui::Slider::new(&mut v[0], 0.0..=1.0).text("sensitivity"))
                        .on_hover_text("Higher catches quieter hits.")
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(&mut v[1], 0.03..=1.0).text("min gap (s)"))
                        .on_hover_text("Shortest time between two beats.")
                        .changed();
                }
                changed |= ui.add(egui::Slider::new(&mut v[3], 0.0..=0.5).text("attack (s)")).changed();
                changed |= ui.add(egui::Slider::new(&mut v[4], 0.02..=2.0).logarithmic(true).text("decay (s)")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetBeat(node_id, band, v, use_bpm)));
                }
            }

            EditorNodeTemplate::ImageStats => {
                use dither_core::dither::signals::StatKind;
                let mut kind = self.stats_kind;
                let mut gain = self.stats_gain;
                let mut invert = self.stats_invert;
                let mut changed = false;
                egui::ComboBox::from_id_salt(("stats_kind", node_id))
                    .selected_text(kind.label())
                    .show_ui(ui, |ui| {
                        for cand in StatKind::ALL {
                            changed |= ui.selectable_value(&mut kind, cand, cand.label()).changed();
                        }
                    });
                changed |= ui.add(egui::Slider::new(&mut gain, 0.0..=10.0).text("gain")).changed();
                changed |= ui.checkbox(&mut invert, "Invert").changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetStats(node_id, kind, gain, invert)));
                }
                if kind == StatKind::Motion {
                    ui.label(egui::RichText::new("Motion updates as you scrub or render.").weak().small());
                }
            }

            EditorNodeTemplate::TimeDisplace => {
                use dither_core::dither::tape::SlitMode;
                let mut mode = self.slit_mode;
                let mut depth = self.slit_depth;
                let mut block = self.slit_block;
                let mut smooth = self.slit_smooth;
                let mut changed = false;
                egui::ComboBox::from_id_salt(("slit_mode", node_id))
                    .selected_text(mode.label())
                    .show_ui(ui, |ui| {
                        for cand in SlitMode::ALL {
                            changed |= ui.selectable_value(&mut mode, cand, cand.label()).changed();
                        }
                    });
                changed |= ui
                    .add(egui::Slider::new(&mut depth, 2..=64).text("frames"))
                    .on_hover_text("How far back in time it reaches. Each frame of history uses memory (about 8 MB per 1080p frame).")
                    .changed();
                if mode == SlitMode::Blocks {
                    changed |= ui.add(egui::Slider::new(&mut block, 4..=256).text("block size")).changed();
                }
                changed |= ui.checkbox(&mut smooth, "Blend between frames").changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetSlit(node_id, mode, depth, block, smooth)));
                }
                ui.horizontal(|ui| {
                    let stored = self.slit_history.len();
                    let capped = stored > 0
                        && stored + 1 < self.slit_depth as usize
                        && self.slit_history[0].pixels.len() * (stored + 1) > 1_400_000_000;
                    let note = if capped { " (memory-capped)" } else { "" };
                    ui.label(egui::RichText::new(format!("{stored} frames stored{note}")).weak().small());
                    if ui.small_button("Reset").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::ResetSlit(node_id)));
                    }
                });
            }

            EditorNodeTemplate::Vhs => {
                let mut v = [self.vhs_bleed, self.vhs_tracking, self.vhs_noise, self.vhs_wobble, self.vhs_fade];
                let mut seed = self.vhs_seed;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut v[0], 0.0..=20.0).text("colour bleed")).changed();
                changed |= ui.add(egui::Slider::new(&mut v[1], 0.0..=1.0).text("tracking")).changed();
                changed |= ui.add(egui::Slider::new(&mut v[2], 0.0..=1.0).text("noise")).changed();
                changed |= ui.add(egui::Slider::new(&mut v[3], 0.0..=1.0).text("wobble")).changed();
                changed |= ui.add(egui::Slider::new(&mut v[4], 0.0..=1.0).text("fade")).changed();
                changed |= ui.add(egui::DragValue::new(&mut seed).prefix("Seed ")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetVhs(node_id, v, seed)));
                }
            }

            EditorNodeTemplate::Group => {
                let mut name = self.group_name.clone();
                let mut knobs = self.group_knobs;
                let mut changed = false;
                changed |= ui.add(egui::TextEdit::singleline(&mut name).desired_width(160.0 * node_zoom(ui))).changed();
                for (i, k) in knobs.iter_mut().enumerate() {
                    changed |= ui.add(egui::Slider::new(k, 0.0..=1.0).text(format!("knob {}", i + 1))).changed();
                }
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetGroup(node_id, name, knobs)));
                }
                let count = self.group_project.as_ref().map(|p| p.nodes.len()).unwrap_or(0);
                ui.label(egui::RichText::new(format!("{count} nodes inside")).weak().small());
                if ui
                    .button("Open")
                    .on_hover_text("Edit the inside of this group on the canvas (Esc / Back to parent to return).")
                    .clicked()
                {
                    responses.push(ene::NodeResponse::User(EditorResponse::OpenGroup(node_id)));
                }
                if ui
                    .button("Ungroup")
                    .on_hover_text("Put the nodes back on the canvas to edit them (Cmd/Ctrl+Shift+G). Select them and press Cmd/Ctrl+G to group again.")
                    .clicked()
                {
                    responses.push(ene::NodeResponse::User(EditorResponse::Ungroup(node_id)));
                }
            }

            EditorNodeTemplate::GroupKnob => {
                let mut idx = self.knob_index;
                let mut value = self.knob_value;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("knob");
                    for i in 0..4u8 {
                        changed |= ui.selectable_value(&mut idx, i, format!("{}", i + 1)).changed();
                    }
                });
                changed |= ui
                    .add(egui::Slider::new(&mut value, 0.0..=1.0).text("value"))
                    .on_hover_text("Used when this node isn't inside a group.")
                    .changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetKnob(node_id, idx, value)));
                }
            }

            EditorNodeTemplate::GroupInputA | EditorNodeTemplate::GroupInputB | EditorNodeTemplate::GroupOutput => {
                ui.label(egui::RichText::new("Group boundary (used inside a group).").weak().small());
            }

            EditorNodeTemplate::Emboss => {
                let mut strength = self.sharpen_amount;
                let mut angle = self.stripes_angle;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut strength, 0.0..=5.0).text("strength")).changed();
                changed |= ui.add(egui::Slider::new(&mut angle, 0.0..=360.0).text("angle")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetEmboss(node_id, strength, angle)));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("strength", "mod_strength")], &mut responses);
            }

            EditorNodeTemplate::Duotone => {
                let mut shadow = to_color32(self.duotone_shadow);
                let mut highlight = to_color32(self.duotone_highlight);
                let mut changed = false;

                changed |= color_field(ui, (node_id, "shadow"), "Shadow", &mut shadow);
                changed |= color_field(ui, (node_id, "highlight"), "Highlight", &mut highlight);
                ui.label(
                    egui::RichText::new("Wire a color into the shadow/highlight ports to override these.")
                        .small()
                        .weak(),
                );

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetDuotoneColors(
                        node_id,
                        from_color32(shadow),
                        from_color32(highlight),
                    )));
                }
            }

            EditorNodeTemplate::ColorGrid => {
                let mut interval = self.color_grid_interval;
                let mut sample_radius = self.sample_chunk_radius;
                let mut brightness_mix = self.color_grid_brightness_mix;
                let mut opacity = self.blend_mix;
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("Interval");
                    changed |= ui
                        .add(egui::DragValue::new(&mut interval).range(1..=512).prefix("px "))
                        .changed();
                    ui.label("Sample radius");
                    changed |= ui.add(egui::DragValue::new(&mut sample_radius).range(0..=128)).changed();
                });
                changed |= ui
                    .add(egui::Slider::new(&mut brightness_mix, 0.0..=1.0).text("brightness mix"))
                    .changed();
                changed |= ui.add(egui::Slider::new(&mut opacity, 0.0..=1.0).text("opacity")).changed();
                ui.label(
                    egui::RichText::new(
                        "Samples color every `interval` px (averaged over `sample radius`), then recolors \
                         each area with its sampled color, darkened/lightened by that area's own source \
                         brightness (\"brightness mix\"), and blended back against the original by \"opacity\".",
                    )
                    .small()
                    .weak(),
                );

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetColorGrid(
                        node_id,
                        interval,
                        sample_radius,
                        brightness_mix,
                        opacity,
                    )));
                }
                modulation_drawer_ui(
                    self.show_modulation,
                    ui,
                    node_id,
                    &[("brightness mix", "mod_mix"), ("opacity", "mod_opacity")],
                    &mut responses,
                );
            }

            EditorNodeTemplate::Mask => {
                let mut invert = self.mask_invert;
                let mut changed = false;
                changed |= ui.checkbox(&mut invert, "Invert mask").changed();
                ui.label(
                    egui::RichText::new(
                        "Bright mask = image b, dark mask = image a, gray = blended between them.",
                    )
                    .small()
                    .weak(),
                );
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetMaskInvert(node_id, invert)));
                }

                let mut mask_is_pattern = self.map_is_pattern;
                ui.horizontal(|ui| {
                    ui.label("Mask port type");
                    egui::ComboBox::from_id_salt(("mask_type", node_id))
                        .selected_text(if mask_is_pattern { "Pattern" } else { "Image" })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut mask_is_pattern, false, "Image");
                            ui.selectable_value(&mut mask_is_pattern, true, "Pattern");
                        });
                });
                if mask_is_pattern != self.map_is_pattern {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetMaskIsPattern(
                        node_id,
                        mask_is_pattern,
                    )));
                }
            }

            EditorNodeTemplate::ChannelShift => {
                let mut r = self.shift_r;
                let mut g = self.shift_g;
                let mut b = self.shift_b;
                let mut changed = false;

                for (label, shift) in [("R", &mut r), ("G", &mut g), ("B", &mut b)] {
                    ui.horizontal(|ui| {
                        ui.label(label);
                        changed |= ui.add(egui::DragValue::new(&mut shift.0).prefix("x:")).changed();
                        changed |= ui.add(egui::DragValue::new(&mut shift.1).prefix("y:")).changed();
                    });
                }

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetChannelShift(node_id, r, g, b)));
                }
            }

            EditorNodeTemplate::PixelSort => {
                let mut low = self.pixel_sort_low;
                let mut high = self.pixel_sort_high;
                let mut vertical = self.pixel_sort_vertical;
                let mut changed = false;

                changed |= ui.add(egui::Slider::new(&mut low, 0.0..=1.0).text("threshold low")).changed();
                changed |= ui.add(egui::Slider::new(&mut high, 0.0..=1.0).text("threshold high")).changed();
                changed |= ui.checkbox(&mut vertical, "Sort columns (off = rows)").changed();

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPixelSort(
                        node_id, low, high, vertical,
                    )));
                }
            }

            EditorNodeTemplate::BlockDisplace => {
                let mut block_size = self.block_size;
                let mut max_offset = self.block_max_offset;
                let mut seed = self.block_seed;
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("Block size");
                    changed |= ui.add(egui::DragValue::new(&mut block_size).range(1..=256)).changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Max offset");
                    changed |= ui.add(egui::DragValue::new(&mut max_offset).range(0..=512)).changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Seed");
                    changed |= ui.add(egui::DragValue::new(&mut seed)).changed();
                });

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetBlockDisplace(
                        node_id, block_size, max_offset, seed,
                    )));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("max offset (per-time)", "mod_offset")], &mut responses);
            }

            EditorNodeTemplate::NoiseOverlay => {
                let mut amount = self.noise_amount;
                let mut seed = self.noise_seed;
                let mut changed = false;

                changed |= ui.add(egui::Slider::new(&mut amount, 0.0..=1.0).text("amount")).changed();
                ui.horizontal(|ui| {
                    ui.label("Seed");
                    changed |= ui.add(egui::DragValue::new(&mut seed)).changed();
                });

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetNoiseOverlay(
                        node_id, amount, seed,
                    )));
                }
            }

            EditorNodeTemplate::ImageOutput => {
                if ui.button("Preview This Output").clicked() {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetActiveOutput(node_id)));
                }
            }

            EditorNodeTemplate::VideoFrameOut => {
                // Same "make this the previewed output" action as Image
                // Output; on Render Video, whatever feeds it is written.
                if ui.button("Preview This Output").clicked() {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetActiveOutput(node_id)));
                }
            }

            EditorNodeTemplate::VideoFrameIn => {
                if ui.button("Load Video...").on_hover_text("Pick the video this graph runs on (same as the Video panel's Load Video).").clicked() {
                    responses.push(ene::NodeResponse::User(EditorResponse::LoadVideoFromNode(false)));
                }
                ui.label(
                    egui::RichText::new(user_state.video_name.clone().unwrap_or_else(|| "(no video loaded)".to_owned()))
                        .small(),
                );
                ui.label(
                    egui::RichText::new("Outputs the current video frame (scrub with the Video panel's working-frame slider).")
                        .small()
                        .weak(),
                );
                let mut start = self.video_trim_start;
                let mut end = self.video_trim_end;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Start");
                    changed |= ui
                        .add(egui::DragValue::new(&mut start).speed(0.05).range(0.0..=36_000.0).suffix(" s"))
                        .changed();
                    if ui.small_button("here").on_hover_text("Start at the current working frame.").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::SetVideoTrimHere(node_id, false)));
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("End  ");
                    changed |= ui
                        .add(egui::DragValue::new(&mut end).speed(0.05).range(0.0..=36_000.0).suffix(" s"))
                        .on_hover_text("0 = play to the end of the clip.")
                        .changed();
                    if ui.small_button("here").on_hover_text("End at the current working frame.").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::SetVideoTrimHere(node_id, true)));
                    }
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetVideoTrim(node_id, start, end)));
                }
                ui.label(egui::RichText::new("Playback and Render Video use only this range.").small().weak());
            }

            EditorNodeTemplate::LineTaper
            | EditorNodeTemplate::ParticleScatter
            | EditorNodeTemplate::EdgeTraceLines
            | EditorNodeTemplate::ChromaticLineSplit
            | EditorNodeTemplate::Afterglow
            | EditorNodeTemplate::DepthFromImage
            | EditorNodeTemplate::SubjectIsolation
            | EditorNodeTemplate::GlowStreaks
            | EditorNodeTemplate::TextOverlay
            | EditorNodeTemplate::HalftoneLines
            | EditorNodeTemplate::DitherLab
            | EditorNodeTemplate::ReactionDiffusion
            | EditorNodeTemplate::CellularAutomata
            | EditorNodeTemplate::ParticleFlow
            | EditorNodeTemplate::CoherentDiffusion
            | EditorNodeTemplate::MaskMerge
            | EditorNodeTemplate::KeyMask
            | EditorNodeTemplate::MaskMath
            | EditorNodeTemplate::LumaMask
            | EditorNodeTemplate::ChromaSubsample
            | EditorNodeTemplate::DctCrush
            | EditorNodeTemplate::WaveletCrush
            | EditorNodeTemplate::StreamDamage
            | EditorNodeTemplate::BitRot
            | EditorNodeTemplate::Interlace
            | EditorNodeTemplate::Aliasing
            | EditorNodeTemplate::CodecRoundtrip
            | EditorNodeTemplate::Stipple
            | EditorNodeTemplate::DepthFromMotion
            | EditorNodeTemplate::CustomKernel
            | EditorNodeTemplate::ThresholdMap
            | EditorNodeTemplate::Shader
            | EditorNodeTemplate::ScopeLines => {
                let kind = self.template.fx_kind().unwrap_or(dither_core::dither::fx::FxKind::LineTaper);
                let mut v = self.fx;
                let mut text = self.fx_text.clone();
                let mut changed = false;
                for (i, spec) in kind.params().iter().enumerate() {
                    if kind == dither_core::dither::fx::FxKind::DitherLab && i == 0 {
                        let names = dither_core::dither::fx::LAB_ALGOS;
                        let n = names.len();
                        let cur = (v[0].round().max(0.0) as usize).min(n - 1);
                        ui.horizontal(|ui| {
                            if ui.small_button("<").clicked() {
                                v[0] = ((cur + n - 1) % n) as f32;
                                changed = true;
                            }
                            if ui.small_button(">").clicked() {
                                v[0] = ((cur + 1) % n) as f32;
                                changed = true;
                            }
                            ui.label(egui::RichText::new(format!("{}/{}", cur + 1, n)).small().weak());
                        });
                        egui::ComboBox::from_id_salt(("lab_algo", node_id))
                            .selected_text(names[cur])
                            .show_ui(ui, |ui| {
                                for (k, name) in names.iter().enumerate() {
                                    if ui.selectable_label(k == cur, *name).clicked() {
                                        v[0] = k as f32;
                                        changed = true;
                                    }
                                }
                            });
                        continue;
                    }
                    let resp = if spec.int {
                        let mut n = v[i].round() as i32;
                        let r = ui.add(
                            egui::DragValue::new(&mut n)
                                .range(spec.min as i32..=spec.max as i32)
                                .prefix(format!("{} ", spec.name)),
                        );
                        if r.changed() {
                            v[i] = n as f32;
                        }
                        r
                    } else {
                        ui.add(egui::Slider::new(&mut v[i], spec.min..=spec.max).text(spec.name))
                    };
                    let resp = if spec.help.is_empty() { resp } else { resp.on_hover_text(spec.help) };
                    changed |= resp.changed();
                }
                if kind.uses_text() {
                    let code = kind != dither_core::dither::fx::FxKind::TextOverlay;
                    let mut te = egui::TextEdit::multiline(&mut text)
                        .desired_rows(if code { 6 } else { 2 })
                        .desired_width(200.0 * node_zoom(ui));
                    if code {
                        te = te.code_editor();
                    }
                    changed |= ui.add(te).changed();
                }
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetFx(node_id, v, text)));
                }
            }

            EditorNodeTemplate::PaletteEditor => {
                let mut cols = self.pal_colors.clone();
                let mut locks = self.pal_locks.clone();
                locks.resize(cols.len(), false);
                let (mut count, mut bits, mut live) = (self.pal_count, self.pal_bits, self.pal_live);
                let mut changed = false;
                let mut remove = None;
                let sel_id = egui::Id::new(("pal_sel", node_id));
                let mut sel: usize = ui.memory(|m| m.data.get_temp::<usize>(sel_id)).unwrap_or(0);
                let zf = node_zoom(ui);
                egui::Grid::new(("pal_grid", node_id)).show(ui, |ui| {
                    for (i, c) in cols.iter_mut().enumerate() {
                        let (r, resp) = ui.allocate_exact_size(egui::vec2(30.0, 18.0) * zf, egui::Sense::click());
                        ui.painter().rect_filled(r, egui::CornerRadius::same(3), to_color32([c[0], c[1], c[2], 1.0]));
                        let edge = if i == sel { egui::Color32::WHITE } else { egui::Color32::from_gray(90) };
                        ui.painter().rect_stroke(r, egui::CornerRadius::same(3), egui::Stroke::new(if i == sel { 2.0_f32 } else { 1.0_f32 }, edge), egui::StrokeKind::Inside);
                        if resp.on_hover_text("Click to edit this swatch below").clicked() {
                            sel = i;
                        }
                        changed |= ui.checkbox(&mut locks[i], "").on_hover_text("Lock: keep this swatch when shuffling / following the picture").changed();
                        if ui.small_button("x").clicked() {
                            remove = Some(i);
                        }
                        if i % 2 == 1 {
                            ui.end_row();
                        }
                    }
                });
                if let Some(i) = remove {
                    cols.remove(i);
                    locks.remove(i);
                    changed = true;
                }
                if !cols.is_empty() {
                    sel = sel.min(cols.len() - 1);
                    let mut c32 = to_color32([cols[sel][0], cols[sel][1], cols[sel][2], 1.0]);
                    if color_field(ui, (node_id, "pal_edit"), &format!("swatch {}", sel + 1), &mut c32) {
                        let f = from_color32(c32);
                        cols[sel] = [f[0], f[1], f[2], 1.0];
                        changed = true;
                    }
                }
                ui.memory_mut(|m| m.data.insert_temp(sel_id, sel));
                ui.horizontal(|ui| {
                    if ui.small_button("+").on_hover_text("Add a swatch").clicked() {
                        cols.push([0.5, 0.5, 0.5, 1.0]);
                        locks.push(false);
                        changed = true;
                    }
                    if ui.small_button("Shuffle").on_hover_text("Randomise the unlocked swatches").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::PaletteAction(node_id, 0)));
                    }
                    if ui.small_button("Sort").on_hover_text("Dark to light").clicked() {
                        let mut pairs: Vec<([f32; 4], bool)> = cols.iter().copied().zip(locks.iter().copied()).collect();
                        pairs.sort_by(|a, b| {
                            let la = 0.299 * a.0[0] + 0.587 * a.0[1] + 0.114 * a.0[2];
                            let lb = 0.299 * b.0[0] + 0.587 * b.0[1] + 0.114 * b.0[2];
                            la.partial_cmp(&lb).unwrap_or(std::cmp::Ordering::Equal)
                        });
                        cols = pairs.iter().map(|p| p.0).collect();
                        locks = pairs.iter().map(|p| p.1).collect();
                        changed = true;
                    }
                });
                ui.horizontal(|ui| {
                    if ui.small_button("From picture").on_hover_text("Fill unlocked swatches with the colours of the image wired in (source palette)").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::PaletteAction(node_id, 1)));
                    }
                    if ui.small_button("Import...").on_hover_text(".hex / .gpl / .txt palette files").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::PaletteAction(node_id, 2)));
                    }
                    if ui.small_button("Export...").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::PaletteAction(node_id, 3)));
                    }
                });
                egui::ComboBox::from_id_salt(("pal_preset", node_id))
                    .selected_text("Load preset...")
                    .show_ui(ui, |ui| {
                        for preset in dither_core::dither::palette::PalettePreset::ALL {
                            if ui.selectable_label(false, preset.label()).clicked() {
                                cols = dither_core::dither::palette::builtin_palette(preset);
                                locks = vec![false; cols.len()];
                                changed = true;
                            }
                        }
                    });
                changed |= ui
                    .add(egui::DragValue::new(&mut count).range(1..=64).prefix("Colours from picture "))
                    .changed();
                changed |= ui
                    .add(egui::DragValue::new(&mut bits).range(1..=8).prefix("Bits per channel "))
                    .on_hover_text("Colour depth: 8 = full, lower = coarser, more retro colours.")
                    .changed();
                changed |= ui
                    .checkbox(&mut live, "Follow the picture (live)")
                    .on_hover_text("Unlocked swatches update from the input picture every frame.")
                    .changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPaletteEditor(node_id, cols, locks, count, bits, live)));
                }
            }

            EditorNodeTemplate::ScanJitter => {
                let (mut band, mut amount, mut flicker, mut hold, mut seed) =
                    (self.jitter_band, self.jitter_amount, self.jitter_flicker, self.jitter_hold, self.jitter_seed);
                let mut changed = false;
                changed |= ui
                    .add(egui::DragValue::new(&mut band).range(1..=400).prefix("Band "))
                    .on_hover_text("Height of each jittering strip in pixels -- match your line spacing.")
                    .changed();
                changed |= ui.add(egui::Slider::new(&mut amount, 0.0..=100.0).text("shift (px)")).changed();
                changed |= ui.add(egui::Slider::new(&mut flicker, 0.0..=1.0).text("flicker")).changed();
                changed |= ui
                    .add(egui::DragValue::new(&mut hold).range(1..=60).prefix("Hold "))
                    .on_hover_text("Keep the same jitter for this many frames.")
                    .changed();
                changed |= ui.add(egui::DragValue::new(&mut seed).prefix("Seed ")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetJitter(node_id, band, amount, flicker, hold, seed)));
                }
            }

            EditorNodeTemplate::ShapeMask => {
                use dither_core::dither::crossmod::MaskShape;
                let mut shape = self.mask_shape;
                let mut v = [self.mask_cx, self.mask_cy, self.mask_w, self.mask_h, self.mask_angle, self.mask_feather];
                let mut invert = self.shape_invert;
                let mut changed = false;
                egui::ComboBox::from_id_salt(("mask_shape", node_id))
                    .selected_text(shape.label())
                    .show_ui(ui, |ui| {
                        for cand in MaskShape::ALL {
                            changed |= ui.selectable_value(&mut shape, cand, cand.label()).changed();
                        }
                    });
                changed |= ui.add(egui::Slider::new(&mut v[0], 0.0..=1.0).text("centre x")).changed();
                changed |= ui.add(egui::Slider::new(&mut v[1], 0.0..=1.0).text("centre y")).changed();
                changed |= ui.add(egui::Slider::new(&mut v[2], 0.01..=2.0).text("width")).changed();
                changed |= ui.add(egui::Slider::new(&mut v[3], 0.01..=2.0).text("height")).changed();
                changed |= ui.add(egui::Slider::new(&mut v[4], -180.0..=180.0).text("angle")).changed();
                if matches!(shape, MaskShape::Rectangle | MaskShape::Ellipse) {
                    changed |= ui.add(egui::Slider::new(&mut v[5], 0.0..=1.0).text("soft edge")).changed();
                }
                changed |= ui.checkbox(&mut invert, "Invert").changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetMask(node_id, shape, v, invert)));
                }
            }

            EditorNodeTemplate::PaintMask => {
                let mut brush = self.paint_brush;
                let mut soft = self.paint_soft;
                let mut invert = self.paint_invert;
                let mut active = self.paint_active;
                let mut erase = self.paint_erase;
                let mut changed = false;
                changed |= ui
                    .checkbox(&mut active, "Paint on preview")
                    .on_hover_text("While ticked and this node is selected, drag on the preview image to paint.")
                    .changed();
                changed |= ui.checkbox(&mut erase, "Erase").changed();
                changed |= ui.add(egui::Slider::new(&mut brush, 0.005..=0.3).logarithmic(true).text("brush")).changed();
                changed |= ui.add(egui::Slider::new(&mut soft, 0.0..=1.0).text("softness")).changed();
                changed |= ui.checkbox(&mut invert, "Invert").changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPaint(node_id, brush, soft, invert, active, erase)));
                }
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(format!("{} dabs", self.paint_strokes.len())).small().weak());
                    if ui.small_button("Clear").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::ClearPaint(node_id)));
                    }
                });
            }

            EditorNodeTemplate::PixelScript => {
                let mut r = self.script_r.clone();
                let mut g = self.script_g.clone();
                let mut b = self.script_b.clone();
                let mut changed = false;
                let w = 190.0 * node_zoom(ui);
                for (label, text) in [("R =", &mut r), ("G =", &mut g), ("B =", &mut b)] {
                    ui.horizontal(|ui| {
                        ui.label(label);
                        changed |= ui.add(egui::TextEdit::singleline(text).code_editor().desired_width(w)).changed();
                    });
                }
                let presets: [(&str, [&str; 3]); 8] = [
                    ("Pass-through", ["r", "g", "b"]),
                    ("Invert", ["1-r", "1-g", "1-b"]),
                    ("Swap red/blue", ["b", "g", "r"]),
                    ("Psychedelic", ["0.5+0.5*sin(l*12+t*6.28)", "0.5+0.5*sin(l*12+t*6.28+2.1)", "0.5+0.5*sin(l*12+t*6.28+4.2)"]),
                    ("Thermal", ["clamp(l*3-1,0,1)", "clamp(l*3-1.5,0,1)+clamp(1-abs(l*4-1),0,1)*0.3", "clamp(1-l*2,0,1)"]),
                    ("Scan bands", ["r*(0.6+0.4*sin(y*400))", "g*(0.6+0.4*sin(y*400))", "b*(0.6+0.4*sin(y*400))"]),
                    ("Flash on the beat", ["r+beat*0.6", "g+beat*0.6", "b+beat*0.6"]),
                    ("Bass pulse", ["r*(0.4+bass)", "g*(0.4+bass*0.5)", "b*(0.4+treble)"]),
                ];
                egui::ComboBox::from_id_salt(("script_preset", node_id))
                    .selected_text("Examples...")
                    .show_ui(ui, |ui| {
                        for (name, ex) in presets {
                            if ui.selectable_label(false, name).clicked() {
                                r = ex[0].to_owned();
                                g = ex[1].to_owned();
                                b = ex[2].to_owned();
                                changed = true;
                            }
                        }
                    });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetScript(node_id, r, g, b)));
                }
                for src in [&self.script_r, &self.script_g, &self.script_b] {
                    if let Err(e) = dither_core::dither::expr::CompiledExpr::compile(src) {
                        ui.label(egui::RichText::new(format!("{src}: {e:?}")).small().color(egui::Color32::from_rgb(255, 120, 120)));
                    }
                }
            }

            EditorNodeTemplate::LiveInput => {
                let mut dev = self.live_device.clone();
                let mut w = self.live_w;
                let mut h = self.live_h;
                let mut fps = self.live_fps;
                let mut changed = false;
                let current = user_state
                    .live_devices
                    .iter()
                    .find(|(i, _)| *i == dev)
                    .map(|(i, n)| format!("[{i}] {n}"))
                    .unwrap_or_else(|| format!("device {dev}"));
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt(("live_dev", node_id))
                        .selected_text(current)
                        .show_ui(ui, |ui| {
                            for (i, n) in &user_state.live_devices {
                                changed |= ui.selectable_value(&mut dev, i.clone(), format!("[{i}] {n}")).changed();
                            }
                        });
                    if ui.small_button("Refresh").on_hover_text("List cameras and screens again.").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::RefreshDevices));
                    }
                });
                ui.horizontal(|ui| {
                    changed |= ui.add(egui::DragValue::new(&mut w).range(64..=3840)).changed();
                    ui.label("x");
                    changed |= ui.add(egui::DragValue::new(&mut h).range(64..=2160)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut fps).range(1..=60).suffix(" fps")).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetLive(node_id, dev, w, h, fps)));
                }
                match user_state.live_status.get(&live_key(self)) {
                    Some((true, err)) => {
                        ui.label(egui::RichText::new(err).small().color(egui::Color32::from_rgb(255, 140, 120)));
                    }
                    Some((false, msg)) => {
                        ui.label(egui::RichText::new(msg).small());
                    }
                    None => {}
                }
                if ui.small_button("Retry").on_hover_text("Restart the capture (e.g. after allowing permission).").clicked() {
                    responses.push(ene::NodeResponse::User(EditorResponse::RetryLive(node_id)));
                }
                ui.label(
                    egui::RichText::new(
                        "Permission: macOS asks the app you launched Dither from (Dither.app, or Terminal if run from there). \
                         If it never asked, enable it in System Settings > Privacy & Security > Camera / Screen Recording.",
                    )
                    .small()
                    .weak(),
                );
            }

            EditorNodeTemplate::Controller => {
                let mut key = self.ctrl_key.clone();
                if ui
                    .add(egui::TextEdit::singleline(&mut key).hint_text("midi:cc:1:7 or osc:/fader1").desired_width(170.0 * node_zoom(ui)))
                    .changed()
                {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetController(node_id, key)));
                }
                ui.horizontal(|ui| {
                    if ui.button("Learn").on_hover_text("Then move a knob/fader or send an OSC message.").clicked() {
                        responses.push(ene::NodeResponse::User(EditorResponse::LearnController(node_id)));
                    }
                    let v = user_state.ctrl_values.get(&self.ctrl_key).copied().unwrap_or(0.0);
                    ui.add(egui::ProgressBar::new(v).desired_width(90.0 * node_zoom(ui)).text(format!("{v:.2}")));
                });
                if !user_state.ctrl_info.is_empty() {
                    ui.label(egui::RichText::new(&user_state.ctrl_info).small().weak());
                }
            }

            EditorNodeTemplate::VideoFramePicker => {
                let mut b = self.picker_source_b;
                let mut rel = self.picker_relative;
                let mut frame = self.picker_frame;
                let mut changed = false;
                ui.horizontal(|ui| {
                    changed |= ui.selectable_value(&mut b, false, "Video A").changed();
                    changed |= ui.selectable_value(&mut b, true, "Video B").changed();
                });
                ui.horizontal(|ui| {
                    changed |= ui.selectable_value(&mut rel, false, "Fixed frame").changed();
                    changed |= ui.selectable_value(&mut rel, true, "Offset from now").changed();
                });
                if rel {
                    changed |= ui
                        .add(egui::DragValue::new(&mut frame).range(-10_000..=10_000).prefix("offset "))
                        .on_hover_text("-10 = the frame ten frames before the current one.")
                        .changed();
                } else {
                    ui.horizontal(|ui| {
                        changed |= ui.add(egui::DragValue::new(&mut frame).range(0..=1_000_000).prefix("frame ")).changed();
                        if ui.small_button("Use current").clicked() {
                            responses.push(ene::NodeResponse::User(EditorResponse::SetPickerHere(node_id)));
                        }
                    });
                }
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPicker(node_id, b, rel, frame)));
                }
            }

            EditorNodeTemplate::VideoFrameInB => {
                if ui.button("Load Video B...").clicked() {
                    responses.push(ene::NodeResponse::User(EditorResponse::LoadVideoFromNode(true)));
                }
                ui.label(
                    egui::RichText::new("Outputs the current frame of the SECOND video (load it with \"Load Video B\").")
                        .small()
                        .weak(),
                );
            }

            EditorNodeTemplate::ContourLines => {
                let mut bands = self.contour_bands;
                let mut thickness = self.contour_thickness;
                let mut invert = self.contour_invert;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Bands");
                    changed |= ui.add(egui::DragValue::new(&mut bands).range(2..=64)).changed();
                    ui.label("Thickness");
                    changed |= ui.add(egui::DragValue::new(&mut thickness).range(1..=8)).changed();
                });
                changed |= ui.checkbox(&mut invert, "Invert (lines/fill)").changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetContourLines(
                        node_id, bands, thickness, invert,
                    )));
                }
            }

            EditorNodeTemplate::Halftone => {
                let mut cell = self.halftone_cell;
                let mut angle = self.halftone_angle;
                let mut invert = self.halftone_invert;
                let mut shape = self.halftone_shape;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Cell");
                    changed |= ui.add(egui::DragValue::new(&mut cell).range(2..=64)).changed();
                });
                changed |= ui.add(egui::Slider::new(&mut angle, 0.0..=90.0).text("angle")).changed();
                egui::ComboBox::from_id_salt(("halftone_shape", node_id))
                    .selected_text(shape.label())
                    .show_ui(ui, |ui| {
                        for cand in dither_core::dither::effects::HalftoneShape::ALL {
                            changed |= ui.selectable_value(&mut shape, cand, cand.label()).changed();
                        }
                    });
                changed |= ui.checkbox(&mut invert, "Invert").changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetHalftone(
                        node_id, cell, angle, shape, invert,
                    )));
                }
            }

            EditorNodeTemplate::ToneCurve => {
                let mut channel = self.tone_channel;
                egui::ComboBox::from_id_salt(("tone_channel", node_id))
                    .selected_text(channel.label())
                    .show_ui(ui, |ui| {
                        for cand in dither_core::dither::effects::ToneChannel::ALL {
                            if ui.selectable_value(&mut channel, cand, cand.label()).changed() {
                                responses.push(ene::NodeResponse::User(EditorResponse::SetToneChannel(node_id, cand)));
                            }
                        }
                    });
                let mut points = self.tone_curve_points.clone();
                let (changed, commit) = curve_editor_ui(ui, &mut points);
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetToneCurve(node_id, points, commit)));
                }
            }

            EditorNodeTemplate::PolarCoords => {
                let mut to_polar = self.polar_to_polar;
                let mut cx = self.warp_cx;
                let mut cy = self.warp_cy;
                let mut changed = false;
                ui.horizontal(|ui| {
                    if ui.selectable_label(to_polar, "Rect->Polar").clicked() {
                        to_polar = true;
                    }
                    if ui.selectable_label(!to_polar, "Polar->Rect").clicked() {
                        to_polar = false;
                    }
                });
                changed |= to_polar != self.polar_to_polar;
                ui.horizontal(|ui| {
                    ui.label("Center");
                    changed |= ui.add(egui::Slider::new(&mut cx, 0.0..=1.0).text("x")).changed();
                    changed |= ui.add(egui::Slider::new(&mut cy, 0.0..=1.0).text("y")).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPolar(node_id, to_polar, cx, cy)));
                }
            }

            EditorNodeTemplate::Kaleidoscope => {
                let mut segments = self.kaleido_segments;
                let mut angle = self.kaleido_angle;
                let mut cx = self.warp_cx;
                let mut cy = self.warp_cy;
                let mut changed = false;
                changed |= ui.add(egui::DragValue::new(&mut segments).range(1..=64).prefix("Segments ")).changed();
                changed |= ui.add(egui::Slider::new(&mut angle, 0.0..=360.0).text("angle")).changed();
                ui.horizontal(|ui| {
                    ui.label("Center");
                    changed |= ui.add(egui::Slider::new(&mut cx, 0.0..=1.0).text("x")).changed();
                    changed |= ui.add(egui::Slider::new(&mut cy, 0.0..=1.0).text("y")).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetKaleidoscope(node_id, segments, angle, cx, cy)));
                }
            }

            EditorNodeTemplate::Twirl => {
                let mut strength = self.twirl_strength;
                let mut radius = self.twirl_radius;
                let mut cx = self.warp_cx;
                let mut cy = self.warp_cy;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut strength, -720.0..=720.0).text("strength (deg)")).changed();
                changed |= ui.add(egui::Slider::new(&mut radius, 0.05..=1.5).text("radius")).changed();
                ui.horizontal(|ui| {
                    ui.label("Center");
                    changed |= ui.add(egui::Slider::new(&mut cx, 0.0..=1.0).text("x")).changed();
                    changed |= ui.add(egui::Slider::new(&mut cy, 0.0..=1.0).text("y")).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetTwirl(node_id, strength, radius, cx, cy)));
                }
            }

            EditorNodeTemplate::TemporalNoise => {
                let mut width = self.gen_width;
                let mut height = self.gen_height;
                let mut scale = self.temporal_scale;
                let mut speed = self.temporal_speed;
                let mut seed = self.temporal_seed;
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Size");
                    changed |= ui.add(egui::DragValue::new(&mut width).range(1..=4096)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut height).range(1..=4096)).changed();
                });
                changed |= ui.add(egui::DragValue::new(&mut scale).range(1..=256).prefix("Scale ")).changed();
                changed |= ui.add(egui::Slider::new(&mut speed, 0.0..=8.0).text("speed")).changed();
                changed |= ui.add(egui::DragValue::new(&mut seed).prefix("Seed ")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetTemporalNoise(node_id, width, height, scale, seed, speed)));
                }
                let names = dither_core::dither::effects::TEMPORAL_PATTERNS;
                let cur = (self.temporal_pattern as usize).min(names.len() - 1);
                egui::ComboBox::from_id_salt(("temporal_pattern", node_id))
                    .selected_text(names[cur])
                    .show_ui(ui, |ui| {
                        for (k, name) in names.iter().enumerate() {
                            if ui.selectable_label(k == cur, *name).clicked() {
                                responses.push(ene::NodeResponse::User(EditorResponse::SetTemporalPattern(node_id, k as u32)));
                            }
                        }
                    });
                ui.label(egui::RichText::new("Animates over the video (scrub/render to see motion).").small().weak());
            }

            EditorNodeTemplate::AudioReactive => {
                let name = self
                    .audio_path
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "(no audio loaded)".to_owned());
                ui.label(name);
                if ui.button("Load Audio...").clicked() {
                    responses.push(ene::NodeResponse::User(EditorResponse::LoadAudio(node_id)));
                }
                let mut band = self.audio_band;
                let mut gain = self.audio_gain;
                let mut smooth = self.audio_smooth;
                let mut floor = self.audio_floor;
                let mut for_export = self.audio_for_export;
                let mut changed = false;
                egui::ComboBox::from_id_salt(("audio_band", node_id))
                    .selected_text(band.label())
                    .show_ui(ui, |ui| {
                        for cand in dither_core::dither::audio::AudioBand::ALL {
                            changed |= ui.selectable_value(&mut band, cand, cand.label()).changed();
                        }
                    });
                changed |= ui.add(egui::Slider::new(&mut gain, 0.0..=4.0).text("gain")).changed();
                changed |= ui.add(egui::Slider::new(&mut smooth, 0.0..=1.0).text("smoothing")).changed();
                changed |= ui.add(egui::Slider::new(&mut floor, 0.0..=1.0).text("floor")).changed();
                changed |= ui
                    .checkbox(&mut for_export, "Soundtrack")
                    .on_hover_text("Use this audio as the soundtrack of rendered videos/animations.")
                    .changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetAudio(
                        node_id, band, gain, smooth, floor, for_export,
                    )));
                }
                // Envelope preview of the chosen band across the file.
                if let Some(env) = &self.audio_env {
                    let data = env.band(band);
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(220.0, 40.0) * node_zoom(ui), egui::Sense::hover());
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(rect, egui::CornerRadius::same(2), egui::Color32::from_gray(20));
                    if !data.is_empty() {
                        let cols = 220usize;
                        let pts: Vec<egui::Pos2> = (0..cols)
                            .map(|c| {
                                let a = c * data.len() / cols;
                                let b = ((c + 1) * data.len() / cols).max(a + 1).min(data.len());
                                let peak = data[a..b].iter().copied().fold(0.0f32, f32::max);
                                let v = (peak * gain).clamp(0.0, 1.0);
                                egui::pos2(rect.left() + c as f32 * rect.width() / cols as f32, rect.bottom() - v * (rect.height() - 2.0))
                            })
                            .collect();
                        painter.add(egui::Shape::line(pts, egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(120, 220, 160))));
                    }
                    ui.label(egui::RichText::new(format!("{:.1}s analyzed", env.duration)).small().weak());
                }
            }

            EditorNodeTemplate::ApplyLut => {
                let name = self
                    .lut_path
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "(no LUT loaded)".to_owned());
                ui.label(name);
                if let Some(l) = &self.lut {
                    ui.label(
                        egui::RichText::new(format!("{} LUT, size {}", if l.is_3d { "3D" } else { "1D" }, l.size))
                            .small()
                            .weak(),
                    );
                }
                if ui.button("Load LUT...").clicked() {
                    responses.push(ene::NodeResponse::User(EditorResponse::LoadLut(node_id)));
                }
                let mut mix = self.lut_mix;
                if ui.add(egui::Slider::new(&mut mix, 0.0..=1.0).text("mix")).changed() {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetLutMix(node_id, mix)));
                }
            }

            EditorNodeTemplate::Noise => {
                let mut width = self.gen_width;
                let mut height = self.gen_height;
                let mut kind = self.noise_kind;
                let mut scale = self.noise_scale;
                let mut octaves = self.noise_octaves;
                let mut seed = self.noise_gen_seed;
                let mut speed = self.noise_speed;
                let mut changed = false;
                egui::ComboBox::from_id_salt(("noise_kind", node_id))
                    .selected_text(kind.label())
                    .show_ui(ui, |ui| {
                        for cand in dither_core::dither::effects::NoiseKind::ALL {
                            changed |= ui.selectable_value(&mut kind, cand, cand.label()).changed();
                        }
                    });
                ui.horizontal(|ui| {
                    ui.label("Size");
                    changed |= ui.add(egui::DragValue::new(&mut width).range(1..=4096)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut height).range(1..=4096)).changed();
                });
                changed |= ui.add(egui::DragValue::new(&mut scale).range(1..=1024).prefix("Scale ")).changed();
                if matches!(
                    kind,
                    dither_core::dither::effects::NoiseKind::Perlin | dither_core::dither::effects::NoiseKind::Ridged
                ) {
                    changed |= ui.add(egui::Slider::new(&mut octaves, 1..=8).text("octaves")).changed();
                }
                changed |= ui.add(egui::Slider::new(&mut speed, 0.0..=8.0).text("speed")).changed();
                changed |= ui.add(egui::DragValue::new(&mut seed).prefix("Seed ")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetNoise(
                        node_id, width, height, kind, scale, octaves, seed, speed,
                    )));
                }
            }

            EditorNodeTemplate::ColorRamp => {
                let mut stops = self.ramp_stops.clone();
                let (changed, commit) = gradient_editor_ui(ui, egui::Id::new(("ramp", node_id)), &mut stops);
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetRampStops(node_id, stops, commit)));
                }
            }

            EditorNodeTemplate::Feedback => {
                let mut decay = self.feedback_decay;
                let mut mode = self.feedback_mode;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut decay, 0.0..=0.99).text("decay")).changed();
                egui::ComboBox::from_id_salt(("feedback_mode", node_id))
                    .selected_text(mode.label())
                    .show_ui(ui, |ui| {
                        for cand in dither_core::dither::effects::FeedbackMode::ALL {
                            changed |= ui.selectable_value(&mut mode, cand, cand.label()).changed();
                        }
                    });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetFeedback(node_id, decay, mode)));
                }
                if ui.button("Reset trail").clicked() {
                    responses.push(ene::NodeResponse::User(EditorResponse::ResetFeedback(node_id)));
                }
            }

            EditorNodeTemplate::ChromaticAberration => {
                let mut amount = self.chroma_amount;
                if ui.add(egui::Slider::new(&mut amount, 0.0..=20.0).text("amount")).changed() {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetChromaticAberration(node_id, amount)));
                }
            }

            EditorNodeTemplate::Bloom => {
                let mut threshold = self.bloom_threshold;
                let mut radius = self.blur_radius;
                let mut intensity = self.bloom_intensity;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut threshold, 0.0..=1.0).text("threshold")).changed();
                ui.horizontal(|ui| {
                    ui.label("Radius");
                    changed |= ui.add(egui::DragValue::new(&mut radius).range(1..=64)).changed();
                });
                changed |= ui.add(egui::Slider::new(&mut intensity, 0.0..=3.0).text("intensity")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetBloom(
                        node_id, threshold, radius, intensity,
                    )));
                }
            }

            EditorNodeTemplate::ExtractChannel => {
                let mut kind = self.channel_kind;
                egui::ComboBox::from_id_salt(("channel_kind", node_id))
                    .selected_text(kind.label())
                    .show_ui(ui, |ui| {
                        for candidate in dither_core::dither::effects::ChannelKind::ALL {
                            if ui.selectable_value(&mut kind, candidate, candidate.label()).changed() {
                                responses.push(ene::NodeResponse::User(EditorResponse::SetExtractChannel(node_id, candidate)));
                            }
                        }
                    });
            }

            EditorNodeTemplate::CombineChannels => {
                let mut mode = self.join_mode;
                egui::ComboBox::from_id_salt(("join_mode", node_id))
                    .selected_text(mode.label())
                    .show_ui(ui, |ui| {
                        for candidate in dither_core::dither::effects::JoinMode::ALL {
                            if ui.selectable_value(&mut mode, candidate, candidate.label()).changed() {
                                responses.push(ene::NodeResponse::User(EditorResponse::SetCombineChannels(node_id, candidate)));
                            }
                        }
                    });
                ui.label(egui::RichText::new("a,b,c -> R/G/B or H/S/V").small().weak());
            }

            EditorNodeTemplate::BuiltinPalette => {
                let mut preset = self.palette_preset;
                egui::ComboBox::from_id_salt(("palette_preset", node_id))
                    .selected_text(preset.label())
                    .show_ui(ui, |ui| {
                        for candidate in dither_core::dither::palette::PalettePreset::ALL {
                            if ui.selectable_value(&mut preset, candidate, candidate.label()).changed() {
                                responses.push(ene::NodeResponse::User(EditorResponse::SetBuiltinPalette(node_id, candidate)));
                            }
                        }
                    });
                ui.label(egui::RichText::new("-> Palette Quantize / Palette Dither").small().weak());
            }

            EditorNodeTemplate::CmykHalftone => {
                let mut cell = self.cmyk_cell;
                if ui.add(egui::DragValue::new(&mut cell).range(2..=64).prefix("Cell ")).changed() {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetCmykHalftone(node_id, cell)));
                }
            }

            EditorNodeTemplate::RiemersmaDither => {
                ui.label(egui::RichText::new("Hilbert-curve error diffusion. No params.").small().weak());
            }

            EditorNodeTemplate::FlowField => {
                let mut spacing = self.flow_spacing;
                let mut length = self.flow_length;
                let mut invert = self.flow_invert;
                let mut changed = false;
                changed |= ui.add(egui::DragValue::new(&mut spacing).range(2..=64).prefix("Spacing ")).changed();
                changed |= ui.add(egui::DragValue::new(&mut length).speed(0.2).range(1.0..=40.0).prefix("Length ")).changed();
                changed |= ui.checkbox(&mut invert, "Invert").changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetFlowField(node_id, spacing, length, invert)));
                }
            }

            EditorNodeTemplate::AsciiDither => {
                let mut cell = self.ascii_cell;
                let mut invert = self.ascii_invert;
                let mut changed = false;
                changed |= ui.add(egui::DragValue::new(&mut cell).range(4..=32).prefix("Cell ")).changed();
                changed |= ui.checkbox(&mut invert, "Invert").changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetAsciiDither(node_id, cell, invert)));
                }
            }

            EditorNodeTemplate::GradientMap => {
                ui.label(egui::RichText::new("luma -> palette ramp").small().weak());
            }

            EditorNodeTemplate::JpegGlitch => {
                let mut quality = self.jpeg_quality;
                let mut shift = self.jpeg_block_shift;
                let mut corruption = self.jpeg_corruption;
                let mut seed = self.jpeg_seed;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut quality, 0.0..=1.0).text("Quality")).changed();
                changed |= ui.add(egui::Slider::new(&mut corruption, 0.0..=1.0).text("Corruption")).changed();
                changed |= ui.add(egui::DragValue::new(&mut shift).range(0..=64).prefix("Shift ")).changed();
                changed |= ui.add(egui::DragValue::new(&mut seed).prefix("Seed ")).changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetJpegGlitch(node_id, quality, shift, corruption, seed)));
                }
            }

            EditorNodeTemplate::LineContour => {
                let mut spacing = self.line_spacing;
                let mut thickness = self.line_thickness;
                let mut amount = self.line_amount;
                let mut vertical = self.line_vertical;
                let mut invert = self.line_invert;
                let mut dot = self.line_dot_spacing;
                let mut changed = false;
                changed |= ui.add(egui::DragValue::new(&mut spacing).range(2..=128).prefix("Spacing ")).changed();
                changed |= ui.add(egui::DragValue::new(&mut thickness).range(1..=64).prefix("Thickness ")).changed();
                changed |= ui.add(egui::Slider::new(&mut amount, 0.0..=200.0).text("Deform")).changed();
                changed |= ui.add(egui::DragValue::new(&mut dot).range(0..=64).prefix("Dot gap ")).changed();
                changed |= ui.checkbox(&mut vertical, "Vertical").changed();
                changed |= ui.checkbox(&mut invert, "Invert").changed();
                ui.label(egui::RichText::new("Dot gap 0 = solid lines").small().weak());
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetLineContour(node_id, spacing, thickness, amount, vertical, invert, dot)));
                }
                ui.label(egui::RichText::new("Line noise").small().strong());
                let mut nv = [self.line_noise_amount, self.line_noise_length, self.line_noise_speed, self.line_noise_spike];
                let mut nseed = self.line_noise_seed;
                let mut nchanged = false;
                nchanged |= ui
                    .add(egui::Slider::new(&mut nv[0], 0.0..=150.0).text("wobble (px)"))
                    .on_hover_text("Animated bumps that push each line sideways while it stays a smooth line. 0 = off.")
                    .changed();
                if nv[0] > 0.0 {
                    nchanged |= ui
                        .add(egui::Slider::new(&mut nv[1], 4.0..=600.0).logarithmic(true).text("bump length"))
                        .on_hover_text("How long each bump is along the line, in pixels.")
                        .changed();
                    nchanged |= ui
                        .add(egui::Slider::new(&mut nv[3], 0.0..=1.0).text("spikiness"))
                        .on_hover_text("0 = gentle waves everywhere; 1 = mostly straight with occasional sharp peaks.")
                        .changed();
                    nchanged |= ui.add(egui::Slider::new(&mut nv[2], 0.0..=30.0).text("speed")).changed();
                    nchanged |= ui.add(egui::DragValue::new(&mut nseed).prefix("Seed ")).changed();
                }
                if nchanged {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetLineNoise(node_id, nv, nseed)));
                }
            }

            EditorNodeTemplate::Switch => {
                let mut use_b = self.switch_use_b;
                ui.horizontal(|ui| {
                    if ui.selectable_label(!use_b, "A").clicked() {
                        use_b = false;
                    }
                    if ui.selectable_label(use_b, "B").clicked() {
                        use_b = true;
                    }
                });
                if use_b != self.switch_use_b {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetSwitch(node_id, use_b)));
                }
                ui.label(egui::RichText::new(if use_b { "passing B" } else { "passing A" }).small().weak());
            }

            EditorNodeTemplate::Curve => {
                let mut points = self.curve_points.clone();
                let (changed, commit) = curve_editor_ui(ui, &mut points);
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetCurve(node_id, points, commit)));
                }
            }

            EditorNodeTemplate::Composite => {
                let mut mode = self.composite_mode;
                egui::ComboBox::from_id_salt(("composite_mode", node_id))
                    .selected_text(composite_mode_label(mode))
                    .show_ui(ui, |ui| {
                        for candidate in COMPOSITE_MODES {
                            if ui
                                .selectable_value(&mut mode, candidate, composite_mode_label(candidate))
                                .changed()
                            {
                                responses.push(ene::NodeResponse::User(EditorResponse::SetCompositeMode(
                                    node_id, candidate,
                                )));
                            }
                        }
                    });
            }

            EditorNodeTemplate::Blur => {
                let mut radius = self.blur_radius;
                if ui
                    .add(egui::DragValue::new(&mut radius).range(0..=64).prefix("Radius "))
                    .changed()
                {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetBlur(node_id, radius)));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("radius (per-time)", "mod_radius")], &mut responses);
            }

            EditorNodeTemplate::Sharpen => {
                let mut amount = self.sharpen_amount;
                let mut radius = self.blur_radius;
                let mut changed = false;
                changed |= ui.add(egui::Slider::new(&mut amount, 0.0..=5.0).text("amount")).changed();
                ui.horizontal(|ui| {
                    ui.label("Radius");
                    changed |= ui.add(egui::DragValue::new(&mut radius).range(1..=32)).changed();
                });
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetSharpen(
                        node_id, amount, radius,
                    )));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("amount", "mod_amount")], &mut responses);
            }

            EditorNodeTemplate::BrightnessContrast => {
                let mut brightness = self.brightness;
                let mut contrast = self.contrast;
                let mut changed = false;
                changed |= ui
                    .add(egui::Slider::new(&mut brightness, -1.0..=1.0).text("brightness"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut contrast, 0.0..=2.0).text("contrast"))
                    .changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetBrightnessContrast(
                        node_id, brightness, contrast,
                    )));
                }
                modulation_drawer_ui(
                    self.show_modulation,
                    ui,
                    node_id,
                    &[("brightness", "mod_brightness"), ("contrast", "mod_contrast")],
                    &mut responses,
                );
            }

            EditorNodeTemplate::Gamma => {
                let mut gamma_value = self.gamma_value;
                if ui
                    .add(egui::Slider::new(&mut gamma_value, 0.1..=4.0).text("gamma"))
                    .changed()
                {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetGamma(node_id, gamma_value)));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("gamma", "modulation")], &mut responses);
            }

            EditorNodeTemplate::HsvAdjust => {
                let mut hue_shift = self.hue_shift;
                let mut sat_mul = self.sat_mul;
                let mut val_mul = self.val_mul;
                let mut changed = false;
                changed |= ui
                    .add(egui::Slider::new(&mut hue_shift, -180.0..=180.0).text("hue shift"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut sat_mul, 0.0..=2.0).text("saturation"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut val_mul, 0.0..=2.0).text("value"))
                    .changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetHsvAdjust(
                        node_id, hue_shift, sat_mul, val_mul,
                    )));
                }
                modulation_drawer_ui(
                    self.show_modulation,
                    ui,
                    node_id,
                    &[("hue shift", "mod_hue"), ("saturation", "mod_sat"), ("value", "mod_val")],
                    &mut responses,
                );
            }

            EditorNodeTemplate::Vignette => {
                let mut strength = self.vignette_strength;
                let mut radius = self.vignette_radius;
                let mut changed = false;
                changed |= ui
                    .add(egui::Slider::new(&mut strength, 0.0..=1.0).text("strength"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut radius, 0.0..=1.0).text("radius"))
                    .changed();
                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetVignette(
                        node_id, strength, radius,
                    )));
                }
            }

            EditorNodeTemplate::FlipRotate => {
                let mut mode = self.flip_rotate_mode;
                egui::ComboBox::from_id_salt(("flip_rotate_mode", node_id))
                    .selected_text(flip_rotate_label(mode))
                    .show_ui(ui, |ui| {
                        for candidate in FLIP_ROTATE_MODES {
                            if ui
                                .selectable_value(&mut mode, candidate, flip_rotate_label(candidate))
                                .changed()
                            {
                                responses.push(ene::NodeResponse::User(EditorResponse::SetFlipRotate(
                                    node_id, candidate,
                                )));
                            }
                        }
                    });
            }

            EditorNodeTemplate::Checkerboard => {
                let mut width = self.gen_width;
                let mut height = self.gen_height;
                let mut cell_size = self.gen_cell_size;
                let mut color_a = to_color32(self.gen_color_a);
                let mut color_b = to_color32(self.gen_color_b);
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("Size");
                    changed |= ui.add(egui::DragValue::new(&mut width).range(1..=4096)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut height).range(1..=4096)).changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Cell");
                    changed |= ui.add(egui::DragValue::new(&mut cell_size).range(1..=512)).changed();
                });
                changed |= color_field(ui, (node_id, "color_a"), "A", &mut color_a);
                changed |= color_field(ui, (node_id, "color_b"), "B", &mut color_b);

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetCheckerboard(
                        node_id,
                        width,
                        height,
                        cell_size,
                        from_color32(color_a),
                        from_color32(color_b),
                    )));
                }
            }

            EditorNodeTemplate::Gradient => {
                let mut width = self.gen_width;
                let mut height = self.gen_height;
                let mut vertical = self.gen_vertical;
                let mut color_a = to_color32(self.gen_color_a);
                let mut color_b = to_color32(self.gen_color_b);
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("Size");
                    changed |= ui.add(egui::DragValue::new(&mut width).range(1..=4096)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut height).range(1..=4096)).changed();
                });
                changed |= ui.checkbox(&mut vertical, "Vertical (off = horizontal)").changed();
                changed |= color_field(ui, (node_id, "color_a"), "A", &mut color_a);
                changed |= color_field(ui, (node_id, "color_b"), "B", &mut color_b);

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetGradient(
                        node_id,
                        width,
                        height,
                        vertical,
                        from_color32(color_a),
                        from_color32(color_b),
                    )));
                }
            }

            EditorNodeTemplate::Bars => {
                let mut width = self.gen_width;
                let mut height = self.gen_height;
                let mut angle = self.stripes_angle;
                let mut spacing = self.stripes_spacing;
                let mut thickness = self.stripes_thickness;
                let mut softness = self.bars_softness;
                let mut color_a = to_color32(self.gen_color_a);
                let mut color_b = to_color32(self.gen_color_b);
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("Size");
                    changed |= ui.add(egui::DragValue::new(&mut width).range(1..=4096)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut height).range(1..=4096)).changed();
                });
                changed |= ui.add(egui::Slider::new(&mut angle, 0.0..=180.0).text("angle")).changed();
                ui.horizontal(|ui| {
                    ui.label("Spacing");
                    changed |= ui
                        .add(egui::DragValue::new(&mut spacing).range(1..=2048).prefix("spacing "))
                        .changed();
                    ui.label("Thickness");
                    changed |= ui
                        .add(egui::DragValue::new(&mut thickness).range(1..=2048).prefix("thickness "))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Edge softness");
                    changed |= ui
                        .add(egui::DragValue::new(&mut softness).range(0.0..=32.0).speed(0.1))
                        .changed();
                });
                ui.label(
                    egui::RichText::new(
                        "Rendered directly at full resolution -- exact pixel spacing/thickness, no tiling seams. \
                         Softness (0 = hard edge) only matters at non-0/90 angles.",
                    )
                    .small()
                    .weak(),
                );
                changed |= color_field(ui, (node_id, "color_a"), "A", &mut color_a);
                changed |= color_field(ui, (node_id, "color_b"), "B", &mut color_b);

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetBars(
                        node_id,
                        width,
                        height,
                        angle,
                        spacing,
                        thickness,
                        softness,
                        from_color32(color_a),
                        from_color32(color_b),
                    )));
                }
            }

            EditorNodeTemplate::StripesPattern => {
                let mut size = self.bayer_size;
                let mut angle = self.stripes_angle;
                let mut phase = self.stripes_phase;
                let mut spacing = self.stripes_spacing;
                let mut thickness = self.stripes_thickness;
                let mut hard_edge = self.stripes_hard_edge;
                let mut changed = false;

                egui::ComboBox::from_id_salt(("stripes_size", node_id))
                    .selected_text(format!("{size}x{size}"))
                    .show_ui(ui, |ui| {
                        for candidate in [2u32, 4, 8, 16, 32] {
                            if ui
                                .selectable_value(&mut size, candidate, format!("{candidate}x{candidate}"))
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });
                changed |= ui.add(egui::Slider::new(&mut angle, 0.0..=180.0).text("angle")).changed();
                changed |= ui.add(egui::Slider::new(&mut phase, 0.0..=1.0).text("phase")).changed();
                changed |= ui.checkbox(&mut hard_edge, "Pure black/white bands").changed();
                ui.horizontal(|ui| {
                    ui.label("Spacing");
                    changed |= ui
                        .add(egui::DragValue::new(&mut spacing).range(1..=128).prefix("spacing "))
                        .changed();
                    ui.label("Thickness");
                    changed |= ui
                        .add(egui::DragValue::new(&mut thickness).range(1..=128).prefix("thickness "))
                        .changed();
                });
                if hard_edge {
                    ui.label(egui::RichText::new("Spacing/thickness in cells (distance between bands / band width).").small().weak());
                } else {
                    ui.label(egui::RichText::new("Spacing sets the repeat distance for the smooth ramp; thickness is only used in hard-edge mode.").small().weak());
                }

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetStripesPattern(
                        node_id, size, angle, phase, spacing, thickness, hard_edge,
                    )));
                }
                pattern_adjustments_ui(self, ui, node_id, &mut responses);
            }

            EditorNodeTemplate::PatternExpr => {
                let mut size = self.bayer_size;
                let mut expression = self.expression.clone();
                let mut changed = false;

                egui::ComboBox::from_id_salt(("pattern_expr_size", node_id))
                    .selected_text(format!("{size}x{size}"))
                    .show_ui(ui, |ui| {
                        for candidate in [2u32, 4, 8, 16, 32] {
                            if ui
                                .selectable_value(&mut size, candidate, format!("{candidate}x{candidate}"))
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });
                ui.label(
                    egui::RichText::new("vars: x, y (cell position)  fns: sin cos abs sqrt floor ceil min max pow clamp")
                        .small()
                        .weak(),
                );
                let response = ui.add(
                    egui::TextEdit::singleline(&mut expression)
                        .desired_width(220.0 * node_zoom(ui))
                        .hint_text("e.g. (sin(x*20)+cos(y*20))*0.5+0.5"),
                );
                changed |= response.changed();

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPatternExpr(
                        node_id, size, expression,
                    )));
                }
                pattern_adjustments_ui(self, ui, node_id, &mut responses);
            }

            EditorNodeTemplate::PatternWarp | EditorNodeTemplate::DomainWarp => {
                let mut amount = self.warp_amount;
                let mut scale = self.distort_scale;
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("Amount");
                    changed |= ui.add(egui::DragValue::new(&mut amount).range(0.0..=64.0)).changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Wave scale");
                    changed |= ui
                        .add(egui::DragValue::new(&mut scale).range(0.0..=1.0).speed(0.005))
                        .changed();
                });

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetWarp(node_id, amount, scale)));
                }
                // Only Domain Warp is modulatable; Pattern Warp shares
                // this arm but works in the pattern domain with no
                // per-pixel modulation input.
                if self.template == EditorNodeTemplate::DomainWarp {
                    modulation_drawer_ui(self.show_modulation, ui, node_id, &[("amount", "mod_amount")], &mut responses);
                }
            }

            EditorNodeTemplate::Scanlines => {
                let mut spacing = self.scanline_spacing;
                let mut thickness = self.scanline_thickness;
                let mut strength = self.scanline_strength;
                let mut vertical = self.scanline_vertical;
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("Spacing");
                    changed |= ui.add(egui::DragValue::new(&mut spacing).range(1..=64)).changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Thickness");
                    changed |= ui
                        .add(egui::DragValue::new(&mut thickness).range(1..=spacing.max(1)))
                        .changed();
                });
                changed |= ui.add(egui::Slider::new(&mut strength, 0.0..=1.0).text("strength")).changed();
                changed |= ui.checkbox(&mut vertical, "Vertical (off = horizontal)").changed();

                if changed {
                    thickness = thickness.max(1).min(spacing.max(1));
                    responses.push(ene::NodeResponse::User(EditorResponse::SetScanlines(
                        node_id, spacing, thickness, strength, vertical,
                    )));
                }
                modulation_drawer_ui(self.show_modulation, ui, node_id, &[("strength", "mod_strength")], &mut responses);
            }

            EditorNodeTemplate::PatternPreview => {
                let mut width = self.gen_width;
                let mut height = self.gen_height;
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("Preview size");
                    changed |= ui.add(egui::DragValue::new(&mut width).range(1..=2048)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut height).range(1..=2048)).changed();
                });

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPatternPreviewSize(
                        node_id, width, height,
                    )));
                }
            }

            EditorNodeTemplate::ImageToPattern => {
                let mut cells_w = self.pattern_cells_w;
                let mut cells_h = self.pattern_cells_h;
                let mut changed = false;

                ui.horizontal(|ui| {
                    ui.label("Grid cells");
                    changed |= ui.add(egui::DragValue::new(&mut cells_w).range(1..=64)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut cells_h).range(1..=64)).changed();
                });

                if changed {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetImageToPatternCells(
                        node_id, cells_w, cells_h,
                    )));
                }
                let mut eq = self.pattern_equalize;
                if ui
                    .checkbox(&mut eq, "Equalize thresholds")
                    .on_hover_text("Spread the cell values evenly from dark to light, so any image makes a dither screen with correct tones.")
                    .changed()
                {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetPatternEqualize(node_id, eq)));
                }
            }

            EditorNodeTemplate::Number => {
                let mut value = self.number_value;
                if ui.add(egui::DragValue::new(&mut value).speed(0.01)).changed() {
                    responses.push(ene::NodeResponse::User(EditorResponse::SetNumberValue(node_id, value)));
                }
            }

            EditorNodeTemplate::Grayscale
            | EditorNodeTemplate::RandomThreshold
            | EditorNodeTemplate::OrderedDither
            | EditorNodeTemplate::Invert
            | EditorNodeTemplate::Split
            | EditorNodeTemplate::ColorToScalar
            | EditorNodeTemplate::ScalarToColor
            | EditorNodeTemplate::RerouteImage
            | EditorNodeTemplate::RerouteMask
            | EditorNodeTemplate::RerouteModulation
            | EditorNodeTemplate::EdgeDetect => {}
        }

        responses
    }
}

impl ene::NodeTemplateTrait for EditorNodeTemplate {
    type NodeData = EditorNodeData;
    type DataType = EditorDataType;
    type ValueType = EditorValueType;
    type UserState = EditorUserState;
    type CategoryType = ();

    fn node_finder_label(&self, _user_state: &mut EditorUserState) -> Cow<'_, str> {
        Cow::Borrowed(self.label())
    }

    fn node_graph_label(&self, _user_state: &mut EditorUserState) -> String {
        self.label().to_owned()
    }

    fn user_data(&self, _user_state: &mut EditorUserState) -> EditorNodeData {
        EditorNodeData {
            template: *self,
            uid: next_node_uid(),
            image: None,
            image_path: None,
            gif_frames: None,
            gif_frame_index: 0,
            kernel_choice: KernelChoice::FloydSteinberg,
            bayer_size: 4,
            line_scale: 6.0,
            warp_scale: 1.5,
            downscale_factor: 4,
            upscale_factor: 4,
            blend_mix: 0.5,
            quantize_levels: 4,
            expression: "l".to_owned(),
            solid_color: [0.0, 0.0, 0.0, 1.0],
            sample_use_point: false,
            sample_x: 0.5,
            sample_y: 0.5,
            sample_chunk_radius: 0,
            duotone_shadow: [0.05, 0.0, 0.2, 1.0],
            duotone_highlight: [1.0, 0.8, 0.2, 1.0],
            shift_r: (4, 0),
            shift_g: (0, 0),
            shift_b: (-4, 0),
            pixel_sort_low: 0.3,
            pixel_sort_high: 0.8,
            pixel_sort_vertical: false,
            block_size: 16,
            block_max_offset: 24,
            block_seed: 0,
            noise_amount: 0.15,
            noise_seed: 0,
            composite_mode: CompositeMode::Add,
            blur_radius: 3,
            sharpen_amount: 1.0,
            brightness: 0.0,
            contrast: 1.0,
            gamma_value: 1.0,
            hue_shift: 0.0,
            sat_mul: 1.0,
            val_mul: 1.0,
            vignette_strength: 0.6,
            vignette_radius: 0.3,
            flip_rotate_mode: FlipRotateMode::None,
            gen_width: 512,
            gen_height: 512,
            gen_cell_size: 32,
            gen_vertical: false,
            gen_color_a: [0.0, 0.0, 0.0, 1.0],
            gen_color_b: [1.0, 1.0, 1.0, 1.0],
            stripes_angle: 0.0,
            stripes_phase: 0.0,
            // Bars starts at a spacing/thickness that reads clearly on
            // its default 512px canvas; StripesPattern (a small
            // tileable dither matrix, not a full-resolution image)
            // wants much smaller numbers since they're in grid cells.
            stripes_spacing: if matches!(self, EditorNodeTemplate::Bars) { 32 } else { 4 },
            stripes_thickness: if matches!(self, EditorNodeTemplate::Bars) { 16 } else { 2 },
            stripes_hard_edge: false,
            bars_softness: 0.0,
            pattern_invert: false,
            pattern_binarize: false,
            pattern_threshold: 0.5,
            pattern_contrast: 1.0,
            warp_amount: 8.0,
            distort_scale: 0.05,
            scanline_spacing: 3,
            scanline_thickness: 1,
            scanline_strength: 0.4,
            scanline_vertical: false,
            pattern_cells_w: 8,
            pattern_cells_h: 8,
            number_value: 0.5,
            displace_x_strength: 20.0,
            displace_y_strength: 20.0,
            displace_amount: 4.0,
            cb_shadows: 0.0,
            cb_midtones: 0.0,
            cb_highlights: 0.0,
            perspective_skew: 0.2,
            bit_crush_bits: 3,
            crop_x0: 0.1,
            crop_y0: 0.1,
            crop_x1: 0.9,
            crop_y1: 0.9,
            threshold_value: 0.5,
            palette_size: 6,
            convert_from: EditorDataType::Image,
            convert_to: EditorDataType::Pattern,
            // Preserves each node's original fixed-type default (Displace
            // Image's map used to be Image-only, Displace Pattern's used
            // to be Pattern-only) even though both are now switchable --
            // `user_data()` is a method on the *template*, so `self`
            // here is exactly which one is being created.
            map_is_pattern: matches!(self, EditorNodeTemplate::DisplacePattern),
            color_grid_interval: 24,
            color_grid_brightness_mix: 0.6,
            mask_invert: false,
            sensor_kind: dither_core::dither::sensors::SensorKind::Brightness,
            sensor_area: 8,
            sensor_gain: 1.0,
            sensor_gamma: 1.0,
            sensor_invert: false,
            monitor_range: None,
            field_kind: dither_core::dither::sensors::FieldKind::Linear,
            field_cx: 0.5,
            field_cy: 0.5,
            field_angle: 0.0,
            field_phase: 0.0,
            field_scale: 1.0,
            mod_op: dither_core::dither::sensors::ModOp::Multiply,
            mod_a_const: 1.0,
            mod_b_const: 1.0,
            mod_mix: 1.0,
            show_modulation: false,
            curve_points: vec![(0.0, 0.0), (1.0, 1.0)],
            contour_bands: 6,
            contour_thickness: 1,
            contour_invert: false,
            halftone_cell: 6,
            halftone_angle: 45.0,
            halftone_invert: false,
            chroma_amount: 2.0,
            bloom_threshold: 0.7,
            bloom_intensity: 1.0,
            channel_kind: dither_core::dither::effects::ChannelKind::Luma,
            join_mode: dither_core::dither::effects::JoinMode::Rgb,
            palette_preset: dither_core::dither::palette::PalettePreset::GameBoy,
            cmyk_cell: 6,
            error_serpentine: false,
            flow_spacing: 6,
            flow_length: 8.0,
            flow_invert: false,
            ascii_cell: 8,
            ascii_invert: false,
            jpeg_quality: 0.3,
            jpeg_block_shift: 0,
            jpeg_corruption: 0.0,
            jpeg_seed: 1,
            line_spacing: 10,
            line_thickness: 2,
            line_amount: 40.0,
            line_vertical: false,
            line_invert: false,
            line_dot_spacing: 0,
            line_noise_amount: 0.0,
            line_noise_length: 60.0,
            line_noise_speed: 6.0,
            line_noise_spike: 0.6,
            line_noise_seed: 1,
            bypassed: false,
            xp: [0.0; 8],
            ascii_chars: String::new(),
            apply_to: 0,
            effect_mask_on: false,
            show_drivers: false,
            effect_mask_invert: false,
            effect_mask_feather: 0.0,
            effect_mask_amount: 1.0,
            switch_use_b: false,
            tone_curve_points: vec![(0.0, 0.0), (1.0, 1.0)],
            tone_channel: dither_core::dither::effects::ToneChannel::Rgb,
            halftone_shape: dither_core::dither::effects::HalftoneShape::Dot,
            warp_cx: 0.5,
            warp_cy: 0.5,
            polar_to_polar: true,
            kaleido_segments: 6,
            kaleido_angle: 0.0,
            twirl_strength: 120.0,
            twirl_radius: 0.8,
            temporal_scale: 24,
            temporal_seed: 1,
            temporal_speed: 1.0,
            feedback_decay: 0.85,
            feedback_mode: dither_core::dither::effects::FeedbackMode::Lighten,
            feedback_prev: None,
            mosh_block: if *self == EditorNodeTemplate::MotionSmear { 8 } else { 16 },
            mosh_search: if *self == EditorNodeTemplate::MotionSmear { 12 } else { 8 },
            mosh_amplify: 1.0,
            mosh_residual: 0.0,
            mosh_heal: 0.0,
            mosh_start: 0,
            mosh_refresh: 0,
            mosh_prev: None,
            mosh_held: None,
            mosh_pair: None,
            mosh_capture: Default::default(),
            modmix_mode: dither_core::dither::crossmod::MixMode::Normal,
            modmix_amount: 1.0,
            modmix_invert: false,
            sig_op: dither_core::dither::crossmod::SignalOp::Ring,
            sig_depth: 1.0,
            sig_freq: 4.0,
            sig_angle: 0.0,
            xfer_mode: dither_core::dither::crossmod::TransferMode::ColorStats,
            xfer_amount: 1.0,
            xfer_radius: 4,
            lfo_shape: dither_core::dither::signals::LfoShape::Sine,
            lfo_rate: 1.0,
            lfo_phase: 0.0,
            lfo_duty: 0.5,
            lfo_min: 0.0,
            lfo_max: 1.0,
            lfo_seed: 1,
            beat_sensitivity: 0.5,
            beat_min_gap: 0.15,
            beat_use_bpm: false,
            beat_bpm: 120.0,
            beat_attack: 0.01,
            beat_decay: 0.25,
            stats_kind: dither_core::dither::signals::StatKind::Brightness,
            stats_gain: 1.0,
            stats_invert: false,
            slit_mode: dither_core::dither::tape::SlitMode::Down,
            slit_depth: 30,
            slit_block: 32,
            slit_smooth: true,
            slit_history: Vec::new(),
            vhs_bleed: 4.0,
            vhs_tracking: 0.3,
            vhs_noise: 0.3,
            vhs_wobble: 0.5,
            vhs_fade: 0.3,
            vhs_seed: 1,
            pattern_equalize: true,
            group_project: None,
            group_name: "Group".to_owned(),
            group_knobs: [0.5; 4],
            knob_index: 0,
            knob_value: 0.5,
            drivers: Vec::new(),
            picker_source_b: false,
            picker_relative: false,
            picker_frame: 0,
            video_trim_start: 0.0,
            video_trim_end: 0.0,
            mask_shape: dither_core::dither::crossmod::MaskShape::Ellipse,
            mask_cx: 0.5,
            mask_cy: 0.5,
            mask_w: 0.6,
            mask_h: 0.6,
            mask_angle: 0.0,
            mask_feather: 0.1,
            shape_invert: false,
            paint_strokes: Vec::new(),
            paint_soft: 0.1,
            paint_brush: 0.04,
            paint_invert: false,
            paint_active: false,
            paint_erase: false,
            script_r: "r".to_owned(),
            script_g: "g".to_owned(),
            script_b: "b".to_owned(),
            live_device: "0".to_owned(),
            live_w: 960,
            live_h: 540,
            live_fps: 30,
            ctrl_key: String::new(),
            jitter_band: 8,
            jitter_amount: 6.0,
            jitter_flicker: 0.3,
            jitter_hold: 1,
            jitter_seed: 1,
            fx: self.fx_kind().map(|k| k.defaults()).unwrap_or([0.0; 8]),
            fx_text: match self.fx_kind().map(|k| k.default_text()) {
                Some(t) if !t.is_empty() => t.to_owned(),
                _ => "SUBJECT: UNKNOWN\nSCAN 117".to_owned(),
            },
            pal_colors: vec![
                [0.06, 0.22, 0.06, 1.0],
                [0.19, 0.38, 0.19, 1.0],
                [0.55, 0.67, 0.06, 1.0],
                [0.61, 0.74, 0.06, 1.0],
            ],
            pal_locks: vec![false; 4],
            pal_count: 8,
            pal_bits: 8,
            pal_live: false,
            rand_locks: Vec::new(),
            collapsed: false,
            temporal_pattern: 0,
            noise_kind: dither_core::dither::effects::NoiseKind::Perlin,
            noise_scale: 48,
            noise_octaves: 4,
            noise_gen_seed: 1,
            noise_speed: 1.0,
            ramp_stops: default_ramp_stops(),
            lut_path: None,
            lut: None,
            lut_mix: 1.0,
            audio_path: None,
            audio_env: None,
            audio_band: dither_core::dither::audio::AudioBand::Level,
            audio_gain: 1.0,
            audio_smooth: 0.2,
            audio_floor: 0.0,
            audio_for_export: true,
        }
    }

    fn build_node(
        &self,
        graph: &mut ene::Graph<EditorNodeData, EditorDataType, EditorValueType>,
        _user_state: &mut EditorUserState,
        node_id: ene::NodeId,
    ) {
        match self {
            EditorNodeTemplate::ImageInput => {
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::Grayscale => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::BayerPattern => {
                graph.add_output_param(node_id, "pattern".to_owned(), EditorDataType::Pattern);
            }
            EditorNodeTemplate::OrderedDither => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_input_param(
                    node_id,
                    "pattern".to_owned(),
                    EditorDataType::Pattern,
                    EditorValueType::Pattern,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::ErrorDiffusion => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::RandomThreshold => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::ModulatedDiffuse => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::Invert => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::Downscale => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::UpscaleNearest => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::Blend => {
                graph.add_input_param(
                    node_id,
                    "a".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_input_param(
                    node_id,
                    "b".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_input_param(
                    node_id,
                    "mix_input".to_owned(),
                    EditorDataType::Scalar,
                    EditorValueType::Scalar,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::Quantize => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::ClusteredDotPattern => {
                graph.add_output_param(node_id, "pattern".to_owned(), EditorDataType::Pattern);
            }
            EditorNodeTemplate::MathExpr => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::SolidColor => {
                graph.add_output_param(node_id, "color".to_owned(), EditorDataType::Color);
            }
            EditorNodeTemplate::SampleColor => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "color".to_owned(), EditorDataType::Color);
            }
            EditorNodeTemplate::Duotone => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_input_param(
                    node_id,
                    "shadow".to_owned(),
                    EditorDataType::Color,
                    EditorValueType::Color,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_input_param(
                    node_id,
                    "highlight".to_owned(),
                    EditorDataType::Color,
                    EditorValueType::Color,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::ChannelShift => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::PixelSort => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::BlockDisplace => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::NoiseOverlay => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_input_param(
                    node_id,
                    "modulation".to_owned(),
                    EditorDataType::Modulation,
                    EditorValueType::Modulation,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::PinchBulge
            | EditorNodeTemplate::Ripple
            | EditorNodeTemplate::LineContour
            | EditorNodeTemplate::Twirl => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_input_param(
                    node_id,
                    "modulation".to_owned(),
                    EditorDataType::Modulation,
                    EditorValueType::Modulation,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::ImageOutput => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
            }
            EditorNodeTemplate::Split => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "out_a".to_owned(), EditorDataType::Image);
                graph.add_output_param(node_id, "out_b".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::Switch => {
                for port in ["a", "b"] {
                    graph.add_input_param(
                        node_id,
                        port.to_owned(),
                        EditorDataType::Image,
                        EditorValueType::Image,
                        ene::InputParamKind::ConnectionOnly,
                        true,
                    );
                }
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::Datamosh
            | EditorNodeTemplate::DatamoshTransition
            | EditorNodeTemplate::MotionSmear
            | EditorNodeTemplate::DatamoshBloom
            | EditorNodeTemplate::MotionTransfer
            | EditorNodeTemplate::ModMix
            | EditorNodeTemplate::SignalMod
            | EditorNodeTemplate::Transfer
            | EditorNodeTemplate::Lfo
            | EditorNodeTemplate::BeatPulse
            | EditorNodeTemplate::ImageStats
            | EditorNodeTemplate::TimeDisplace
            | EditorNodeTemplate::Vhs
            | EditorNodeTemplate::Group
            | EditorNodeTemplate::GroupInputA
            | EditorNodeTemplate::GroupInputB
            | EditorNodeTemplate::GroupOutput
            | EditorNodeTemplate::GroupKnob
            | EditorNodeTemplate::ShapeMask
            | EditorNodeTemplate::PaintMask
            | EditorNodeTemplate::PixelScript
            | EditorNodeTemplate::Controller
            | EditorNodeTemplate::ScanJitter
            | EditorNodeTemplate::LineTaper
            | EditorNodeTemplate::ParticleScatter
            | EditorNodeTemplate::EdgeTraceLines
            | EditorNodeTemplate::ChromaticLineSplit
            | EditorNodeTemplate::Afterglow
            | EditorNodeTemplate::DepthFromImage
            | EditorNodeTemplate::SubjectIsolation
            | EditorNodeTemplate::GlowStreaks
            | EditorNodeTemplate::TextOverlay
            | EditorNodeTemplate::HalftoneLines
            | EditorNodeTemplate::DitherLab
            | EditorNodeTemplate::ReactionDiffusion
            | EditorNodeTemplate::CellularAutomata
            | EditorNodeTemplate::ParticleFlow
            | EditorNodeTemplate::CoherentDiffusion
            | EditorNodeTemplate::ScopeLines
            | EditorNodeTemplate::MaskMerge
            | EditorNodeTemplate::KeyMask
            | EditorNodeTemplate::MaskMath
            | EditorNodeTemplate::LumaMask
            | EditorNodeTemplate::ChromaSubsample
            | EditorNodeTemplate::DctCrush
            | EditorNodeTemplate::WaveletCrush
            | EditorNodeTemplate::StreamDamage
            | EditorNodeTemplate::BitRot
            | EditorNodeTemplate::Interlace
            | EditorNodeTemplate::Aliasing
            | EditorNodeTemplate::CodecRoundtrip
            | EditorNodeTemplate::Stipple
            | EditorNodeTemplate::DepthFromMotion
            | EditorNodeTemplate::CustomKernel
            | EditorNodeTemplate::ThresholdMap
            | EditorNodeTemplate::Shader
            | EditorNodeTemplate::PaletteEditor => {
                for &port in self.ports().0 {
                    let (dt, vt) = if port == "modulation" || port == "trigger" {
                        (EditorDataType::Modulation, EditorValueType::Modulation)
                    } else if self.is_mask_input(port) {
                        (EditorDataType::Mask, EditorValueType::Image)
                    } else {
                        (EditorDataType::Image, EditorValueType::Image)
                    };
                    graph.add_input_param(node_id, port.to_owned(), dt, vt, ene::InputParamKind::ConnectionOnly, true);
                }
                for &port in self.ports().1 {
                    let dt = match port {
                        "modulation" => EditorDataType::Modulation,
                        "palette" => EditorDataType::Palette,
                        _ if self.outputs_mask() => EditorDataType::Mask,
                        _ => EditorDataType::Image,
                    };
                    graph.add_output_param(node_id, port.to_owned(), dt);
                }
            }
            EditorNodeTemplate::Composite => {
                graph.add_input_param(
                    node_id,
                    "a".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_input_param(
                    node_id,
                    "b".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::Sensor => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                // Order matters: this is output index 0 (`compute`'s
                // Modulation result), added before "image" (index 1,
                // `compute_secondary`'s passthrough of the source
                // image) -- `resolve_input` determines a wire's output
                // index from this add order.
                graph.add_output_param(node_id, "modulation".to_owned(), EditorDataType::Modulation);
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::SensorAdjust => {
                graph.add_input_param(
                    node_id,
                    "modulation".to_owned(),
                    EditorDataType::Modulation,
                    EditorValueType::Modulation,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "modulation".to_owned(), EditorDataType::Modulation);
            }
            EditorNodeTemplate::Blur
            | EditorNodeTemplate::Sharpen
            | EditorNodeTemplate::EdgeDetect
            | EditorNodeTemplate::HsvAdjust
            | EditorNodeTemplate::FlipRotate
            | EditorNodeTemplate::DomainWarp
            | EditorNodeTemplate::Scanlines
            | EditorNodeTemplate::ColorDither
            | EditorNodeTemplate::Mosaic
            | EditorNodeTemplate::Kuwahara
            | EditorNodeTemplate::PerspectiveSkew
            | EditorNodeTemplate::SliceGlitch
            | EditorNodeTemplate::BitCrush
            | EditorNodeTemplate::VoronoiCells
            | EditorNodeTemplate::Crop
            | EditorNodeTemplate::Tile
            | EditorNodeTemplate::Emboss
            | EditorNodeTemplate::ColorGrid => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            // These six all share the same shape: one Image input/output
            // plus one Modulation input per scalar parameter (see the
            // "Modulate" collapsing section in `bottom_ui`), each always
            // connectable (never hard-required -- unwired reproduces the
            // exact old uniform behavior). Pulled out of the generic
            // single-image-in/out arm above because of those extra ports.
            // Plain image-in/image-out. Their toggle-able Modulation
            // ports are NOT added here -- the generic block after this
            // match appends the modulation ports for *any* node kind
            // whose drawer is open, so these arms only declare the image
            // pipe. (Round 16d generalized this so every modulatable node
            // shares one gating path instead of repeating it per arm.)
            EditorNodeTemplate::Gamma
            | EditorNodeTemplate::HueRotate
            | EditorNodeTemplate::ThresholdHard
            | EditorNodeTemplate::BrightnessContrast
            | EditorNodeTemplate::ColorBalance
            | EditorNodeTemplate::Levels => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::Monitor => {
                graph.add_input_param(
                    node_id,
                    "modulation".to_owned(),
                    EditorDataType::Modulation,
                    EditorValueType::Modulation,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "modulation".to_owned(), EditorDataType::Modulation);
            }
            EditorNodeTemplate::Field => {
                graph.add_output_param(node_id, "modulation".to_owned(), EditorDataType::Modulation);
            }
            EditorNodeTemplate::Curve | EditorNodeTemplate::AudioReactive => {
                graph.add_output_param(node_id, "modulation".to_owned(), EditorDataType::Modulation);
            }
            EditorNodeTemplate::VideoFrameIn | EditorNodeTemplate::VideoFrameInB | EditorNodeTemplate::VideoFramePicker | EditorNodeTemplate::LiveInput => {
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::ContourLines
            | EditorNodeTemplate::Halftone
            | EditorNodeTemplate::ChromaticAberration
            | EditorNodeTemplate::Bloom
            | EditorNodeTemplate::ExtractChannel
            | EditorNodeTemplate::CmykHalftone
            | EditorNodeTemplate::FlowField
            | EditorNodeTemplate::AsciiDither
            | EditorNodeTemplate::JpegGlitch
            | EditorNodeTemplate::ToneCurve
            | EditorNodeTemplate::PolarCoords
            | EditorNodeTemplate::Kaleidoscope
            | EditorNodeTemplate::Feedback
            | EditorNodeTemplate::ColorRamp
            | EditorNodeTemplate::ApplyLut
            | EditorNodeTemplate::RiemersmaDither => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::GradientMap => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_input_param(
                    node_id,
                    "palette".to_owned(),
                    EditorDataType::Palette,
                    EditorValueType::Palette,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::BuiltinPalette => {
                graph.add_output_param(node_id, "palette".to_owned(), EditorDataType::Palette);
            }
            EditorNodeTemplate::CombineChannels => {
                for port in ["a", "b", "c"] {
                    graph.add_input_param(
                        node_id,
                        port.to_owned(),
                        EditorDataType::Image,
                        EditorValueType::Image,
                        ene::InputParamKind::ConnectionOnly,
                        true,
                    );
                }
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::VideoFrameOut => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
            }
            EditorNodeTemplate::ModMath => {
                for port in ["a", "b"] {
                    graph.add_input_param(
                        node_id,
                        port.to_owned(),
                        EditorDataType::Modulation,
                        EditorValueType::Modulation,
                        ene::InputParamKind::ConnectionOnly,
                        true,
                    );
                }
                graph.add_output_param(node_id, "modulation".to_owned(), EditorDataType::Modulation);
            }
            EditorNodeTemplate::Vignette => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_input_param(
                    node_id,
                    "strength_input".to_owned(),
                    EditorDataType::Scalar,
                    EditorValueType::Scalar,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::Checkerboard
            | EditorNodeTemplate::Gradient
            | EditorNodeTemplate::Bars
            | EditorNodeTemplate::TemporalNoise
            | EditorNodeTemplate::Noise => {
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::StripesPattern | EditorNodeTemplate::PatternExpr => {
                graph.add_output_param(node_id, "pattern".to_owned(), EditorDataType::Pattern);
            }
            EditorNodeTemplate::PatternWarp => {
                graph.add_input_param(
                    node_id,
                    "pattern".to_owned(),
                    EditorDataType::Pattern,
                    EditorValueType::Pattern,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "pattern".to_owned(), EditorDataType::Pattern);
            }
            EditorNodeTemplate::PatternPreview => {
                graph.add_input_param(
                    node_id,
                    "pattern".to_owned(),
                    EditorDataType::Pattern,
                    EditorValueType::Pattern,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::DisplaceImage => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                // Map port type is switchable after creation (see the
                // "Map port type" dropdown in `bottom_ui` and
                // `retype_input_port`) -- starts as whatever
                // `map_is_pattern` defaulted to for this template
                // (Image, for this one), read straight off the node's
                // own already-populated `user_data` (set moments ago by
                // `user_data()`, before this function runs -- see
                // `Graph::add_node`'s source: user_data is stored first,
                // then this closure runs).
                let map_type = if graph.nodes[node_id].user_data.map_is_pattern {
                    EditorDataType::Pattern
                } else {
                    EditorDataType::Image
                };
                graph.add_input_param(
                    node_id,
                    "map".to_owned(),
                    map_type,
                    map_type.default_value(),
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::DisplacePattern => {
                graph.add_input_param(
                    node_id,
                    "pattern".to_owned(),
                    EditorDataType::Pattern,
                    EditorValueType::Pattern,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                let map_type = if graph.nodes[node_id].user_data.map_is_pattern {
                    EditorDataType::Pattern
                } else {
                    EditorDataType::Image
                };
                graph.add_input_param(
                    node_id,
                    "map".to_owned(),
                    map_type,
                    map_type.default_value(),
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "pattern".to_owned(), EditorDataType::Pattern);
            }
            EditorNodeTemplate::Mask => {
                graph.add_input_param(
                    node_id,
                    "a".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_input_param(
                    node_id,
                    "b".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                // Mask port type is switchable after creation, same
                // mechanism as Displace's "map" port (see
                // `retype_input_port` and `SetMaskIsPattern`).
                let mask_type = if graph.nodes[node_id].user_data.map_is_pattern {
                    EditorDataType::Pattern
                } else {
                    EditorDataType::Image
                };
                graph.add_input_param(
                    node_id,
                    "mask".to_owned(),
                    mask_type,
                    mask_type.default_value(),
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::Convert => {
                let from = graph.nodes[node_id].user_data.convert_from;
                let to = graph.nodes[node_id].user_data.convert_to;
                graph.add_input_param(
                    node_id,
                    "input".to_owned(),
                    from,
                    from.default_value(),
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "output".to_owned(), to);
            }
            EditorNodeTemplate::PaletteExtract | EditorNodeTemplate::PaletteFromRegion => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "palette".to_owned(), EditorDataType::Palette);
            }
            EditorNodeTemplate::PaletteQuantize | EditorNodeTemplate::PaletteDither => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_input_param(
                    node_id,
                    "palette".to_owned(),
                    EditorDataType::Palette,
                    EditorValueType::Palette,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "image".to_owned(), EditorDataType::Image);
            }
            EditorNodeTemplate::BlueNoisePattern => {
                graph.add_output_param(node_id, "pattern".to_owned(), EditorDataType::Pattern);
            }
            EditorNodeTemplate::ImageToPattern => {
                graph.add_input_param(
                    node_id,
                    "image".to_owned(),
                    EditorDataType::Image,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "pattern".to_owned(), EditorDataType::Pattern);
            }
            EditorNodeTemplate::Number => {
                graph.add_output_param(node_id, "value".to_owned(), EditorDataType::Scalar);
            }
            EditorNodeTemplate::ColorToScalar => {
                graph.add_input_param(
                    node_id,
                    "color".to_owned(),
                    EditorDataType::Color,
                    EditorValueType::Color,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "value".to_owned(), EditorDataType::Scalar);
            }
            EditorNodeTemplate::RerouteImage | EditorNodeTemplate::RerouteMask | EditorNodeTemplate::RerouteModulation => {
                let (dt, vt) = match self {
                    EditorNodeTemplate::RerouteMask => (EditorDataType::Mask, EditorValueType::Image),
                    EditorNodeTemplate::RerouteModulation => (EditorDataType::Modulation, EditorValueType::Modulation),
                    _ => (EditorDataType::Image, EditorValueType::Image),
                };
                graph.add_input_param(node_id, "in".to_owned(), dt, vt, ene::InputParamKind::ConnectionOnly, true);
                graph.add_output_param(node_id, "out".to_owned(), dt);
            }
            EditorNodeTemplate::ScalarToColor => {
                graph.add_input_param(
                    node_id,
                    "value".to_owned(),
                    EditorDataType::Scalar,
                    EditorValueType::Scalar,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
                graph.add_output_param(node_id, "color".to_owned(), EditorDataType::Color);
            }
        }

        // Generic per-variable modulation ports: any node kind that
        // declares modulatable parameters (`modulation_ports()` non-
        // empty) gets those Modulation input ports appended here, once,
        // when its "Modulation inputs" drawer is open. Doing it in one
        // place -- rather than in each node's arm above -- is what makes
        // adding modulation to a new node kind just "list its ports in
        // `modulation_ports()`" (plus the core-function and reevaluate
        // wiring). `modulation_ports()` is empty for every node with no
        // modulatable variable, so this is a no-op for them.
        if graph.nodes[node_id].user_data.show_modulation {
            for &port in self.modulation_ports() {
                graph.add_input_param(
                    node_id,
                    port.to_owned(),
                    EditorDataType::Modulation,
                    EditorValueType::Modulation,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
            }
        }
        // The effect-mask input only exists once added (right-click menu).
        if self.has_effect_mask() && graph.nodes.get(node_id).is_some_and(|n| n.user_data.effect_mask_on) {
            graph.add_input_param(
                node_id,
                EFFECT_MASK_PORT.to_owned(),
                EditorDataType::Mask,
                EditorValueType::Image,
                ene::InputParamKind::ConnectionOnly,
                true,
            );
        }
    }
}

pub struct AllEditorNodeTemplates;

impl ene::NodeTemplateIter for AllEditorNodeTemplates {
    type Item = EditorNodeTemplate;

    fn all_kinds(&self) -> Vec<EditorNodeTemplate> {
        EditorNodeTemplate::listed().collect()
    }
}

// ---------------------------------------------------------------------
// The screen itself.
// ---------------------------------------------------------------------

type EditorState =
    ene::GraphEditorState<EditorNodeData, EditorDataType, EditorValueType, EditorNodeTemplate, EditorUserState>;

pub struct NodeEditorScreen {
    state: EditorState,
    user_state: EditorUserState,
    active_output: Option<ene::NodeId>,
    result_texture: Option<egui::TextureHandle>,
    /// The active output's last successfully evaluated buffer -- kept
    /// alongside `result_texture` (which is GPU-side and egui-specific)
    /// so non-UI code (Presets mode's export/preview, `DitherApp::apply`)
    /// can read the actual pixels this graph produced. This is the seam
    /// Phase 4's unification hangs on: Presets mode no longer runs its
    /// own separate `apply_preset` call, it just reads this.
    /// Shared with the engine's cache (no per-eval copy).
    last_result: Option<dgraph::ImageRef>,
    status: String,
    /// Where the next "Add to Canvas" click from the Node Library panel
    /// places a node -- nudged each time so repeated clicks don't stack
    /// nodes exactly on top of each other.
    next_library_pos: egui::Pos2,
    /// Phase 5: the GPU compute context, if one could be acquired at
    /// startup (`None` on any failure -- no adapter, headless CI, ...).
    /// `gpu_enabled` is the user-facing toggle; the GPU path is only
    /// actually used when both this is `Some` *and* `gpu_enabled` is
    /// true.
    gpu: Option<crate::gpu::GpuContext>,
    gpu_enabled: bool,
    /// Phase 16e: live-preview speedup. When `> 1`, the interactive
    /// preview downscales every Image Input's source by this integer
    /// factor before evaluating, so dragging a slider re-runs the whole
    /// graph on far fewer pixels. `1` = full resolution (no change).
    /// Exports and one-shot applies always evaluate at full resolution
    /// regardless -- see `reevaluate_scaled`'s callers.
    preview_downscale: u32,
    /// Video mode (16d): the loaded video's extracted frames + metadata,
    /// `None` until "Load Video" succeeds. `video_input_path` is the
    /// original file (kept for audio when re-encoding); `video_frame` is
    /// which extracted frame is currently loaded as the graph's source to
    /// work on. See the Video panel in `ui` and `start_video_render`.
    video_session: Option<crate::video::VideoSession>,
    video_input_path: Option<PathBuf>,
    video_frame: usize,
    /// Keyframing (16f): the current video frame fed to `Video Frame In`
    /// nodes, and the current time (`0..1` through the clip) fed to
    /// `Curve` nodes. The working-frame scrubber sets both while editing;
    /// the render loop advances them per frame.
    video_current_frame: Option<Buffer>,
    current_time: f32,
    /// Second video source (for `Video Frame In B` -- e.g. warping video
    /// A's frames by video B's). Its frames are advanced in lockstep with
    /// the primary video (clamped to B's length).
    video_session_b: Option<crate::video::VideoSession>,
    video_input_path_b: Option<PathBuf>,
    video_current_frame_b: Option<Buffer>,
    /// Output-video frame-rate override (fps). `0` means keep the source
    /// clip's rate; any positive value re-encodes the export at that rate.
    export_fps: f32,
    /// Set for exactly one evaluation when the timeline should advance a
    /// frame (per-frame video render, or a scrub): Feedback nodes capture
    /// their output into `feedback_prev` only on those evals, so trails
    /// build up frame-by-frame rather than on every interactive re-eval.
    advance_feedback: bool,
    /// Node Library panel: live search text and the selected category tab
    /// (`None` = the "All" tab). Search, when non-empty, overrides the tab
    /// and matches across every category.
    library_search: String,
    library_category: Option<NodeCategory>,
    /// Auto preview resolution: when on, `preview_downscale` is adjusted
    /// after each interactive eval to keep it responsive. `last_eval_ms`
    /// is the most recent graph-evaluation time (ms), shown in the panel.
    auto_preview: bool,
    last_eval_ms: f32,
    /// Canvas right-click "add node" popup: `(screen_pos, graph_pos)` of
    /// where it opened (screen for the popup, graph-space for the new
    /// node), plus its live search text. `None` = closed.
    add_menu: Option<(egui::Pos2, egui::Pos2)>,
    add_menu_search: String,
    /// Linear-light (gamma-correct) dithering: when on, every black/white
    /// dither node gets an implicit sRGB->linear conversion in front of
    /// it, so dot density matches actual light output. Saved per project.
    linear_dither: bool,
    /// Undo/redo history: compact JSON snapshots (`to_project`) of past and
    /// undone states, plus the last committed state. A new step is
    /// committed once an edit gesture ends (mouse released, no text field
    /// focused) and the graph actually differs from `committed`.
    undo_stack: Vec<String>,
    redo_stack: Vec<String>,
    committed: Option<String>,
    history_dirty: bool,
    history_last_check: std::time::Instant,
    /// The canvas rect from the last frame (for keyboard-opened menus).
    last_editor_rect: egui::Rect,
    /// Runtime data (see `RuntimeData`) of nodes that left the graph --
    /// deleted, or replaced by a preset load -- keyed by uid, so undoing
    /// back to a state that had them restores their images. Moved, never
    /// copied; cleared when a new document is opened.
    runtime_stash: HashMap<u64, RuntimeData>,
    runtime_stash_order: std::collections::VecDeque<u64>,
    /// Bumped every time a new preview result is produced, so the scopes
    /// only recompute when the output actually changed.
    result_generation: u64,
    scope_cache: Option<ScopeCache>,
    /// Animate-a-still: length/rate of the rendered animation, and (while
    /// one renders) its duration so audio-reactive nodes map time right.
    anim_frames: u32,
    anim_fps: f32,
    timeline_override_secs: Option<f32>,
    /// Frame index of the frame being rendered (None when not rendering).
    render_frame: Option<u32>,
    /// A/B wipe compare: a second node shown on the far side of a wipe
    /// line in the preview (display only; exports are unaffected).
    compare_output: Option<ene::NodeId>,
    compare_wipe: f32,
    compare_vertical: bool,
    /// Built sub-graphs of Group nodes (keyed by the group's editor id,
    /// with a content signature), images of nodes that live inside
    /// groups (by node uid), and an Ungroup requested from a node button.
    group_subs: HashMap<GroupPath, (u64, EditorState)>,
    /// Group project -> its content hash, so an unchanged group isn't
    /// re-serialised to JSON on every evaluation. Holding the Arc keeps
    /// the pointer comparison sound (no address reuse).
    group_sig_memo: HashMap<GroupPath, (std::sync::Arc<ProjectFile>, u64)>,
    /// Bumped whenever stateful nodes inside groups capture a new frame.
    group_state_gen: u64,
    group_images: HashMap<u64, (Buffer, Option<PathBuf>)>,
    pending_ungroup: Option<ene::NodeId>,
    /// Live playback of the video (or the still's animation) in the preview.
    playing: bool,
    play_loop: bool,
    play_clock: Option<std::time::Instant>,
    play_accum: f32,
    play_last_frame: Option<std::time::Instant>,
    play_fps: f32,
    /// Global soundtrack (Video panel): used for export and by any audio
    /// node without its own file.
    soundtrack: Option<(PathBuf, std::sync::Arc<dither_core::dither::audio::AudioEnvelope>)>,
    /// Editing inside a group (see `enter_group`).
    group_stack: Vec<GroupFrame>,
    group_input_images: [Option<(Buffer, u32)>; 2],
    pending_open_group: Option<ene::NodeId>,
    /// A Video Frame In node's Load Video button was pressed (B = true).
    pending_video_dialog: Option<bool>,
    /// Why the last video load failed (shown on Video Frame In).
    video_error: Option<String>,
    /// Background video load in progress (job, is video B).
    video_load: Option<(crate::video::VideoLoad, bool)>,
    video_load_preview_shown: bool,
    /// Decoded video frames for Video Frame Picker (small LRU).
    /// Running live captures (key = device|size|fps) and the device list.
    live: HashMap<String, crate::video::LiveCapture>,
    live_seen_gen: u64,
    live_devices: Vec<(String, String)>,
    /// MIDI / OSC input and Learn state.
    control: crate::control::ControlHub,
    control_seen_gen: u64,
    learning: Option<ene::NodeId>,
    learn_from_gen: u64,
    /// Last painted point on the preview (for spacing brush dabs).
    paint_last: Option<egui::Pos2>,
    /// First-run welcome / help window.
    welcome_open: bool,
    /// Render resolution divisor (1 = full, 2 = half...).
    render_downscale: u32,
    /// A headless copy used for background rendering (no preview texture).
    headless: bool,
    /// The background render, if one is running.
    bg_render: Option<BgRender>,
    /// Random number state for Shuffle / Randomise.
    rng_state: u64,
    /// "Update preview when I let go" (instead of live while dragging).
    preview_on_release: bool,
    pending_reeval: bool,
    /// Pre-rendered playback: preview frames kept after the first pass so
    /// later loops play at full speed. Cleared on any edit.
    play_cache_on: bool,
    play_cache: HashMap<u32, egui::TextureHandle>,
    in_play_advance: bool,
    /// Pre-render of every frame into the playback cache: (next, total).
    prerender: Option<(u32, u32)>,
    /// Preview paused: edits are remembered and applied on resume.
    preview_paused: bool,
    /// Template gallery thumbnails (by template index) and the source
    /// they were made from.
    template_thumbs: HashMap<usize, egui::TextureHandle>,
    template_thumb_sig: u64,
    /// UI upgrades: theme, panels, pop-out preview, simple mode, node
    /// thumbnails / info, start screen, recent projects.
    theme: u8,
    applied_theme: Option<u16>,
    /// Accent colour (index into `ACCENTS`).
    accent: u8,
    /// Performance mode: full-screen preview window + scene slots (1-9).
    performance: bool,
    scenes: [Option<String>; 9],
    show_library: bool,
    show_preview_panel: bool,
    preview_popout: bool,
    simple_mode: bool,
    node_thumbs_on: bool,
    node_thumb_tex: HashMap<ene::NodeId, egui::TextureHandle>,
    /// Which engine output each thumbnail was made from (Arc pointer), so
    /// unchanged nodes aren't re-downscaled and re-uploaded every eval.
    node_thumb_src: HashMap<ene::NodeId, usize>,
    node_info: HashMap<ene::NodeId, String>,
    show_minimap: bool,
    recent: Vec<PathBuf>,
    start_screen: bool,
    /// Settings window.
    settings_open: bool,
    /// Frames/comments drawn behind nodes (saved with the project).
    frames: Vec<FrameBox>,
    /// Right-click menus: (screen position, node) / (position, frame index).
    node_menu: Option<(egui::Pos2, ene::NodeId)>,
    frame_menu: Option<(egui::Pos2, usize)>,
    /// A/B snapshots of the whole graph and which one is showing.
    ab: [Option<String>; 2],
    ab_current: usize,
    /// Render queue (see extras.rs).
    render_queue: Vec<extras::QueueItem>,
    queue_running: bool,
    queue_open: bool,
    /// Proxy factor of the loaded video (1 = full size).
    video_proxy: u32,
    /// Saved presets and groups for the library's Custom section.
    custom_items: Option<Vec<extras::CustomItem>>,
    /// Image signatures already written by autosave (skip unchanged ones).
    autosave_sigs: std::sync::Mutex<HashMap<u64, u64>>,
    /// Randomise leaves seeds alone.
    seed_lock: bool,
    /// Palette Extract "whole clip": frames sampled across the video, tiled.
    clip_montage_cache: std::sync::Mutex<Option<(String, dgraph::ImageRef)>>,
    /// Redesign shell state (see node_editor/shell.rs).
    app_actions: Vec<AppAction>,
    autosave_available: bool,
    palette_open: bool,
    palette_query: String,
    palette_sel: usize,
    lib_thumbs: HashMap<EditorNodeTemplate, Option<egui::TextureHandle>>,
    lib_thumb_budget: u32,
    lib_collapsed: HashSet<NodeCategory>,
    thumb_scratch: Option<Box<NodeEditorScreen>>,
    sample_img: Option<Buffer>,
    wire_anim: bool,
    tl_drag_key: Option<(ene::NodeId, usize, usize)>,
    beat_cache: Option<(u64, Vec<f32>)>,
    pending_exit_group: bool,
    /// Help menu: which help window is open, the node-reference search,
    /// and the cached System check report.
    help_page: Option<help::HelpPage>,
    help_search: String,
    help_syscheck: Option<String>,
    /// Templates window.
    templates_open: bool,
    templates: Vec<TemplateEntry>,
    template_search: String,
    template_save_name: String,
    template_save_desc: String,
    template_save_tags: String,
    frame_cache: std::sync::Mutex<(HashMap<PathBuf, std::sync::Arc<Buffer>>, std::collections::VecDeque<PathBuf>)>,
    engine_cache: Option<EngineCache>,
    render_job: Option<RenderJob>,
}

/// The evaluation engine kept alive between re-evaluations (Batch 7).
/// Previously a brand-new engine was built -- and every node recomputed --
/// on every single edit. Now each editor node's change `fingerprint` is
/// compared to last time and only nodes that actually changed get a new
/// kind; the engine's own dirty propagation then recomputes just them and
/// whatever is downstream, while everything upstream/unrelated is served
/// from its per-node cache.
/// Parameter drivers: the numeric settings each node kind reads (derived
/// from `build_kind`), so any of them can be animated by a modulation
/// source.
impl EditorNodeTemplate {
    fn driver_fields(&self) -> &'static [&'static str] {
        match self {
            EditorNodeTemplate::ApplyLut => &["lut_mix"],
            EditorNodeTemplate::AsciiDither => &["ascii_cell"],
            EditorNodeTemplate::AudioReactive => &["audio_gain", "audio_smooth", "audio_floor"],
            EditorNodeTemplate::Bars => &["gen_width", "gen_height", "stripes_angle", "stripes_spacing", "stripes_thickness", "bars_softness"],
            EditorNodeTemplate::BayerPattern => &["bayer_size", "pattern_threshold", "pattern_contrast"],
            EditorNodeTemplate::BeatPulse => &["beat_sensitivity", "beat_min_gap", "beat_bpm", "beat_attack", "beat_decay"],
            EditorNodeTemplate::BitCrush => &["bit_crush_bits"],
            EditorNodeTemplate::Blend => &["blend_mix"],
            EditorNodeTemplate::BlockDisplace => &["block_size", "block_max_offset", "block_seed"],
            EditorNodeTemplate::Bloom => &["bloom_threshold", "blur_radius", "bloom_intensity"],
            EditorNodeTemplate::BlueNoisePattern => &["bayer_size", "block_seed", "pattern_threshold", "pattern_contrast"],
            EditorNodeTemplate::Blur => &["blur_radius"],
            EditorNodeTemplate::BrightnessContrast => &["brightness", "contrast"],
            EditorNodeTemplate::Checkerboard => &["gen_width", "gen_height", "gen_cell_size"],
            EditorNodeTemplate::ChromaticAberration => &["chroma_amount"],
            EditorNodeTemplate::ClusteredDotPattern => &["bayer_size", "pattern_threshold", "pattern_contrast"],
            EditorNodeTemplate::CmykHalftone => &["cmyk_cell"],
            EditorNodeTemplate::ColorBalance => &["cb_shadows", "cb_midtones", "cb_highlights"],
            EditorNodeTemplate::ColorDither => &["quantize_levels"],
            EditorNodeTemplate::ColorGrid => &["color_grid_interval", "sample_chunk_radius", "color_grid_brightness_mix", "blend_mix"],
            EditorNodeTemplate::ContourLines => &["contour_bands", "contour_thickness"],
            EditorNodeTemplate::Convert => &["pattern_cells_w", "pattern_cells_h", "gen_width", "gen_height", "palette_size"],
            EditorNodeTemplate::Crop => &["crop_x0", "crop_y0", "crop_x1", "crop_y1"],
            EditorNodeTemplate::Datamosh => &["mosh_block", "mosh_search", "mosh_amplify", "mosh_residual", "mosh_heal", "mosh_start"],
            EditorNodeTemplate::DatamoshBloom => &["mosh_block", "mosh_search", "mosh_amplify", "mosh_residual", "mosh_heal", "mosh_start"],
            EditorNodeTemplate::DatamoshTransition => &["mosh_block", "mosh_search", "mosh_amplify", "mosh_residual", "mosh_heal", "mosh_start"],
            EditorNodeTemplate::DisplaceImage => &["displace_x_strength", "displace_y_strength"],
            EditorNodeTemplate::DisplacePattern => &["displace_amount"],
            EditorNodeTemplate::DomainWarp => &["warp_amount", "distort_scale"],
            EditorNodeTemplate::Downscale => &["downscale_factor"],
            EditorNodeTemplate::Emboss => &["sharpen_amount", "stripes_angle"],
            EditorNodeTemplate::Feedback => &["feedback_decay"],
            EditorNodeTemplate::Field => &["gen_width", "gen_height", "field_cx", "field_cy", "field_angle", "field_phase", "field_scale"],
            EditorNodeTemplate::FlowField => &["flow_spacing", "flow_length"],
            EditorNodeTemplate::Gamma => &["gamma_value"],
            EditorNodeTemplate::Gradient => &["gen_width", "gen_height"],
            EditorNodeTemplate::GroupKnob => &["knob_value"],
            EditorNodeTemplate::Halftone => &["halftone_cell", "halftone_angle"],
            EditorNodeTemplate::HsvAdjust => &["hue_shift", "sat_mul", "val_mul"],
            EditorNodeTemplate::HueRotate => &["hue_shift"],
            EditorNodeTemplate::ImageStats => &["stats_gain"],
            EditorNodeTemplate::ImageToPattern => &["pattern_cells_w", "pattern_cells_h"],
            EditorNodeTemplate::JpegGlitch => &["jpeg_quality", "jpeg_block_shift", "jpeg_corruption", "jpeg_seed"],
            EditorNodeTemplate::Kaleidoscope => &["kaleido_segments", "kaleido_angle", "warp_cx", "warp_cy"],
            EditorNodeTemplate::Kuwahara => &["blur_radius"],
            EditorNodeTemplate::Levels => &["brightness", "contrast", "gamma_value"],
            EditorNodeTemplate::Lfo => &["lfo_rate", "lfo_phase", "lfo_duty", "lfo_min", "lfo_max", "lfo_seed"],
            EditorNodeTemplate::LineContour => &["line_spacing", "line_thickness", "line_amount", "line_dot_spacing", "line_noise_amount", "line_noise_length", "line_noise_speed", "line_noise_spike"],
            EditorNodeTemplate::ModMath => &["mod_a_const", "mod_b_const", "mod_mix"],
            EditorNodeTemplate::ModMix => &["modmix_amount"],
            EditorNodeTemplate::ModulatedDiffuse => &["line_scale", "warp_scale"],
            EditorNodeTemplate::Mosaic => &["gen_cell_size"],
            EditorNodeTemplate::MotionSmear => &["mosh_block", "mosh_search", "mosh_amplify", "mosh_residual", "mosh_heal", "mosh_start"],
            EditorNodeTemplate::MotionTransfer => &["mosh_block", "mosh_search", "mosh_amplify", "mosh_residual", "mosh_heal", "mosh_start"],
            EditorNodeTemplate::Noise => &["gen_width", "gen_height", "noise_scale", "noise_octaves", "noise_gen_seed", "noise_speed"],
            EditorNodeTemplate::NoiseOverlay => &["noise_amount", "noise_seed"],
            EditorNodeTemplate::Number => &["number_value"],
            EditorNodeTemplate::PaletteDither => &["bayer_size"],
            EditorNodeTemplate::PaletteExtract => &["palette_size"],
            EditorNodeTemplate::PaletteFromRegion => &["sample_x", "sample_y", "sample_chunk_radius", "palette_size"],
            EditorNodeTemplate::PatternExpr => &["bayer_size", "pattern_threshold", "pattern_contrast"],
            EditorNodeTemplate::PatternPreview => &["gen_width", "gen_height"],
            EditorNodeTemplate::PatternWarp => &["warp_amount", "distort_scale"],
            EditorNodeTemplate::PerspectiveSkew => &["perspective_skew"],
            EditorNodeTemplate::PinchBulge => &["warp_amount", "vignette_radius", "sample_x", "sample_y"],
            EditorNodeTemplate::PixelSort => &["pixel_sort_low", "pixel_sort_high"],
            EditorNodeTemplate::PolarCoords => &["warp_cx", "warp_cy"],
            EditorNodeTemplate::Quantize => &["quantize_levels"],
            EditorNodeTemplate::Ripple => &["warp_amount", "distort_scale", "sample_x", "sample_y"],
            EditorNodeTemplate::SampleColor => &["sample_x", "sample_y", "sample_chunk_radius"],
            EditorNodeTemplate::Scanlines => &["scanline_spacing", "scanline_thickness", "scanline_strength"],
            EditorNodeTemplate::Sensor => &["sensor_area"],
            EditorNodeTemplate::SensorAdjust => &["sensor_gain", "sensor_gamma", "blur_radius"],
            EditorNodeTemplate::Sharpen => &["sharpen_amount", "blur_radius"],
            EditorNodeTemplate::SignalMod => &["sig_depth", "sig_freq", "sig_angle"],
            EditorNodeTemplate::SliceGlitch => &["block_size", "block_max_offset", "block_seed"],
            EditorNodeTemplate::StripesPattern => &["bayer_size", "stripes_angle", "stripes_phase", "stripes_spacing", "stripes_thickness", "pattern_threshold", "pattern_contrast"],
            EditorNodeTemplate::TemporalNoise => &["gen_width", "gen_height", "temporal_scale", "temporal_seed", "temporal_speed"],
            EditorNodeTemplate::ThresholdHard => &["threshold_value"],
            EditorNodeTemplate::Tile => &["pattern_cells_w", "pattern_cells_h"],
            EditorNodeTemplate::TimeDisplace => &["slit_depth", "slit_block"],
            EditorNodeTemplate::Transfer => &["xfer_amount", "xfer_radius"],
            EditorNodeTemplate::Twirl => &["twirl_strength", "twirl_radius", "warp_cx", "warp_cy"],
            EditorNodeTemplate::UpscaleNearest => &["upscale_factor"],
            EditorNodeTemplate::Vhs => &["vhs_bleed", "vhs_tracking", "vhs_noise", "vhs_wobble", "vhs_fade", "vhs_seed"],
            EditorNodeTemplate::Vignette => &["vignette_strength", "vignette_radius"],
            EditorNodeTemplate::VoronoiCells => &["pattern_cells_w", "block_seed"],
            EditorNodeTemplate::VideoFramePicker => &["picker_frame"],
            EditorNodeTemplate::ScanJitter => &["jitter_amount", "jitter_flicker", "jitter_band"],
            t if t.fx_kind().is_some() => &FX_FIELDS[..t.fx_kind().map(|k| k.params().len()).unwrap_or(0)],
            EditorNodeTemplate::ShapeMask => &["mask_cx", "mask_cy", "mask_w", "mask_h", "mask_angle", "mask_feather"],
            _ => &[],
        }
    }
}

/// Driver field names for Fx parameters ("fx0".."fx7").
static FX_FIELDS: [&str; 8] = ["fx0", "fx1", "fx2", "fx3", "fx4", "fx5", "fx6", "fx7"];

fn fx_index(name: &str) -> Option<usize> {
    name.strip_prefix("fx").and_then(|n| n.parse::<usize>().ok()).filter(|i| *i < 8)
}

/// Readable name of a driver field, using the Fx parameter names.
fn pretty_field_for(t: EditorNodeTemplate, name: &str) -> String {
    if let (Some(k), Some(i)) = (t.fx_kind(), fx_index(name)) {
        if let Some(spec) = k.params().get(i) {
            return spec.name.to_owned();
        }
    }
    pretty_field(name)
}

fn set_driver_field(d: &mut EditorNodeData, name: &str, v: f32) {
    if let Some(i) = fx_index(name) {
        d.fx[i] = v;
        return;
    }
    match name {
        "picker_frame" => d.picker_frame = v.round() as i32,
        "jitter_amount" => d.jitter_amount = v,
        "jitter_flicker" => d.jitter_flicker = v,
        "jitter_band" => d.jitter_band = v.round().max(1.0) as u32,
        "line_noise_amount" => d.line_noise_amount = v,
        "line_noise_length" => d.line_noise_length = v,
        "line_noise_speed" => d.line_noise_speed = v,
        "line_noise_spike" => d.line_noise_spike = v,
        "mask_cx" => d.mask_cx = v,
        "mask_cy" => d.mask_cy = v,
        "mask_w" => d.mask_w = v,
        "mask_h" => d.mask_h = v,
        "mask_angle" => d.mask_angle = v,
        "mask_feather" => d.mask_feather = v,
        "ascii_cell" => d.ascii_cell = v.round().max(0.0) as u32,
        "audio_floor" => d.audio_floor = v,
        "audio_gain" => d.audio_gain = v,
        "audio_smooth" => d.audio_smooth = v,
        "bars_softness" => d.bars_softness = v,
        "bayer_size" => d.bayer_size = v.round().max(0.0) as u32,
        "beat_attack" => d.beat_attack = v,
        "beat_bpm" => d.beat_bpm = v,
        "beat_decay" => d.beat_decay = v,
        "beat_min_gap" => d.beat_min_gap = v,
        "beat_sensitivity" => d.beat_sensitivity = v,
        "bit_crush_bits" => d.bit_crush_bits = v.round().max(0.0) as u32,
        "blend_mix" => d.blend_mix = v,
        "block_max_offset" => d.block_max_offset = v.round().max(0.0) as u32,
        "block_seed" => d.block_seed = v.round().max(0.0) as u32,
        "block_size" => d.block_size = v.round().max(0.0) as u32,
        "bloom_intensity" => d.bloom_intensity = v,
        "bloom_threshold" => d.bloom_threshold = v,
        "blur_radius" => d.blur_radius = v.round().max(0.0) as u32,
        "brightness" => d.brightness = v,
        "cb_highlights" => d.cb_highlights = v,
        "cb_midtones" => d.cb_midtones = v,
        "cb_shadows" => d.cb_shadows = v,
        "chroma_amount" => d.chroma_amount = v,
        "cmyk_cell" => d.cmyk_cell = v.round().max(0.0) as u32,
        "color_grid_brightness_mix" => d.color_grid_brightness_mix = v,
        "color_grid_interval" => d.color_grid_interval = v.round().max(0.0) as u32,
        "contour_bands" => d.contour_bands = v.round().max(0.0) as u32,
        "contour_thickness" => d.contour_thickness = v.round().max(0.0) as u32,
        "contrast" => d.contrast = v,
        "crop_x0" => d.crop_x0 = v,
        "crop_x1" => d.crop_x1 = v,
        "crop_y0" => d.crop_y0 = v,
        "crop_y1" => d.crop_y1 = v,
        "displace_amount" => d.displace_amount = v,
        "displace_x_strength" => d.displace_x_strength = v,
        "displace_y_strength" => d.displace_y_strength = v,
        "distort_scale" => d.distort_scale = v,
        "downscale_factor" => d.downscale_factor = v.round().max(0.0) as u32,
        "feedback_decay" => d.feedback_decay = v,
        "field_angle" => d.field_angle = v,
        "field_cx" => d.field_cx = v,
        "field_cy" => d.field_cy = v,
        "field_phase" => d.field_phase = v,
        "field_scale" => d.field_scale = v,
        "flow_length" => d.flow_length = v,
        "flow_spacing" => d.flow_spacing = v.round().max(0.0) as u32,
        "gamma_value" => d.gamma_value = v,
        "gen_cell_size" => d.gen_cell_size = v.round().max(0.0) as u32,
        "gen_height" => d.gen_height = v.round().max(0.0) as u32,
        "gen_width" => d.gen_width = v.round().max(0.0) as u32,
        "halftone_angle" => d.halftone_angle = v,
        "halftone_cell" => d.halftone_cell = v.round().max(0.0) as u32,
        "hue_shift" => d.hue_shift = v,
        "jpeg_block_shift" => d.jpeg_block_shift = v.round().max(0.0) as u32,
        "jpeg_corruption" => d.jpeg_corruption = v,
        "jpeg_quality" => d.jpeg_quality = v,
        "jpeg_seed" => d.jpeg_seed = v.round().max(0.0) as u32,
        "kaleido_angle" => d.kaleido_angle = v,
        "kaleido_segments" => d.kaleido_segments = v.round().max(0.0) as u32,
        "knob_value" => d.knob_value = v,
        "lfo_duty" => d.lfo_duty = v,
        "lfo_max" => d.lfo_max = v,
        "lfo_min" => d.lfo_min = v,
        "lfo_phase" => d.lfo_phase = v,
        "lfo_rate" => d.lfo_rate = v,
        "lfo_seed" => d.lfo_seed = v.round().max(0.0) as u32,
        "line_amount" => d.line_amount = v,
        "line_dot_spacing" => d.line_dot_spacing = v.round().max(0.0) as u32,
        "line_scale" => d.line_scale = v,
        "line_spacing" => d.line_spacing = v.round().max(0.0) as u32,
        "line_thickness" => d.line_thickness = v.round().max(0.0) as u32,
        "lut_mix" => d.lut_mix = v,
        "mod_a_const" => d.mod_a_const = v,
        "mod_b_const" => d.mod_b_const = v,
        "mod_mix" => d.mod_mix = v,
        "modmix_amount" => d.modmix_amount = v,
        "mosh_amplify" => d.mosh_amplify = v,
        "mosh_block" => d.mosh_block = v.round().max(0.0) as u32,
        "mosh_heal" => d.mosh_heal = v,
        "mosh_residual" => d.mosh_residual = v,
        "mosh_search" => d.mosh_search = v.round().max(0.0) as u32,
        "mosh_start" => d.mosh_start = v.round().max(0.0) as u32,
        "noise_amount" => d.noise_amount = v,
        "noise_gen_seed" => d.noise_gen_seed = v.round().max(0.0) as u32,
        "noise_octaves" => d.noise_octaves = v.round().max(0.0) as u32,
        "noise_scale" => d.noise_scale = v.round().max(0.0) as u32,
        "noise_seed" => d.noise_seed = v.round().max(0.0) as u32,
        "noise_speed" => d.noise_speed = v,
        "number_value" => d.number_value = v,
        "palette_size" => d.palette_size = v.round().max(0.0) as u32,
        "pattern_cells_h" => d.pattern_cells_h = v.round().max(0.0) as u32,
        "pattern_cells_w" => d.pattern_cells_w = v.round().max(0.0) as u32,
        "pattern_contrast" => d.pattern_contrast = v,
        "pattern_threshold" => d.pattern_threshold = v,
        "perspective_skew" => d.perspective_skew = v,
        "pixel_sort_high" => d.pixel_sort_high = v,
        "pixel_sort_low" => d.pixel_sort_low = v,
        "quantize_levels" => d.quantize_levels = v.round().max(0.0) as u32,
        "sample_chunk_radius" => d.sample_chunk_radius = v.round().max(0.0) as u32,
        "sample_x" => d.sample_x = v,
        "sample_y" => d.sample_y = v,
        "sat_mul" => d.sat_mul = v,
        "scanline_spacing" => d.scanline_spacing = v.round().max(0.0) as u32,
        "scanline_strength" => d.scanline_strength = v,
        "scanline_thickness" => d.scanline_thickness = v.round().max(0.0) as u32,
        "sensor_area" => d.sensor_area = v.round().max(0.0) as u32,
        "sensor_gain" => d.sensor_gain = v,
        "sensor_gamma" => d.sensor_gamma = v,
        "sharpen_amount" => d.sharpen_amount = v,
        "sig_angle" => d.sig_angle = v,
        "sig_depth" => d.sig_depth = v,
        "sig_freq" => d.sig_freq = v,
        "slit_block" => d.slit_block = v.round().max(0.0) as u32,
        "slit_depth" => d.slit_depth = v.round().max(0.0) as u32,
        "stats_gain" => d.stats_gain = v,
        "stripes_angle" => d.stripes_angle = v,
        "stripes_phase" => d.stripes_phase = v,
        "stripes_spacing" => d.stripes_spacing = v.round().max(0.0) as u32,
        "stripes_thickness" => d.stripes_thickness = v.round().max(0.0) as u32,
        "temporal_scale" => d.temporal_scale = v.round().max(0.0) as u32,
        "temporal_seed" => d.temporal_seed = v.round().max(0.0) as u32,
        "temporal_speed" => d.temporal_speed = v,
        "threshold_value" => d.threshold_value = v,
        "twirl_radius" => d.twirl_radius = v,
        "twirl_strength" => d.twirl_strength = v,
        "upscale_factor" => d.upscale_factor = v.round().max(0.0) as u32,
        "val_mul" => d.val_mul = v,
        "vhs_bleed" => d.vhs_bleed = v,
        "vhs_fade" => d.vhs_fade = v,
        "vhs_noise" => d.vhs_noise = v,
        "vhs_seed" => d.vhs_seed = v.round().max(0.0) as u32,
        "vhs_tracking" => d.vhs_tracking = v,
        "vhs_wobble" => d.vhs_wobble = v,
        "vignette_radius" => d.vignette_radius = v,
        "vignette_strength" => d.vignette_strength = v,
        "warp_amount" => d.warp_amount = v,
        "warp_cx" => d.warp_cx = v,
        "warp_cy" => d.warp_cy = v,
        "warp_scale" => d.warp_scale = v,
        "xfer_amount" => d.xfer_amount = v,
        "xfer_radius" => d.xfer_radius = v.round().max(0.0) as u32,
        _ => {}
    }
}

fn get_driver_field(d: &EditorNodeData, name: &str) -> f32 {
    if let Some(i) = fx_index(name) {
        return d.fx[i];
    }
    match name {
        "picker_frame" => d.picker_frame as f32,
        "jitter_amount" => d.jitter_amount,
        "jitter_flicker" => d.jitter_flicker,
        "jitter_band" => d.jitter_band as f32,
        "line_noise_amount" => d.line_noise_amount,
        "line_noise_length" => d.line_noise_length,
        "line_noise_speed" => d.line_noise_speed,
        "line_noise_spike" => d.line_noise_spike,
        "mask_cx" => d.mask_cx,
        "mask_cy" => d.mask_cy,
        "mask_w" => d.mask_w,
        "mask_h" => d.mask_h,
        "mask_angle" => d.mask_angle,
        "mask_feather" => d.mask_feather,
        "ascii_cell" => d.ascii_cell as f32,
        "audio_floor" => d.audio_floor as f32,
        "audio_gain" => d.audio_gain as f32,
        "audio_smooth" => d.audio_smooth as f32,
        "bars_softness" => d.bars_softness as f32,
        "bayer_size" => d.bayer_size as f32,
        "beat_attack" => d.beat_attack as f32,
        "beat_bpm" => d.beat_bpm as f32,
        "beat_decay" => d.beat_decay as f32,
        "beat_min_gap" => d.beat_min_gap as f32,
        "beat_sensitivity" => d.beat_sensitivity as f32,
        "bit_crush_bits" => d.bit_crush_bits as f32,
        "blend_mix" => d.blend_mix as f32,
        "block_max_offset" => d.block_max_offset as f32,
        "block_seed" => d.block_seed as f32,
        "block_size" => d.block_size as f32,
        "bloom_intensity" => d.bloom_intensity as f32,
        "bloom_threshold" => d.bloom_threshold as f32,
        "blur_radius" => d.blur_radius as f32,
        "brightness" => d.brightness as f32,
        "cb_highlights" => d.cb_highlights as f32,
        "cb_midtones" => d.cb_midtones as f32,
        "cb_shadows" => d.cb_shadows as f32,
        "chroma_amount" => d.chroma_amount as f32,
        "cmyk_cell" => d.cmyk_cell as f32,
        "color_grid_brightness_mix" => d.color_grid_brightness_mix as f32,
        "color_grid_interval" => d.color_grid_interval as f32,
        "contour_bands" => d.contour_bands as f32,
        "contour_thickness" => d.contour_thickness as f32,
        "contrast" => d.contrast as f32,
        "crop_x0" => d.crop_x0 as f32,
        "crop_x1" => d.crop_x1 as f32,
        "crop_y0" => d.crop_y0 as f32,
        "crop_y1" => d.crop_y1 as f32,
        "displace_amount" => d.displace_amount as f32,
        "displace_x_strength" => d.displace_x_strength as f32,
        "displace_y_strength" => d.displace_y_strength as f32,
        "distort_scale" => d.distort_scale as f32,
        "downscale_factor" => d.downscale_factor as f32,
        "feedback_decay" => d.feedback_decay as f32,
        "field_angle" => d.field_angle as f32,
        "field_cx" => d.field_cx as f32,
        "field_cy" => d.field_cy as f32,
        "field_phase" => d.field_phase as f32,
        "field_scale" => d.field_scale as f32,
        "flow_length" => d.flow_length as f32,
        "flow_spacing" => d.flow_spacing as f32,
        "gamma_value" => d.gamma_value as f32,
        "gen_cell_size" => d.gen_cell_size as f32,
        "gen_height" => d.gen_height as f32,
        "gen_width" => d.gen_width as f32,
        "halftone_angle" => d.halftone_angle as f32,
        "halftone_cell" => d.halftone_cell as f32,
        "hue_shift" => d.hue_shift as f32,
        "jpeg_block_shift" => d.jpeg_block_shift as f32,
        "jpeg_corruption" => d.jpeg_corruption as f32,
        "jpeg_quality" => d.jpeg_quality as f32,
        "jpeg_seed" => d.jpeg_seed as f32,
        "kaleido_angle" => d.kaleido_angle as f32,
        "kaleido_segments" => d.kaleido_segments as f32,
        "knob_value" => d.knob_value as f32,
        "lfo_duty" => d.lfo_duty as f32,
        "lfo_max" => d.lfo_max as f32,
        "lfo_min" => d.lfo_min as f32,
        "lfo_phase" => d.lfo_phase as f32,
        "lfo_rate" => d.lfo_rate as f32,
        "lfo_seed" => d.lfo_seed as f32,
        "line_amount" => d.line_amount as f32,
        "line_dot_spacing" => d.line_dot_spacing as f32,
        "line_scale" => d.line_scale as f32,
        "line_spacing" => d.line_spacing as f32,
        "line_thickness" => d.line_thickness as f32,
        "lut_mix" => d.lut_mix as f32,
        "mod_a_const" => d.mod_a_const as f32,
        "mod_b_const" => d.mod_b_const as f32,
        "mod_mix" => d.mod_mix as f32,
        "modmix_amount" => d.modmix_amount as f32,
        "mosh_amplify" => d.mosh_amplify as f32,
        "mosh_block" => d.mosh_block as f32,
        "mosh_heal" => d.mosh_heal as f32,
        "mosh_residual" => d.mosh_residual as f32,
        "mosh_search" => d.mosh_search as f32,
        "mosh_start" => d.mosh_start as f32,
        "noise_amount" => d.noise_amount as f32,
        "noise_gen_seed" => d.noise_gen_seed as f32,
        "noise_octaves" => d.noise_octaves as f32,
        "noise_scale" => d.noise_scale as f32,
        "noise_seed" => d.noise_seed as f32,
        "noise_speed" => d.noise_speed as f32,
        "number_value" => d.number_value as f32,
        "palette_size" => d.palette_size as f32,
        "pattern_cells_h" => d.pattern_cells_h as f32,
        "pattern_cells_w" => d.pattern_cells_w as f32,
        "pattern_contrast" => d.pattern_contrast as f32,
        "pattern_threshold" => d.pattern_threshold as f32,
        "perspective_skew" => d.perspective_skew as f32,
        "pixel_sort_high" => d.pixel_sort_high as f32,
        "pixel_sort_low" => d.pixel_sort_low as f32,
        "quantize_levels" => d.quantize_levels as f32,
        "sample_chunk_radius" => d.sample_chunk_radius as f32,
        "sample_x" => d.sample_x as f32,
        "sample_y" => d.sample_y as f32,
        "sat_mul" => d.sat_mul as f32,
        "scanline_spacing" => d.scanline_spacing as f32,
        "scanline_strength" => d.scanline_strength as f32,
        "scanline_thickness" => d.scanline_thickness as f32,
        "sensor_area" => d.sensor_area as f32,
        "sensor_gain" => d.sensor_gain as f32,
        "sensor_gamma" => d.sensor_gamma as f32,
        "sharpen_amount" => d.sharpen_amount as f32,
        "sig_angle" => d.sig_angle as f32,
        "sig_depth" => d.sig_depth as f32,
        "sig_freq" => d.sig_freq as f32,
        "slit_block" => d.slit_block as f32,
        "slit_depth" => d.slit_depth as f32,
        "stats_gain" => d.stats_gain as f32,
        "stripes_angle" => d.stripes_angle as f32,
        "stripes_phase" => d.stripes_phase as f32,
        "stripes_spacing" => d.stripes_spacing as f32,
        "stripes_thickness" => d.stripes_thickness as f32,
        "temporal_scale" => d.temporal_scale as f32,
        "temporal_seed" => d.temporal_seed as f32,
        "temporal_speed" => d.temporal_speed as f32,
        "threshold_value" => d.threshold_value as f32,
        "twirl_radius" => d.twirl_radius as f32,
        "twirl_strength" => d.twirl_strength as f32,
        "upscale_factor" => d.upscale_factor as f32,
        "val_mul" => d.val_mul as f32,
        "vhs_bleed" => d.vhs_bleed as f32,
        "vhs_fade" => d.vhs_fade as f32,
        "vhs_noise" => d.vhs_noise as f32,
        "vhs_seed" => d.vhs_seed as f32,
        "vhs_tracking" => d.vhs_tracking as f32,
        "vhs_wobble" => d.vhs_wobble as f32,
        "vignette_radius" => d.vignette_radius as f32,
        "vignette_strength" => d.vignette_strength as f32,
        "warp_amount" => d.warp_amount as f32,
        "warp_cx" => d.warp_cx as f32,
        "warp_cy" => d.warp_cy as f32,
        "warp_scale" => d.warp_scale as f32,
        "xfer_amount" => d.xfer_amount as f32,
        "xfer_radius" => d.xfer_radius as f32,
        _ => 0.0,
    }
}

/// Node kinds whose settings are measured in pixels.
fn scales_with_resolution(t: EditorNodeTemplate) -> bool {
    use EditorNodeTemplate as T;
    matches!(
        t,
        T::LineContour
            | T::VoronoiCells
            | T::Bloom
            | T::Blur
            | T::Sharpen
            | T::ChromaticAberration
            | T::Scanlines
            | T::SliceGlitch
            | T::Halftone
            | T::CmykHalftone
            | T::ScanJitter
            | T::LineTaper
            | T::ParticleScatter
            | T::EdgeTraceLines
            | T::ChromaticLineSplit
            | T::Afterglow
            | T::DepthFromImage
            | T::SubjectIsolation
            | T::GlowStreaks
            | T::TextOverlay
            | T::HalftoneLines
            | T::DitherLab
            | T::ReactionDiffusion
            | T::CellularAutomata
            | T::ParticleFlow
            | T::CoherentDiffusion
            | T::ScopeLines
            | T::MaskMerge
            | T::MaskMath
            | T::LumaMask
            | T::ChromaSubsample
            | T::StreamDamage
            | T::Interlace
            | T::Aliasing
            | T::Stipple
            | T::DepthFromMotion
            | T::ThresholdMap
    )
}

/// Copy of `d` with its pixel-sized settings divided by `factor`.
fn scale_pixel_params(d: &EditorNodeData, factor: u32) -> EditorNodeData {
    let f = factor.max(1) as f32;
    let px = |v: u32| if v == 0 { 0 } else { ((v as f32 / f).round() as u32).max(1) };
    let mut c = d.clone();
    if matches!(d.template, EditorNodeTemplate::VoronoiCells | EditorNodeTemplate::CmykHalftone) && d.xp[0] > 0.0 {
        c.xp[0] = (d.xp[0] / f).max(0.5);
    }
    c.line_spacing = px(d.line_spacing).max(2);
    c.line_thickness = px(d.line_thickness);
    c.line_amount = d.line_amount / f;
    c.line_dot_spacing = px(d.line_dot_spacing);
    c.line_noise_amount = d.line_noise_amount / f;
    c.line_noise_length = (d.line_noise_length / f).max(1.0);
    c.blur_radius = px(d.blur_radius);
    c.chroma_amount = d.chroma_amount / f;
    c.scanline_spacing = px(d.scanline_spacing).max(1);
    c.scanline_thickness = px(d.scanline_thickness);
    c.block_size = px(d.block_size);
    c.block_max_offset = px(d.block_max_offset);
    c.halftone_cell = px(d.halftone_cell).max(2);
    c.cmyk_cell = px(d.cmyk_cell).max(2);
    c.jitter_band = px(d.jitter_band);
    c.jitter_amount = d.jitter_amount / f;
    // Fx parameters measured in pixels.
    if let Some(k) = d.template.fx_kind() {
        use dither_core::dither::fx::FxKind as K;
        let idx: &[usize] = match k {
            K::LineTaper => &[3],
            K::ParticleScatter => &[0, 2, 5],
            K::EdgeTraceLines => &[1, 4],
            K::ChromaticLineSplit => &[0, 1, 2, 3, 4],
            K::DepthFromImage => &[0],
            K::SubjectIsolation => &[3],
            K::GlowStreaks => &[1],
            K::TextOverlay => &[2],
            K::HalftoneLines => &[0, 2, 3],
            K::Afterglow => &[],
            K::DitherLab => &[2],
            K::ParticleFlow => &[0, 1, 3],
            K::ScopeLines => &[1, 2],
            K::CellularAutomata => &[2],
            K::ReactionDiffusion | K::CoherentDiffusion => &[],
            K::MaskMerge => &[0, 1],
            K::MaskMath => &[1, 2],
            K::KeyMask => &[],
            K::LumaMask => &[4],
            K::ChromaSubsample => &[2],
            K::DctCrush => &[],
            K::WaveletCrush => &[],
            K::StreamDamage => &[0, 4],
            K::BitRot => &[],
            K::Interlace => &[2],
            K::Aliasing => &[0],
            K::CodecRoundtrip => &[],
            K::Stipple => &[0, 1],
            K::DepthFromMotion => &[1],
            K::CustomKernel => &[],
            K::ThresholdMap => &[1],
            K::Shader => &[],
            K::Recombine => &[],
        };
        for &i in idx {
            let v = d.fx[i];
            // Sign-preserving (Mask Merge's choke is negative to shrink).
            c.fx[i] = if v == 0.0 {
                0.0
            } else if v < 0.0 {
                (v / f).min(-1.0)
            } else {
                (v / f).max(1.0)
            };
        }
    }
    c
}

/// Linear interpolation through sorted (time, value) keyframes.
fn interp_keys(keys: &[(f32, f32)], t: f32, ease: u8) -> f32 {
    let shape = |f: f32| -> f32 {
        let f = f.clamp(0.0, 1.0);
        match ease {
            1 => f * f,
            2 => 1.0 - (1.0 - f) * (1.0 - f),
            3 => f * f * (3.0 - 2.0 * f),
            4 => 0.0,
            _ => f,
        }
    };
    match keys {
        [] => 0.0,
        [only] => only.1,
        _ => {
            if t <= keys[0].0 {
                return keys[0].1;
            }
            for w in keys.windows(2) {
                if t <= w[1].0 {
                    let span = (w[1].0 - w[0].0).max(1e-6);
                    return w[0].1 + (w[1].1 - w[0].1) * shape((t - w[0].0) / span);
                }
            }
            keys[keys.len() - 1].1
        }
    }
}

/// Map key of a Live Input node's capture (device + size + fps).
fn live_key(d: &EditorNodeData) -> String {
    format!("{}|{}x{}@{}", d.live_device, d.live_w, d.live_h, d.live_fps)
}

/// Parse a palette file: hex lists ("#ff8800" / "ff8800" per line) or GIMP
/// .gpl ("255 136 0  name").
fn parse_palette_text(text: &str) -> Vec<[f32; 4]> {
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("GIMP") || t.starts_with("Name:") || t.starts_with("Columns:") || t.starts_with('#') && t.len() < 7 {
            continue;
        }
        let hex = t.trim_start_matches('#');
        if hex.len() >= 6 && hex[..6].chars().all(|c| c.is_ascii_hexdigit()) {
            let v = u32::from_str_radix(&hex[..6], 16).unwrap_or(0);
            out.push([((v >> 16) & 255) as f32 / 255.0, ((v >> 8) & 255) as f32 / 255.0, (v & 255) as f32 / 255.0, 1.0]);
            continue;
        }
        let nums: Vec<u32> = t.split_whitespace().take(3).filter_map(|n| n.parse().ok()).collect();
        if nums.len() == 3 {
            out.push([nums[0].min(255) as f32 / 255.0, nums[1].min(255) as f32 / 255.0, nums[2].min(255) as f32 / 255.0, 1.0]);
        }
    }
    out
}

/// "twirl_strength" -> "twirl strength".
fn pretty_field(name: &str) -> String {
    name.replace('_', " ")
}

/// Built-in look templates (`crates/dither-app/templates/*.dithertemplate`).
/// A template is JSON: name, description, tags and a `graph` whose nodes
/// only need `template`, `x`, `y` and whichever settings differ from that
/// node's defaults (see `template_to_project`).
const BUILTIN_TEMPLATES: &[&str] = &[
    include_str!("../templates/cyan_zigzag_scan.dithertemplate"),
    include_str!("../templates/subject_vs_background.dithertemplate"),
    include_str!("../templates/hologram_scan_video.dithertemplate"),
    include_str!("../templates/magenta_particle_figure.dithertemplate"),
    include_str!("../templates/neon_contour_flowers.dithertemplate"),
    include_str!("../templates/retro_3d_palette.dithertemplate"),
    include_str!("../templates/bayer_screen.dithertemplate"),
    include_str!("../templates/cga.dithertemplate"),
    include_str!("../templates/classic_mac_1bit.dithertemplate"),
    include_str!("../templates/cmyk_print.dithertemplate"),
    include_str!("../templates/game_boy.dithertemplate"),
    include_str!("../templates/grayscale_4.dithertemplate"),
    include_str!("../templates/newspaper_halftone.dithertemplate"),
    include_str!("../templates/pico8.dithertemplate"),
    include_str!("../templates/risograph_duotone.dithertemplate"),
    include_str!("../templates/teletext.dithertemplate"),
    include_str!("../templates/vhs_90s.dithertemplate"),
];

#[derive(Clone)]
struct TemplateEntry {
    name: String,
    description: String,
    tags: Vec<String>,
    graph: serde_json::Value,
    builtin: bool,
}

fn parse_template(text: &str, builtin: bool) -> Result<TemplateEntry, String> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let graph = v.get("graph").cloned().ok_or_else(|| "missing \"graph\"".to_owned())?;
    let s = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_owned();
    Ok(TemplateEntry {
        name: if s("name").is_empty() { "Untitled".to_owned() } else { s("name") },
        description: s("description"),
        tags: v
            .get("tags")
            .and_then(|t| t.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect())
            .unwrap_or_default(),
        graph,
        builtin,
    })
}

/// App-wide settings file (currently just "use the GPU").
fn app_settings_path() -> PathBuf {
    user_templates_dir().join("settings.json")
}

fn settings_json() -> serde_json::Value {
    std::fs::read_to_string(app_settings_path())
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .unwrap_or_else(|| serde_json::json!({}))
}

/// Read-modify-write one app setting.
fn set_setting(key: &str, value: serde_json::Value) {
    let mut v = settings_json();
    if let Some(o) = v.as_object_mut() {
        o.insert(key.to_owned(), value);
    }
    let _ = std::fs::create_dir_all(user_templates_dir());
    let _ = std::fs::write(app_settings_path(), v.to_string());
}

/// Whether the GPU is enabled (default: yes).
fn load_app_settings() -> bool {
    std::fs::read_to_string(app_settings_path())
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("gpu").and_then(|g| g.as_bool()))
        .unwrap_or(true)
}

fn save_app_settings(gpu: bool) {
    set_setting("gpu", serde_json::json!(gpu));
}

/// UI themes (Settings > Theme).
const THEMES: [&str; 5] = ["Graphite", "Light", "Terminal (green)", "Amber CRT", "Midnight"];

/// Accent colours (Settings > Accent).
const ACCENTS: [(&str, [u8; 3]); 8] = [
    ("Electric blue", [61, 123, 255]),
    ("Signal orange", [255, 122, 26]),
    ("Acid lime", [182, 242, 60]),
    ("Ultraviolet", [139, 92, 255]),
    ("Magenta", [255, 79, 216]),
    ("Cyan", [51, 225, 255]),
    ("Gold", [255, 200, 80]),
    ("Mono white", [242, 243, 245]),
];


/// Apply theme `t` with accent `accent` (index into `ACCENTS`).
fn apply_theme_accent(ctx: &egui::Context, t: u8, accent_idx: Option<usize>) {
    use egui::Color32 as C;
    let mut v = if t == 1 { egui::Visuals::light() } else { egui::Visuals::dark() };
    let (bg, panel, accent, text): (C, C, C, Option<C>) = match t {
        1 => (C::from_gray(246), C::from_gray(236), C::from_rgb(40, 110, 230), None),
        2 => (C::from_rgb(4, 10, 6), C::from_rgb(8, 18, 10), C::from_rgb(60, 255, 120), Some(C::from_rgb(120, 255, 150))),
        3 => (C::from_rgb(12, 8, 2), C::from_rgb(22, 14, 4), C::from_rgb(255, 176, 40), Some(C::from_rgb(255, 196, 110))),
        4 => (C::from_rgb(10, 12, 24), C::from_rgb(16, 20, 38), C::from_rgb(120, 150, 255), None),
        _ => (C::from_rgb(18, 19, 22), C::from_rgb(23, 24, 27), C::from_rgb(61, 123, 255), None),
    };
    let accent = match accent_idx.and_then(|i| ACCENTS.get(i)) {
        Some((_, [r, g, b])) => C::from_rgb(*r, *g, *b),
        None => accent,
    };
    v.panel_fill = panel;
    v.window_fill = panel;
    v.extreme_bg_color = bg;
    v.faint_bg_color = panel;
    v.selection.bg_fill = accent.linear_multiply(0.45);
    v.selection.stroke.color = accent;
    v.hyperlink_color = accent;
    v.widgets.hovered.bg_stroke.color = accent;
    v.widgets.active.bg_fill = accent.linear_multiply(0.6);
    v.override_text_color = text;
    if t == 0 {
        // Graphite: layered greys, the accent is the only colour.
        v.window_fill = C::from_rgb(29, 30, 34);
        v.widgets.noninteractive.bg_stroke.color = C::from_rgb(44, 46, 52);
        v.widgets.inactive.weak_bg_fill = C::from_rgb(37, 39, 44);
        v.widgets.inactive.bg_fill = C::from_rgb(37, 39, 44);
        v.widgets.hovered.weak_bg_fill = C::from_rgb(45, 47, 53);
    }
    v.widgets.noninteractive.corner_radius = egui::CornerRadius::same(5);
    v.widgets.inactive.corner_radius = egui::CornerRadius::same(5);
    v.widgets.hovered.corner_radius = egui::CornerRadius::same(5);
    v.widgets.active.corner_radius = egui::CornerRadius::same(5);
    v.window_corner_radius = egui::CornerRadius::same(10);
    ctx.set_visuals(v);
    // G1 spacing + G3 monospace numbers.
    ctx.global_style_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 6.0);
        s.spacing.button_padding = egui::vec2(8.0, 3.0);
        s.spacing.interact_size.y = 22.0;
        s.spacing.menu_margin = egui::Margin::same(6);
        s.drag_value_text_style = egui::TextStyle::Monospace;
    });
}

/// Title-bar tint for each node category (`theme` 1 = light).
fn category_color(c: NodeCategory, theme: u8) -> egui::Color32 {
    use egui::Color32 as C;
    let base = match c {
        NodeCategory::Sources => C::from_rgb(40, 140, 130),
        NodeCategory::Patterns => C::from_rgb(120, 90, 170),
        NodeCategory::Dither => C::from_rgb(60, 110, 200),
        NodeCategory::ColorTone => C::from_rgb(200, 120, 50),
        NodeCategory::Palette => C::from_rgb(190, 80, 140),
        NodeCategory::Stylize => C::from_rgb(70, 150, 80),
        NodeCategory::Distort => C::from_rgb(170, 150, 40),
        NodeCategory::Glitch => C::from_rgb(190, 60, 60),
        NodeCategory::Modulation => C::from_rgb(140, 100, 220),
        NodeCategory::Combine => C::from_rgb(80, 120, 150),
        NodeCategory::Masks => C::from_rgb(210, 210, 215),
        NodeCategory::Compression => C::from_rgb(220, 90, 40),
        NodeCategory::Advanced => C::from_rgb(90, 200, 190),
        NodeCategory::Utility => C::from_rgb(100, 100, 110),
        NodeCategory::Output => C::from_rgb(40, 160, 70),
    };
    if theme == 1 {
        C::from_rgb(
            (base.r() as u16 / 2 + 128) as u8,
            (base.g() as u16 / 2 + 128) as u8,
            (base.b() as u16 / 2 + 128) as u8,
        )
    } else {
        base.linear_multiply(0.55)
    }
}

/// Where "Save as template" writes and where your templates are read from.
fn user_templates_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(crate::brand::DATA_DIR_NAME)
}

/// Width (at 100% zoom) of a node's settings area.
const NODE_BODY_WIDTH: f32 = 224.0;

/// Extra settings on existing nodes, stored in `EditorNodeData::xp`. Every
/// one is 0 by default, which keeps the node's original behaviour, so old
/// projects look exactly as they did.
fn ext_params(t: EditorNodeTemplate) -> &'static [dither_core::dither::fx::ParamSpec] {
    use dither_core::dither::fx::ParamSpec as P;
    const fn x(name: &'static str, min: f32, max: f32, int: bool, help: &'static str) -> P {
        P { name, min, max, default: 0.0, int, help }
    }
    const ED: [P; 1] = [x("tone space", 0.0, 3.0, true, "Where the error is spread: 0 sRGB, 1 linear light, 2 CIE L*, 3 OKLab.")];
    const PAL: [P; 1] = [x("whole clip", 0.0, 1.0, true, "1 = one palette from frames across the whole video, so colours don't flicker.")];
    const KUW: [P; 1] = [x("8 sectors", 0.0, 1.0, true, "1 = softer, painterly 8-sector version.")];
    const CMYK: [P; 3] = [
        x("misregistration", 0.0, 12.0, false, "Each ink plate is shifted by up to this many px."),
        x("angle error", 0.0, 10.0, false, "Each screen angle is off by up to this many degrees."),
        x("seed", 0.0, 999.0, true, ""),
    ];
    const ASCII: [P; 1] = [x("colour", 0.0, 1.0, true, "1 = characters take the picture's colour.")];
    const VOR: [P; 2] = [
        x("outline", 0.0, 8.0, false, "Lines between cells (px)."),
        x("detail cells", 0.0, 1.0, false, "Put more, smaller cells where the picture has detail."),
    ];
    const MOSH: [P; 1] = [x("fine motion", 0.0, 1.0, true, "1 = much smaller motion blocks, smoothly blended (closer to optical flow; slower).")];
    match t {
        EditorNodeTemplate::ErrorDiffusion => &ED,
        EditorNodeTemplate::PaletteExtract => &PAL,
        EditorNodeTemplate::Kuwahara => &KUW,
        EditorNodeTemplate::CmykHalftone => &CMYK,
        EditorNodeTemplate::AsciiDither => &ASCII,
        EditorNodeTemplate::VoronoiCells => &VOR,
        t if t.mosh_variant().is_some() => &MOSH,
        _ => &[],
    }
}

/// Name of the extra input every effect node gets (see `has_effect_mask`).
const EFFECT_MASK_PORT: &str = "effect mask";

/// Current node-editor zoom as seen by a widget inside a node (the node
/// library scales the style's spacing by the zoom; default height 18).
fn node_zoom(ui: &egui::Ui) -> f32 {
    (ui.spacing().interact_size.y / 22.0).clamp(0.3, 3.0)
}

/// Example graphs offered in the toolbar's "Starters" menu.
const STARTERS: [&str; 5] = [
    "Datamosh transition (A melts into B)",
    "VHS + beat flash",
    "Motion slit-scan",
    "LFO-wobbled dither",
    "Liquid motion smear",
];

/// A render running on its own thread with its own copy of the graph, so
/// it continues while the window is in the background and you can keep
/// editing.
struct BgRender {
    progress: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    total: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    finishing: std::sync::Arc<std::sync::atomic::AtomicBool>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    started: std::time::Instant,
    handle: Option<std::thread::JoinHandle<String>>,
}

/// Saved outer graph while editing inside a group.
struct GroupFrame {
    outer_state: EditorState,
    outer_project: ProjectFile,
    group_editor_id: ene::NodeId,
    group_index: usize,
    outer_active: Option<ene::NodeId>,
    knobs: [f32; 4],
    name: String,
    undo: Vec<String>,
    redo: Vec<String>,
    committed: Option<String>,
    stash: HashMap<u64, RuntimeData>,
    stash_order: std::collections::VecDeque<u64>,
    /// The enclosing level's frozen group inputs (restored on exit).
    saved_inputs: [Option<(Buffer, u32)>; 2],
}

/// A Group's context while building its sub-graph: the engine inputs
/// wired into the group's ports, and its knob values.
struct GroupCtx {
    in_a: Option<dgraph::InputRef>,
    in_b: Option<dgraph::InputRef>,
    knobs: [f32; 4],
}

/// A group's location: the Group node ids from the top graph down
/// (nested groups have longer paths).
type GroupPath = Vec<ene::NodeId>;
type EGraph = ene::Graph<EditorNodeData, EditorDataType, EditorValueType>;

/// Store each stateful node's per-frame state (Feedback trail, Datamosh
/// held frame, motion-stat previous frame, Time Displace history) after
/// a timeline-advancing evaluation of `graph`.
fn capture_stateful(graph: &mut EGraph, id_map: &HashMap<ene::NodeId, dgraph::NodeId>, engine: &dgraph::Graph) {
    let mut updates: Vec<(ene::NodeId, dgraph::ImageRef)> = Vec::new();
    for (editor_id, node) in graph.nodes.iter() {
        let t = node.user_data.template;
        if t == EditorNodeTemplate::Feedback || t.fx_kind().is_some_and(|k| k.needs_prev_output()) {
            if let Some(&our) = id_map.get(&editor_id) {
                if let Some(dgraph::Value::Image(img)) = engine.cached(our) {
                    updates.push((editor_id, img.clone()));
                }
            }
        }
    }
    for (editor_id, buf) in updates {
        if let Some(node) = graph.nodes.get_mut(editor_id) {
            node.user_data.feedback_prev = Some(buf);
        }
    }
    // Datamosh: the output becomes next frame's held picture, the
    // captured motion source next frame's `prev_src`. Before the start
    // frame the state is cleared so the start frame is a clean keyframe.
    type MoshUpdate = (ene::NodeId, Buffer, Option<Buffer>, Option<(Buffer, Buffer)>, bool);
    let mut mosh_updates: Vec<MoshUpdate> = Vec::new();
    for (editor_id, node) in graph.nodes.iter() {
        if node.user_data.template.mosh_variant().is_none() {
            continue;
        }
        let Some(&our) = id_map.get(&editor_id) else { continue };
        let Some(dgraph::Value::Image(img)) = engine.cached(our) else { continue };
        let (src, pair, active) = match node.user_data.mosh_capture.lock() {
            Ok(c) => (c.src.clone(), c.pair.clone(), c.active),
            Err(_) => (None, None, false),
        };
        mosh_updates.push((editor_id, Buffer::clone(img), src, pair, active));
    }
    for (editor_id, img, src, pair, active) in mosh_updates {
        if let Some(node) = graph.nodes.get_mut(editor_id) {
            let d = &mut node.user_data;
            if active {
                d.mosh_held = Some(img);
                d.mosh_prev = src;
                if d.mosh_pair.is_none() && pair.is_some() {
                    d.mosh_pair = pair;
                }
            } else {
                d.mosh_held = None;
                d.mosh_prev = None;
                d.mosh_pair = None;
            }
        }
    }
    // Image Stats (motion) and Time Displace: remember this frame's input
    // (taken, so a node that wasn't recomputed doesn't push a duplicate).
    for (_, node) in graph.nodes.iter_mut() {
        let d = &mut node.user_data;
        match d.template {
            t if t == EditorNodeTemplate::ImageStats || t.fx_kind().is_some_and(|k| k.needs_prev_input()) => {
                let src = d.mosh_capture.lock().ok().and_then(|mut c| c.src.take());
                if let Some(src) = src {
                    d.mosh_prev = Some(src);
                }
            }
            EditorNodeTemplate::TimeDisplace => {
                let src = d.mosh_capture.lock().ok().and_then(|mut c| c.src.take());
                if let Some(src) = src {
                    // Memory budget: ~1.5 GB of history at most.
                    let cap = (1_500_000_000usize / src.pixels.len().max(1)).max(1);
                    d.slit_history.insert(0, std::sync::Arc::new(src));
                    let keep = (d.slit_depth.saturating_sub(1) as usize).min(cap);
                    d.slit_history.truncate(keep);
                }
            }
            _ => {}
        }
    }
}

/// Clear every stateful node's per-frame state in `graph`.
fn reset_stateful(graph: &mut EGraph) {
    for (_, node) in graph.nodes.iter_mut() {
        let d = &mut node.user_data;
        d.feedback_prev = None;
        d.mosh_prev = None;
        d.mosh_held = None;
        d.mosh_pair = None;
        d.slit_history.clear();
    }
}

struct EngineCache {
    engine: dgraph::Graph,
    id_map: HashMap<ene::NodeId, dgraph::NodeId>,
    /// Persistent linear-light splice node per binary-dither editor node.
    lin_map: HashMap<ene::NodeId, dgraph::NodeId>,
    fingerprints: HashMap<ene::NodeId, u64>,
    downscale: u32,
    linear: bool,
    /// Per Group node: engine ids of its sub-graph's nodes; the content
    /// signature they were built from; last sub-graph fingerprint.
    group_maps: HashMap<GroupPath, HashMap<ene::NodeId, dgraph::NodeId>>,
    group_sigs: HashMap<GroupPath, u64>,
    group_fps: HashMap<GroupPath, u64>,
    /// Last applied parameter-driver values per node.
    driver_vals: HashMap<ene::NodeId, Vec<u32>>,
    /// Effect mask: engine node id -> the hidden node running the actual
    /// effect (the visible id becomes the masked merge).
    mask_map: HashMap<(dgraph::NodeId, u8), dgraph::NodeId>,
}

/// Effect mask: when a mask is wired into a node's "effect mask" input,
/// run the node's real kind in a hidden engine node and turn the visible
/// node into a Mask Merge of (effect, untouched input) by that mask. Every
/// effect node gets this for free -- no extra nodes needed.
#[allow(clippy::too_many_arguments)]
fn wrap_effect_mask(
    graph: &EGraph,
    node: &ene::Node<EditorNodeData>,
    id_map: &HashMap<ene::NodeId, dgraph::NodeId>,
    kind: dgraph::NodeKind,
    our_id: dgraph::NodeId,
    engine: &mut dgraph::Graph,
    mask_map: &mut HashMap<(dgraph::NodeId, u8), dgraph::NodeId>,
    downscale: u32,
) -> dgraph::NodeKind {
    use dither_core::dither::fx::FxKind;
    let data = &node.user_data;
    if data.bypassed || !data.template.has_effect_mask() {
        return kind;
    }
    // Run `kind` in a hidden engine node (one per node and layer) and
    // return a reference to it.
    let mut hide = |kind: dgraph::NodeKind, layer: u8| -> dgraph::InputRef {
        let id = match mask_map.get(&(our_id, layer)) {
            Some(&i) => {
                engine.set_kind(i, kind);
                i
            }
            None => {
                let i = engine.add_node(kind);
                mask_map.insert((our_id, layer), i);
                i
            }
        };
        dgraph::InputRef::new(id)
    };
    let original = resolve_input(graph, node, data.template.primary_input_port(), id_map);
    let fx = |kind: FxKind, input: dgraph::InputRef, guide: Option<dgraph::InputRef>, mask: Option<dgraph::InputRef>, params: [f32; 8]| {
        dgraph::NodeKind::Fx {
            input: Some(input),
            guide,
            extra: [mask, None],
            kind,
            params,
            text: String::new(),
            time: 0.0,
            prev: None,
            prev_src: None,
            capture: None,
        }
    };
    let mut kind = kind;
    // "Apply to": keep only one colour component of the result.
    if data.apply_to > 0 {
        let inner = hide(kind, 0);
        let mut p = [0.0f32; 8];
        p[0] = data.apply_to as f32;
        kind = fx(FxKind::Recombine, inner, original, None, p);
    }
    // Effect mask: the result only where the mask is white.
    if let Some(mask) = resolve_input(graph, node, EFFECT_MASK_PORT, id_map) {
        let inner = hide(kind, 1);
        let mut p = [0.0f32; 8];
        p[0] = data.effect_mask_feather / downscale.max(1) as f32;
        p[2] = if data.effect_mask_invert { 1.0 } else { 0.0 };
        p[6] = 1.0;
        p[7] = data.effect_mask_amount;
        kind = fx(FxKind::MaskMerge, inner, original, Some(mask), p);
    }
    kind
}

/// What a render job is producing.
enum RenderJobKind {
    Video {
        /// Streams the source video's frames as raw RGBA (no PNG reads).
        decoder: crate::video::FrameDecoder,
        /// The session's extracted frames (only used to restore the
        /// working frame afterwards).
        frames: Vec<PathBuf>,
        in_fps: String,
    },
    Animation {
        fps: f32,
        is_gif: bool,
        gif_frames: Vec<crate::gif_io::GifFrame>,
    },
}

/// A video/animation render in progress. Frames are rendered a few per UI
/// frame within a small time budget, so the window stays responsive --
/// live progress bar, live preview of each finished frame, and a Cancel
/// button. Source frames are streamed from ffmpeg and finished frames are
/// streamed straight into the encoder (hardware VideoToolbox when
/// available) on a background thread -- no intermediate image files.
struct RenderJob {
    kind: RenderJobKind,
    /// First source frame (video trim start); rendered frame `i` is source
    /// frame `first + i`.
    first: usize,
    /// Seconds to skip into the soundtrack (= trim start).
    audio_offset: f32,
    output: PathBuf,
    out_fps: String,
    /// Soundtrack to mux in (the source video's own audio, or an Audio
    /// Reactive node's file).
    audio: Option<PathBuf>,
    next: usize,
    total: usize,
    saved_time: f32,
    restored: bool,
    started: std::time::Instant,
    /// Live MP4 encoder, started when the first frame's size is known.
    stream: Option<crate::video::FrameEncoder>,
    /// Final phase: waiting for the encoder thread to finish the file.
    encoder: Option<std::thread::JoinHandle<Result<(), String>>>,
    cancel: bool,
}

/// Hash an optional image's identity + a sparse content sample, cheaply
/// (never the whole buffer).
/// A source image for the engine at preview `downscale`, without first
/// copying the full-size frame (only the downscaled result is allocated).
fn scaled_source(src: Option<&Buffer>, downscale: u32) -> dgraph::ImageRef {
    std::sync::Arc::new(match src {
        Some(b) if downscale > 1 => dither_core::resize::downscale_box(b, downscale),
        Some(b) => b.clone(),
        None => Buffer::new(1, 1),
    })
}

/// Same for already-shared frames (camera, frame cache): full resolution
/// is a refcount bump, not a copy.
fn scaled_shared(src: Option<std::sync::Arc<Buffer>>, downscale: u32) -> dgraph::ImageRef {
    match src {
        Some(b) if downscale > 1 => std::sync::Arc::new(dither_core::resize::downscale_box(&b, downscale)),
        Some(b) => b,
        None => std::sync::Arc::new(Buffer::new(1, 1)),
    }
}

fn hash_buffer_sig(b: Option<&Buffer>, h: &mut std::collections::hash_map::DefaultHasher) {
    use std::hash::Hash;
    match b {
        None => 0u8.hash(h),
        Some(b) => {
            (b.width, b.height, b.pixels.len(), b.pixels.as_ptr() as usize).hash(h);
            let n = b.pixels.len();
            let step = (n / 1024).max(1);
            let mut i = 0;
            while i < n {
                b.pixels[i].hash(h);
                i += step;
            }
        }
    }
}

/// Precomputed scope data for one preview result.
struct ScopeCache {
    generation: u64,
    /// Per intensity 0..=255: counts for [R, G, B, Luma].
    hist: Vec<[u32; 4]>,
    hist_max: u32,
    waveform: egui::TextureHandle,
}

/// Build histogram + luma waveform for `buf`. Subsamples big images to
/// ~250k pixels so this stays fast.
fn compute_scopes(ctx: &egui::Context, buf: &Buffer, generation: u64) -> ScopeCache {
    const WW: usize = 256;
    const WH: usize = 100;
    let w = (buf.width as usize).max(1);
    let total = buf.pixels.len() / 4;
    let step = (total / 250_000).max(1);
    let mut hist = vec![[0u32; 4]; 256];
    let mut wave = vec![0u32; WW * WH];
    for (i, px) in buf.pixels.chunks_exact(4).enumerate().step_by(step) {
        let (r, g, b) = (px[0] as usize, px[1] as usize, px[2] as usize);
        let l = ((0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32).round() as usize).min(255);
        hist[r][0] += 1;
        hist[g][1] += 1;
        hist[b][2] += 1;
        hist[l][3] += 1;
        let col = (i % w) * WW / w;
        let row = (WH - 1) - l * (WH - 1) / 255;
        wave[row * WW + col.min(WW - 1)] += 1;
    }
    // Ignore the pure-black/white end bins when scaling, so a clipped
    // image doesn't flatten the rest of the histogram.
    let hist_max = hist[1..255].iter().flat_map(|b| b.iter()).copied().max().unwrap_or(1).max(1);
    let wmax = (wave.iter().copied().max().unwrap_or(1).max(1) as f32).ln_1p();
    let mut rgba = Vec::with_capacity(WW * WH * 4);
    for &c in &wave {
        if c == 0 {
            rgba.extend_from_slice(&[12, 12, 12, 255]);
        } else {
            let t = ((c as f32).ln_1p() / wmax).clamp(0.0, 1.0);
            let v = 50.0 + 205.0 * t;
            rgba.extend_from_slice(&[(v * 0.45) as u8, v as u8, (v * 0.6) as u8, 255]);
        }
    }
    let image = egui::ColorImage::from_rgba_unmultiplied([WW, WH], &rgba);
    let waveform = ctx.load_texture("scope_waveform", image, egui::TextureOptions::LINEAR);
    ScopeCache { generation, hist, hist_max, waveform }
}

impl NodeEditorScreen {
    pub fn new() -> Self {
        Self::new_with_gpu(load_app_settings())
    }

    /// Like `new`, but the GPU is started later by `startup_gpu` (so the
    /// startup splash can show while it happens).
    pub fn new_gpu_deferred() -> Self {
        let mut s = Self::new_with_gpu(false);
        s.gpu_enabled = load_app_settings();
        s
    }

    /// Start the GPU if it's turned on in Settings. Returns whether one
    /// is running.
    pub fn startup_gpu(&mut self) -> bool {
        if self.gpu_enabled && self.gpu.is_none() {
            self.gpu = crate::gpu::GpuContext::new();
        }
        self.gpu.is_some()
    }

    /// Whether the GPU is turned on in Settings.
    pub fn gpu_wanted(&self) -> bool {
        self.gpu_enabled
    }

    /// `new`, choosing whether to start the GPU (thumbnail renderers don't).
    fn new_with_gpu(use_gpu: bool) -> Self {
        Self {
            state: ene::GraphEditorState::new(1.0),
            user_state: EditorUserState::default(),
            active_output: None,
            result_texture: None,
            last_result: None,
            status: "Right-click the canvas to add nodes (or use the Node Library on the \
                     left). Wire an Image Output node and click \"Preview This Output\" on \
                     it to see a result."
                .to_owned(),
            next_library_pos: egui::pos2(60.0, 60.0),
            // Tried once at startup; `None` (no adapter, headless
            // environment, ...) just means every node runs on the CPU,
            // same as before this round -- not a startup error.
            gpu: if use_gpu { crate::gpu::GpuContext::new() } else { None },
            gpu_enabled: use_gpu,
            preview_downscale: 1,
            video_session: None,
            video_input_path: None,
            video_frame: 0,
            video_current_frame: None,
            current_time: 0.0,
            video_session_b: None,
            video_input_path_b: None,
            video_current_frame_b: None,
            export_fps: 0.0,
            advance_feedback: false,
            library_search: String::new(),
            library_category: None,
            auto_preview: true,
            last_eval_ms: 0.0,
            add_menu: None,
            add_menu_search: String::new(),
            linear_dither: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            committed: None,
            history_dirty: true,
            history_last_check: std::time::Instant::now(),
            last_editor_rect: egui::Rect::NOTHING,
            runtime_stash: HashMap::new(),
            runtime_stash_order: std::collections::VecDeque::new(),
            result_generation: 0,
            scope_cache: None,
            anim_frames: 120,
            anim_fps: 30.0,
            timeline_override_secs: None,
            render_frame: None,
            compare_output: None,
            compare_wipe: 0.5,
            compare_vertical: true,
            group_subs: HashMap::new(),
            group_sig_memo: HashMap::new(),
            group_state_gen: 0,
            group_images: HashMap::new(),
            pending_ungroup: None,
            playing: false,
            play_loop: true,
            play_clock: None,
            play_accum: 0.0,
            play_last_frame: None,
            play_fps: 0.0,
            soundtrack: None,
            group_stack: Vec::new(),
            group_input_images: [None, None],
            pending_open_group: None,
            pending_video_dialog: None,
            video_error: None,
            video_load: None,
            video_load_preview_shown: false,
            live: HashMap::new(),
            live_seen_gen: 0,
            live_devices: Vec::new(),
            control: Default::default(),
            control_seen_gen: 0,
            learning: None,
            learn_from_gen: 0,
            paint_last: None,
            welcome_open: !user_templates_dir().join(".welcome_seen").exists()
                || settings_json().get("start_screen").and_then(|v| v.as_bool()).unwrap_or(true),
            render_downscale: 1,
            headless: false,
            bg_render: None,
            rng_state: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x1234_5678)
                | 1,
            preview_on_release: false,
            pending_reeval: false,
            play_cache_on: false,
            play_cache: HashMap::new(),
            in_play_advance: false,
            prerender: None,
            preview_paused: false,
            template_thumbs: HashMap::new(),
            template_thumb_sig: 0,
            theme: settings_json().get("theme").and_then(|v| v.as_u64()).unwrap_or(0) as u8,
            applied_theme: None,
            accent: settings_json().get("accent").and_then(|v| v.as_u64()).unwrap_or(0) as u8,
            performance: false,
            scenes: Default::default(),
            show_library: true,
            show_preview_panel: true,
            preview_popout: false,
            simple_mode: false,
            node_thumbs_on: settings_json().get("node_thumbs").and_then(|v| v.as_bool()).unwrap_or(true),
            node_thumb_tex: HashMap::new(),
            node_thumb_src: HashMap::new(),
            node_info: HashMap::new(),
            show_minimap: true,
            recent: settings_json()
                .get("recent")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(PathBuf::from)).collect())
                .unwrap_or_default(),
            start_screen: settings_json().get("start_screen").and_then(|v| v.as_bool()).unwrap_or(true),
            settings_open: false,
            frames: Vec::new(),
            node_menu: None,
            frame_menu: None,
            ab: [None, None],
            ab_current: 0,
            render_queue: Vec::new(),
            queue_running: false,
            queue_open: false,
            video_proxy: 1,
            custom_items: None,
            autosave_sigs: std::sync::Mutex::new(HashMap::new()),
            seed_lock: settings_json().get("seed_lock").and_then(|v| v.as_bool()).unwrap_or(false),
            clip_montage_cache: std::sync::Mutex::new(None),
            app_actions: Vec::new(),
            autosave_available: false,
            palette_open: false,
            palette_query: String::new(),
            palette_sel: 0,
            lib_thumbs: HashMap::new(),
            lib_thumb_budget: 0,
            lib_collapsed: HashSet::new(),
            thumb_scratch: None,
            sample_img: None,
            wire_anim: settings_json().get("wire_anim").and_then(|v| v.as_bool()).unwrap_or(true),
            tl_drag_key: None,
            beat_cache: None,
            pending_exit_group: false,
            help_page: None,
            help_search: String::new(),
            help_syscheck: None,
            templates_open: false,
            templates: Vec::new(),
            template_search: String::new(),
            template_save_name: String::new(),
            template_save_desc: String::new(),
            template_save_tags: String::new(),
            frame_cache: std::sync::Mutex::new((HashMap::new(), std::collections::VecDeque::new())),
            engine_cache: None,
            render_job: None,
        }
    }

    /// The active output's last successfully evaluated image, if any.
    /// Used by `DitherApp` to share this graph's evaluation as the
    /// single source of truth for both the Node Editor tab's preview
    /// and the Presets tab's preview/export (Phase 4 unification).
    pub fn last_result(&self) -> Option<&Buffer> {
        self.last_result.as_deref()
    }

    /// The image loaded on the first Image Input node found in the
    /// graph, if any -- used after loading a project to repopulate
    /// Presets mode's own source preview/export state, since that mode
    /// keeps its own `Option<Buffer>` copy rather than reading through
    /// the graph on every frame.
    pub fn primary_source_image(&self) -> Option<Buffer> {
        self.state
            .graph
            .nodes
            .iter()
            .find(|(_, node)| node.user_data.template == EditorNodeTemplate::ImageInput)
            .and_then(|(_, node)| node.user_data.image.clone())
    }

    /// Headless (video/batch) entry point: overwrite the first Image
    /// Input node's source image. Paired with `render_full` this lets an
    /// external driver (see the `dither-video` crate) feed a graph one
    /// frame at a time without any UI -- the graph you built on a single
    /// frame is applied unchanged to each one. No-op if the graph has no
    /// Image Input node.
    pub fn set_primary_source_image(&mut self, image: Buffer) {
        // Also feed `Video Frame In` nodes, which read this instead of a
        // per-node image.
        self.video_current_frame = Some(image.clone());
        // When the graph has a Video Frame In, Image Input nodes are stills
        // (e.g. a datamosh keyframe) -- leave them alone.
        let has_video_in = self
            .state
            .graph
            .nodes
            .iter()
            .any(|(_, n)| n.user_data.template == EditorNodeTemplate::VideoFrameIn);
        if has_video_in {
            return;
        }
        // Image Inputs wired into a "keyframe" / "guide" port are stills,
        // not the video source -- skip them.
        let mut stills: HashSet<ene::NodeId> = HashSet::new();
        for (_, n) in self.state.graph.nodes.iter() {
            for port in ["keyframe", "guide"] {
                if let Some(o) = n.get_input(port).ok().and_then(|i| self.state.graph.connections.get(i)) {
                    stills.insert(self.state.graph.outputs[*o].node);
                }
            }
        }
        if let Some((_, node)) = self
            .state
            .graph
            .nodes
            .iter_mut()
            .find(|(id, node)| node.user_data.template == EditorNodeTemplate::ImageInput && !stills.contains(id))
        {
            node.user_data.image = Some(image);
        }
    }

    /// Headless full-resolution render of the current active output for
    /// whatever source image is currently loaded (see
    /// `set_primary_source_image`). Always evaluates at full resolution
    /// regardless of the interactive preview's downscale setting.
    /// Requires an `egui::Context` only because texture upload is baked
    /// into the shared evaluate path; a plain `egui::Context::default()`
    /// works fine off-screen.
    pub fn render_full(&mut self, ctx: &egui::Context) -> Option<Buffer> {
        self.reevaluate_scaled(ctx, 1);
        self.last_result.as_deref().cloned()
    }

    /// Video mode (16d): extract `path`'s frames via ffmpeg and load the
    /// first one as the graph's source, so the user can build a look on a
    /// real frame and then render the whole clip. Any previous video
    /// session's scratch files are cleaned up first. Errors surface in
    /// the status line rather than crashing.
    /// Start loading a video in the background (`b` = the second video).
    /// Progress shows in the Video panel; `poll_video_load` finishes it.
    pub fn start_video_load(&mut self, b: bool, path: PathBuf) {
        if let Some((mut old, _)) = self.video_load.take() {
            old.cancel();
        }
        match crate::video::start_load(&path, self.video_proxy.max(1)) {
            Ok(job) => {
                self.status = format!("Loading {}...", path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default());
                self.video_error = None;
                self.video_load = Some((job, b));
            }
            Err(e) => {
                self.video_error = Some(e.clone());
                self.status = e;
            }
        }
    }

    /// Check the background video load: show its first frame as soon as
    /// it exists, and install the session when it's done.
    fn poll_video_load(&mut self, ctx: &egui::Context) {
        let Some((job, b)) = self.video_load.as_mut() else { return };
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
        let b = *b;
        if !b && !self.video_load_preview_shown {
            if let Some(first) = job.first_frame() {
                self.video_load_preview_shown = true;
                self.load_working_frame_path(ctx, &first);
                return;
            }
        }
        let Some((job, _)) = self.video_load.as_mut() else { return };
        let Some(result) = job.poll() else { return };
        let path = job.input.clone();
        self.video_load = None;
        self.video_load_preview_shown = false;
        if b {
            self.load_video_b_result(ctx, path, result);
        } else {
            self.load_video_result(ctx, path, result);
        }
    }

    pub fn load_video(&mut self, ctx: &egui::Context, path: PathBuf) {
        let _ = ctx;
        self.start_video_load(false, path);
    }

    fn load_video_result(&mut self, ctx: &egui::Context, path: PathBuf, result: Result<crate::video::VideoSession, String>) {
        match result {
            Ok(session) => {
                if let Some(prev) = self.video_session.take() {
                    crate::video::cleanup(&prev.work);
                }
                let count = session.frames.len();
                let first = session.frames.first().cloned();
                self.video_session = Some(session);
                self.video_input_path = Some(path);
                self.video_error = None;
                self.video_frame = 0;
                self.current_time = 0.0;
                if let Some(frame) = first {
                    self.load_working_frame_path(ctx, &frame);
                }
                self.status =
                    format!("Loaded video ({count} frames). Set up the graph on this frame, then click \"Render Video\".");
            }
            Err(e) => {
                self.video_error = Some(e.clone());
                self.status = e;
            }
        }
    }

    /// Switch which extracted frame is loaded as the working source.
    pub fn set_working_frame(&mut self, ctx: &egui::Context, idx: usize) {
        let Some(frame) = self.video_session.as_ref().and_then(|s| s.frames.get(idx).cloned()) else {
            return;
        };
        self.video_frame = idx;
        // Advance keyframe time to match this frame's position in the clip.
        let n = self.video_session.as_ref().map(|s| s.frames.len()).unwrap_or(1);
        self.current_time = if n > 1 { idx as f32 / (n - 1) as f32 } else { 0.0 };
        self.load_frame_b(idx);
        // Scrubbing advances the timeline, so let Feedback nodes build
        // their trail as you drag the working-frame slider.
        self.advance_feedback = true;
        self.load_working_frame_path(ctx, &frame);
    }

    /// Load a second video and set it as the `Video Frame In B` source.
    pub fn load_video_b(&mut self, ctx: &egui::Context, path: PathBuf) {
        let _ = ctx;
        self.start_video_load(true, path);
    }

    fn load_video_b_result(&mut self, ctx: &egui::Context, path: PathBuf, result: Result<crate::video::VideoSession, String>) {
        match result {
            Ok(session) => {
                if let Some(prev) = self.video_session_b.take() {
                    crate::video::cleanup(&prev.work);
                }
                let count = session.frames.len();
                self.video_session_b = Some(session);
                self.video_input_path_b = Some(path);
                self.load_frame_b(self.video_frame);
                self.reevaluate(ctx);
                self.status = format!("Loaded second video ({count} frames) for Video Frame In B.");
            }
            Err(e) => {
                self.video_error = Some(e.clone());
                self.status = e;
            }
        }
    }

    /// Load frame `idx` (clamped) of the second video into the B source.
    fn load_frame_b(&mut self, idx: usize) {
        let Some(frame) = self.video_session_b.as_ref().and_then(|s| {
            let i = idx.min(s.frames.len().saturating_sub(1));
            s.frames.get(i).cloned()
        }) else {
            return;
        };
        if let Ok(img) = image::open(&frame) {
            self.video_current_frame_b = Some(Buffer::from_dynamic_image(&img));
        }
    }

    fn load_working_frame_path(&mut self, ctx: &egui::Context, frame: &std::path::Path) {
        match image::open(frame) {
            Ok(img) => {
                self.set_primary_source_image(Buffer::from_dynamic_image(&img));
                self.reevaluate(ctx);
            }
            Err(e) => self.status = format!("Couldn't load frame: {e}"),
        }
    }

    /// Replace the current graph with the node chain that reproduces
    /// `preset`, wire the given source image (if any) into its Image
    /// Input node, mark the new Image Output node active, and evaluate.
    ///
    /// This is what lets every Presets-mode click double as "open this
    /// as a starting point in the Node Editor" -- clicking a preset
    /// seeds a real, editable graph rather than just running a hardcoded
    /// function, so nudging a kernel choice or swapping a Bayer matrix
    /// size into something else is just editing the graph from there.
    ///
    /// `scale` is the main window's "Pattern scale" slider (see
    /// `app.rs`): when `> 1`, a `Downscale(scale)` node is spliced in
    /// right after the Image Input and an `UpscaleNearest(scale)` node
    /// right before the Image Output, so the preset's dither algorithm
    /// runs on a coarser image and the visible pattern scales up with
    /// it. `scale <= 1` leaves the chain exactly as before. This is also
    /// how Presets mode and the Node Editor end up sharing one
    /// evaluation path (Phase 4): the scale slider is just two more
    /// nodes in the same graph, not a separate code path.
    pub fn load_preset(
        &mut self,
        ctx: &egui::Context,
        preset: Preset,
        source: Option<(Buffer, PathBuf)>,
        scale: u32,
    ) {
        // Record the outgoing graph for undo, and keep its images
        // reachable so undoing back to it restores them.
        if !self.group_stack.is_empty() {
            self.exit_group(ctx);
        }
        self.commit_history();
        self.stash_all_runtime();
        self.state = ene::GraphEditorState::new(1.0);
        self.engine_cache = None;
        self.active_output = None;
        self.result_texture = None;
        self.last_result = None;

        let y = 200.0;
        let spacing = 220.0;
        let mut x = 40.0;

        let input_id = self.add_node_from_template(EditorNodeTemplate::ImageInput, egui::pos2(x, y));
        if let Some((buffer, path)) = source {
            if let Some(node) = self.state.graph.nodes.get_mut(input_id) {
                node.user_data.image = Some(buffer);
                node.user_data.image_path = Some(path);
            }
        }
        x += spacing;

        let mut last = input_id;

        let main_template = match preset {
            Preset::FloydSteinberg
            | Preset::Atkinson
            | Preset::JarvisJudiceNinke
            | Preset::Stucki
            | Preset::Sierra => EditorNodeTemplate::ErrorDiffusion,
            Preset::Bayer2x2 | Preset::Bayer4x4 | Preset::Bayer8x8 => EditorNodeTemplate::OrderedDither,
            Preset::RandomThreshold => EditorNodeTemplate::RandomThreshold,
            Preset::ModulatedDiffuse | Preset::ModulatedDiffuseFine => EditorNodeTemplate::ModulatedDiffuse,
        };

        let scale = scale.max(1);
        if scale > 1 {
            let downscale_id = self.add_node_from_template(EditorNodeTemplate::Downscale, egui::pos2(x, y));
            if let Some(node) = self.state.graph.nodes.get_mut(downscale_id) {
                node.user_data.downscale_factor = scale;
            }
            self.connect(last, "image", downscale_id, "image");
            last = downscale_id;
            x += spacing;
        }

        let main_id = self.add_node_from_template(main_template, egui::pos2(x, y));
        self.connect(last, "image", main_id, "image");

        match preset {
            Preset::FloydSteinberg => set_kernel(&mut self.state.graph, main_id, KernelChoice::FloydSteinberg),
            Preset::Atkinson => set_kernel(&mut self.state.graph, main_id, KernelChoice::Atkinson),
            Preset::JarvisJudiceNinke => {
                set_kernel(&mut self.state.graph, main_id, KernelChoice::JarvisJudiceNinke)
            }
            Preset::Stucki => set_kernel(&mut self.state.graph, main_id, KernelChoice::Stucki),
            Preset::Sierra => set_kernel(&mut self.state.graph, main_id, KernelChoice::Sierra),
            Preset::Bayer2x2 | Preset::Bayer4x4 | Preset::Bayer8x8 => {
                let size = match preset {
                    Preset::Bayer2x2 => 2,
                    Preset::Bayer4x4 => 4,
                    _ => 8,
                };
                let pattern_id =
                    self.add_node_from_template(EditorNodeTemplate::BayerPattern, egui::pos2(x, y + 180.0));
                if let Some(node) = self.state.graph.nodes.get_mut(pattern_id) {
                    node.user_data.bayer_size = size;
                }
                self.connect(pattern_id, "pattern", main_id, "pattern");
            }
            Preset::RandomThreshold => {}
            Preset::ModulatedDiffuse => {
                if let Some(node) = self.state.graph.nodes.get_mut(main_id) {
                    node.user_data.line_scale = 6.0;
                    node.user_data.warp_scale = 1.5;
                }
            }
            Preset::ModulatedDiffuseFine => {
                if let Some(node) = self.state.graph.nodes.get_mut(main_id) {
                    node.user_data.line_scale = 3.0;
                    node.user_data.warp_scale = 1.0;
                }
            }
        }

        last = main_id;
        x += spacing;

        if scale > 1 {
            let upscale_id = self.add_node_from_template(EditorNodeTemplate::UpscaleNearest, egui::pos2(x, y));
            if let Some(node) = self.state.graph.nodes.get_mut(upscale_id) {
                node.user_data.upscale_factor = scale;
            }
            self.connect(last, "image", upscale_id, "image");
            last = upscale_id;
            x += spacing;
        }

        let output_id = self.add_node_from_template(EditorNodeTemplate::ImageOutput, egui::pos2(x, y));
        self.connect(last, "image", output_id, "image");
        self.active_output = Some(output_id);

        self.status = format!(
            "Loaded \"{}\" as an editable node graph -- tweak it to build a custom style.",
            preset.label()
        );

        // Full resolution: this feeds Presets mode's `self.result`, which
        // its Export Image uses.
        self.reevaluate_scaled(ctx, 1);
    }

    /// Instantiate `template` via the same `build_node` path the node
    /// finder uses, at a fixed canvas position, and register it in the
    /// editor's draw order (`node_order`) so it actually renders.
    fn add_node_from_template(&mut self, template: EditorNodeTemplate, pos: egui::Pos2) -> ene::NodeId {
        let mut scratch_state = EditorUserState::default();
        let label = template.node_graph_label(&mut scratch_state);
        let user_data = template.user_data(&mut scratch_state);
        let node_id = self.state.graph.add_node(label, user_data, |graph, node_id| {
            template.build_node(graph, &mut scratch_state, node_id);
        });
        self.state.node_positions.insert(node_id, pos);
        self.state.node_order.push(node_id);
        node_id
    }

    /// "Clean Up": auto-arranges every node into left-to-right columns
    /// by topological depth (Image Input/generator-style source nodes
    /// with no wired inputs land in column 0; everything else lands one
    /// column past its deepest input), stacking each column's nodes
    /// top-to-bottom in the editor's own draw order (`node_order`) so a
    /// repeat clean-up is stable rather than shuffling nodes around.
    /// Walks connections the same way `save_project` does (by port name
    /// via `ports()`, not by reading `egui_node_editor`'s internal field
    /// layout), so it needs no unverified API beyond what's already used
    /// elsewhere in this file. Also resets pan/zoom to the default, same
    /// as "Reset View", so the fresh layout starts fully visible.
    fn clean_up_layout(&mut self) {
        let mut depth: HashMap<ene::NodeId, usize> = HashMap::new();
        let mut visiting: std::collections::HashSet<ene::NodeId> = std::collections::HashSet::new();

        fn compute_depth(
            node_id: ene::NodeId,
            graph: &ene::Graph<EditorNodeData, EditorDataType, EditorValueType>,
            depth: &mut HashMap<ene::NodeId, usize>,
            visiting: &mut std::collections::HashSet<ene::NodeId>,
        ) -> usize {
            if let Some(&d) = depth.get(&node_id) {
                return d;
            }
            // Cycle guard: the UI shouldn't ever let you wire a loop,
            // but don't hang if one somehow exists -- treat a node
            // that's already mid-computation as depth 0 rather than
            // recursing forever.
            if !visiting.insert(node_id) {
                return 0;
            }
            let node = &graph.nodes[node_id];
            let (in_ports, _) = node.user_data.template.ports();
            let mut max_upstream: Option<usize> = None;
            for &port_name in in_ports {
                let Some(input_id) = node.get_input(port_name).ok() else { continue };
                let Some(&output_id) = graph.connections.get(input_id) else { continue };
                let upstream_id = graph.outputs[output_id].node;
                let upstream_depth = compute_depth(upstream_id, graph, depth, visiting);
                max_upstream = Some(max_upstream.map_or(upstream_depth, |m| m.max(upstream_depth)));
            }
            visiting.remove(&node_id);
            let d = max_upstream.map_or(0, |m| m + 1);
            depth.insert(node_id, d);
            d
        }

        let node_ids: Vec<ene::NodeId> = self.state.graph.nodes.iter().map(|(id, _)| id).collect();
        for &id in &node_ids {
            compute_depth(id, &self.state.graph, &mut depth, &mut visiting);
        }

        const COLUMN_WIDTH: f32 = 260.0;
        const ROW_HEIGHT: f32 = 170.0;
        let mut next_row_in_column: HashMap<usize, f32> = HashMap::new();
        let order = self.state.node_order.clone();
        for id in order {
            let d = *depth.get(&id).unwrap_or(&0);
            let row = next_row_in_column.entry(d).or_insert(0.0);
            let pos = egui::pos2(40.0 + d as f32 * COLUMN_WIDTH, 40.0 + *row * ROW_HEIGHT);
            self.state.node_positions.insert(id, pos);
            *row += 1.0;
        }

        self.state.pan_zoom.pan = egui::Vec2::ZERO;
        self.state.pan_zoom.zoom = 1.0;
        self.status = "Cleaned up node layout.".to_owned();
    }

    /// Wire `from_node`'s `from_port` output to `to_node`'s `to_port`
    /// input. Silently does nothing if either port name doesn't exist
    /// on that node (shouldn't happen for the fixed chains `load_preset`
    /// builds, but isn't worth a panic if it ever does).
    fn connect(&mut self, from_node: ene::NodeId, from_port: &str, to_node: ene::NodeId, to_port: &str) {
        if to_port == EFFECT_MASK_PORT {
            self.set_effect_mask(to_node, true);
        }
        let output_id = self.state.graph.nodes[from_node].get_output(from_port).ok();
        let input_id = self.state.graph.nodes[to_node].get_input(to_port).ok();
        if let (Some(output_id), Some(input_id)) = (output_id, input_id) {
            self.state.graph.add_connection(output_id, input_id);
        }
    }

    /// Serialize the current graph to `path` as a `ProjectFile` -- see
    /// `project.rs` for the format and what's deliberately left out
    /// (source image pixel data; just its path is stored).
    pub fn save_project(&self, path: &std::path::Path, source_image_path: Option<PathBuf>) -> std::io::Result<()> {
        let project = self.to_project_root(source_image_path);
        let json = serde_json::to_string_pretty(&project)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        std::fs::write(path, json)
    }

    /// Build an in-memory `ProjectFile` of the current graph. With `only`,
    /// just those nodes (and the connections *between* them) are included
    /// -- that's what node groups, duplicate and delete are built on.
    /// One node's `ProjectNode` record (its saved parameters), with
    /// project-local index `idx`.
    fn project_node_of(&self, idx: usize, editor_id: ene::NodeId) -> ProjectNode {
        let node = &self.state.graph.nodes[editor_id];
        let data = &node.user_data;
        let pos = self
            .state
            .node_positions
            .get(editor_id)
            .copied()
            .unwrap_or(egui::pos2(0.0, 0.0));
        ProjectNode {
            id: idx,
            uid: data.uid,
            template: data.template,
            x: pos.x,
            y: pos.y,
            kernel_choice: data.kernel_choice,
            bayer_size: data.bayer_size,
            line_scale: data.line_scale,
            warp_scale: data.warp_scale,
            downscale_factor: data.downscale_factor,
            upscale_factor: data.upscale_factor,
            blend_mix: data.blend_mix,
            quantize_levels: data.quantize_levels,
            expression: data.expression.clone(),
            solid_color: data.solid_color,
            sample_use_point: data.sample_use_point,
            sample_x: data.sample_x,
            sample_y: data.sample_y,
            sample_chunk_radius: data.sample_chunk_radius,
            duotone_shadow: data.duotone_shadow,
            duotone_highlight: data.duotone_highlight,
            shift_r: data.shift_r,
            shift_g: data.shift_g,
            shift_b: data.shift_b,
            pixel_sort_low: data.pixel_sort_low,
            pixel_sort_high: data.pixel_sort_high,
            pixel_sort_vertical: data.pixel_sort_vertical,
            block_size: data.block_size,
            block_max_offset: data.block_max_offset,
            block_seed: data.block_seed,
            noise_amount: data.noise_amount,
            noise_seed: data.noise_seed,
            composite_mode: data.composite_mode,
            blur_radius: data.blur_radius,
            sharpen_amount: data.sharpen_amount,
            brightness: data.brightness,
            contrast: data.contrast,
            gamma_value: data.gamma_value,
            hue_shift: data.hue_shift,
            sat_mul: data.sat_mul,
            val_mul: data.val_mul,
            vignette_strength: data.vignette_strength,
            vignette_radius: data.vignette_radius,
            flip_rotate_mode: data.flip_rotate_mode,
            gen_width: data.gen_width,
            gen_height: data.gen_height,
            gen_cell_size: data.gen_cell_size,
            gen_vertical: data.gen_vertical,
            gen_color_a: data.gen_color_a,
            gen_color_b: data.gen_color_b,
            stripes_angle: data.stripes_angle,
            stripes_phase: data.stripes_phase,
            stripes_spacing: data.stripes_spacing,
            stripes_thickness: data.stripes_thickness,
            stripes_hard_edge: data.stripes_hard_edge,
            pattern_invert: data.pattern_invert,
            pattern_binarize: data.pattern_binarize,
            pattern_threshold: data.pattern_threshold,
            pattern_contrast: data.pattern_contrast,
            bars_softness: data.bars_softness,
            warp_amount: data.warp_amount,
            distort_scale: data.distort_scale,
            scanline_spacing: data.scanline_spacing,
            scanline_thickness: data.scanline_thickness,
            scanline_strength: data.scanline_strength,
            scanline_vertical: data.scanline_vertical,
            pattern_cells_w: data.pattern_cells_w,
            pattern_cells_h: data.pattern_cells_h,
            number_value: data.number_value,
            displace_x_strength: data.displace_x_strength,
            displace_y_strength: data.displace_y_strength,
            displace_amount: data.displace_amount,
            cb_shadows: data.cb_shadows,
            cb_midtones: data.cb_midtones,
            cb_highlights: data.cb_highlights,
            perspective_skew: data.perspective_skew,
            bit_crush_bits: data.bit_crush_bits,
            crop_x0: data.crop_x0,
            crop_y0: data.crop_y0,
            crop_x1: data.crop_x1,
            crop_y1: data.crop_y1,
            threshold_value: data.threshold_value,
            palette_size: data.palette_size,
            convert_from: data.convert_from,
            convert_to: data.convert_to,
            map_is_pattern: data.map_is_pattern,
            color_grid_interval: data.color_grid_interval,
            color_grid_brightness_mix: data.color_grid_brightness_mix,
            mask_invert: data.mask_invert,
            sensor_kind: data.sensor_kind,
            sensor_area: data.sensor_area,
            sensor_gain: data.sensor_gain,
            sensor_gamma: data.sensor_gamma,
            sensor_invert: data.sensor_invert,
            field_kind: data.field_kind,
            field_cx: data.field_cx,
            field_cy: data.field_cy,
            field_angle: data.field_angle,
            field_phase: data.field_phase,
            field_scale: data.field_scale,
            mod_op: data.mod_op,
            mod_a_const: data.mod_a_const,
            mod_b_const: data.mod_b_const,
            mod_mix: data.mod_mix,
            show_modulation: data.show_modulation,
            curve_points: data.curve_points.clone(),
            contour_bands: data.contour_bands,
            contour_thickness: data.contour_thickness,
            contour_invert: data.contour_invert,
            halftone_cell: data.halftone_cell,
            halftone_angle: data.halftone_angle,
            halftone_invert: data.halftone_invert,
            chroma_amount: data.chroma_amount,
            bloom_threshold: data.bloom_threshold,
            bloom_intensity: data.bloom_intensity,
            channel_kind: data.channel_kind,
            join_mode: data.join_mode,
            palette_preset: data.palette_preset,
            cmyk_cell: data.cmyk_cell,
            error_serpentine: data.error_serpentine,
            flow_spacing: data.flow_spacing,
            flow_length: data.flow_length,
            flow_invert: data.flow_invert,
            ascii_cell: data.ascii_cell,
            ascii_invert: data.ascii_invert,
            jpeg_quality: data.jpeg_quality,
            jpeg_block_shift: data.jpeg_block_shift,
            jpeg_corruption: data.jpeg_corruption,
            jpeg_seed: data.jpeg_seed,
            line_spacing: data.line_spacing,
            line_thickness: data.line_thickness,
            line_amount: data.line_amount,
            line_vertical: data.line_vertical,
            line_invert: data.line_invert,
            line_dot_spacing: data.line_dot_spacing,
            line_noise_amount: data.line_noise_amount,
            line_noise_length: data.line_noise_length,
            line_noise_speed: data.line_noise_speed,
            line_noise_spike: data.line_noise_spike,
            line_noise_seed: data.line_noise_seed,
            bypassed: data.bypassed,
            xp: data.xp,
            ascii_chars: data.ascii_chars.clone(),
            apply_to: data.apply_to,
            effect_mask_on: data.effect_mask_on,
            effect_mask_invert: data.effect_mask_invert,
            effect_mask_feather: data.effect_mask_feather,
            effect_mask_amount: data.effect_mask_amount,
            switch_use_b: data.switch_use_b,
            tone_curve_points: data.tone_curve_points.clone(),
            tone_channel: data.tone_channel,
            halftone_shape: data.halftone_shape,
            warp_cx: data.warp_cx,
            warp_cy: data.warp_cy,
            polar_to_polar: data.polar_to_polar,
            kaleido_segments: data.kaleido_segments,
            kaleido_angle: data.kaleido_angle,
            twirl_strength: data.twirl_strength,
            twirl_radius: data.twirl_radius,
            temporal_scale: data.temporal_scale,
            temporal_seed: data.temporal_seed,
            temporal_speed: data.temporal_speed,
            feedback_decay: data.feedback_decay,
            feedback_mode: data.feedback_mode,
            mosh_block: data.mosh_block,
            mosh_search: data.mosh_search,
            mosh_amplify: data.mosh_amplify,
            mosh_residual: data.mosh_residual,
            mosh_heal: data.mosh_heal,
            mosh_start: data.mosh_start,
            mosh_refresh: data.mosh_refresh,
            modmix_mode: data.modmix_mode,
            modmix_amount: data.modmix_amount,
            modmix_invert: data.modmix_invert,
            sig_op: data.sig_op,
            sig_depth: data.sig_depth,
            sig_freq: data.sig_freq,
            sig_angle: data.sig_angle,
            xfer_mode: data.xfer_mode,
            xfer_amount: data.xfer_amount,
            xfer_radius: data.xfer_radius,
            lfo_shape: data.lfo_shape,
            lfo_rate: data.lfo_rate,
            lfo_phase: data.lfo_phase,
            lfo_duty: data.lfo_duty,
            lfo_min: data.lfo_min,
            lfo_max: data.lfo_max,
            lfo_seed: data.lfo_seed,
            beat_sensitivity: data.beat_sensitivity,
            beat_min_gap: data.beat_min_gap,
            beat_use_bpm: data.beat_use_bpm,
            beat_bpm: data.beat_bpm,
            beat_attack: data.beat_attack,
            beat_decay: data.beat_decay,
            stats_kind: data.stats_kind,
            stats_gain: data.stats_gain,
            stats_invert: data.stats_invert,
            slit_mode: data.slit_mode,
            slit_depth: data.slit_depth,
            slit_block: data.slit_block,
            slit_smooth: data.slit_smooth,
            vhs_bleed: data.vhs_bleed,
            vhs_tracking: data.vhs_tracking,
            vhs_noise: data.vhs_noise,
            vhs_wobble: data.vhs_wobble,
            vhs_fade: data.vhs_fade,
            vhs_seed: data.vhs_seed,
            pattern_equalize: data.pattern_equalize,
            group_project: data.group_project.as_ref().map(|p| Box::new((**p).clone())),
            group_name: data.group_name.clone(),
            group_knobs: data.group_knobs,
            knob_index: data.knob_index,
            knob_value: data.knob_value,
            drivers: data.drivers.clone(),
            picker_source_b: data.picker_source_b,
            picker_relative: data.picker_relative,
            picker_frame: data.picker_frame,
            video_trim_start: data.video_trim_start,
            video_trim_end: data.video_trim_end,
            mask_shape: data.mask_shape,
            mask_cx: data.mask_cx,
            mask_cy: data.mask_cy,
            mask_w: data.mask_w,
            mask_h: data.mask_h,
            mask_angle: data.mask_angle,
            mask_feather: data.mask_feather,
            shape_invert: data.shape_invert,
            paint_soft: data.paint_soft,
            paint_brush: data.paint_brush,
            paint_invert: data.paint_invert,
            live_w: data.live_w,
            live_h: data.live_h,
            live_fps: data.live_fps,
            paint_strokes: data.paint_strokes.clone(),
            script_r: data.script_r.clone(),
            script_g: data.script_g.clone(),
            script_b: data.script_b.clone(),
            live_device: data.live_device.clone(),
            ctrl_key: data.ctrl_key.clone(),
            jitter_band: data.jitter_band,
            jitter_amount: data.jitter_amount,
            jitter_flicker: data.jitter_flicker,
            jitter_hold: data.jitter_hold,
            jitter_seed: data.jitter_seed,
            fx: data.fx,
            fx_text: data.fx_text.clone(),
            pal_count: data.pal_count,
            pal_bits: data.pal_bits,
            pal_live: data.pal_live,
            temporal_pattern: data.temporal_pattern,
            pal_colors: data.pal_colors.clone(),
            pal_locks: data.pal_locks.clone(),
            rand_locks: data.rand_locks.clone(),
            collapsed: data.collapsed,
            noise_kind: data.noise_kind,
            noise_scale: data.noise_scale,
            noise_octaves: data.noise_octaves,
            noise_gen_seed: data.noise_gen_seed,
            noise_speed: data.noise_speed,
            ramp_stops: data.ramp_stops.clone(),
            lut_path: data.lut_path.clone(),
            lut_mix: data.lut_mix,
            audio_path: data.audio_path.clone(),
            audio_band: data.audio_band,
            audio_gain: data.audio_gain,
            audio_smooth: data.audio_smooth,
            audio_floor: data.audio_floor,
            audio_for_export: data.audio_for_export,
        }
    }

    pub fn to_project(&self, source_image_path: Option<PathBuf>, only: Option<&HashSet<ene::NodeId>>) -> ProjectFile {
        let mut id_index: HashMap<ene::NodeId, usize> = HashMap::new();
        let mut ordered_ids: Vec<ene::NodeId> = Vec::new();
        for (editor_id, _node) in self.state.graph.nodes.iter() {
            if let Some(filter) = only {
                if !filter.contains(&editor_id) {
                    continue;
                }
            }
            id_index.insert(editor_id, ordered_ids.len());
            ordered_ids.push(editor_id);
        }

        let mut nodes = Vec::with_capacity(ordered_ids.len());
        let mut connections = Vec::new();

        for (idx, &editor_id) in ordered_ids.iter().enumerate() {
            let node = &self.state.graph.nodes[editor_id];
            let data = &node.user_data;
            nodes.push(self.project_node_of(idx, editor_id));

            // Walk this node's fixed input ports (from `ports()`, the
            // same table `build_node` used to create them) rather than
            // reading `egui_node_editor`'s internal port-name fields
            // directly, to avoid depending on unverified struct layout.
            let (in_ports, _out_ports) = data.template.ports();
            for &port_name in in_ports {
                let Some(input_id) = node.get_input(port_name).ok() else {
                    continue;
                };
                let Some(&output_id) = self.state.graph.connections.get(input_id) else {
                    continue;
                };
                let upstream_editor_id = self.state.graph.outputs[output_id].node;
                let Some(&upstream_idx) = id_index.get(&upstream_editor_id) else {
                    continue;
                };
                let upstream_node = &self.state.graph.nodes[upstream_editor_id];
                let (_, upstream_out_ports) = upstream_node.user_data.template.ports();
                let from_port = upstream_out_ports
                    .iter()
                    .find(|&&p| upstream_node.get_output(p).ok() == Some(output_id));

                if let Some(&from_port) = from_port {
                    connections.push(ProjectConnection {
                        from_node: upstream_idx,
                        from_port: from_port.to_owned(),
                        to_node: idx,
                        to_port: port_name.to_owned(),
                    });
                }
            }
        }

        let active_output = self.active_output.and_then(|id| id_index.get(&id).copied());

        ProjectFile {
            version: ProjectFile::CURRENT_VERSION,
            source_image_path,
            active_output,
            nodes,
            connections,
            linear_dither: self.linear_dither,
            soundtrack_path: self.soundtrack.as_ref().map(|(p, _)| p.clone()),
            frames: self.frames.clone(),
        }
    }

    /// Load a `ProjectFile` from `path`, replacing the current graph.
    /// Returns the project's source image path (if any) on success, so
    /// the caller (`DitherApp`) can keep its own Presets-mode state in
    /// sync -- see `primary_source_image` for the pixel data itself.
    /// The current timeline position in seconds (for audio-reactive
    /// nodes): the in-progress animation's length if one is rendering,
    /// else the loaded video's length, else `fallback` (the audio's own
    /// length), times the 0..1 `current_time`.
    /// The soundtrack at the current time: level, bass, mid, treble and a
    /// beat pulse (0..1 each; all 0 without a soundtrack). Used by Pixel
    /// Script and formula drivers.
    fn sound_now(&self) -> [f32; 5] {
        use dither_core::dither::audio::{self, AudioBand};
        let Some((_, env)) = &self.soundtrack else { return [0.0; 5] };
        let secs = self.timeline_seconds(Some(env.duration));
        let s = |b| env.sample(b, secs, 0.1).clamp(0.0, 1.0);
        // Same beats as the timeline shows (cached there; else detected now).
        let detected;
        let key = (env.duration.to_bits() as u64) << 32 | env.bands[0].len() as u64;
        let beats: &[f32] = match &self.beat_cache {
            Some((k, b)) if *k == key => b,
            _ => {
                detected = audio::detect_beats(env, AudioBand::Bass, 1.3, 0.2);
                &detected
            }
        };
        let beat = audio::pulse_at(beats, secs, 0.01, 0.25).clamp(0.0, 1.0);
        [s(AudioBand::Level), s(AudioBand::Bass), s(AudioBand::Mid), s(AudioBand::Treble), beat]
    }

    fn timeline_seconds(&self, fallback: Option<f32>) -> f32 {
        let total = self
            .timeline_override_secs
            .or_else(|| self.video_session.as_ref().map(crate::video::session_duration_secs))
            .or(fallback)
            .unwrap_or(0.0);
        self.current_time * total
    }

    /// The audio file of the first Audio Reactive node marked as the
    /// export soundtrack, if any.
    fn export_soundtrack(&self) -> Option<PathBuf> {
        self.state
            .graph
            .nodes
            .iter()
            .find(|(_, n)| {
                matches!(n.user_data.template, EditorNodeTemplate::AudioReactive | EditorNodeTemplate::BeatPulse)
                    && n.user_data.audio_for_export
                    && n.user_data.audio_path.is_some()
            })
            .and_then(|(_, n)| n.user_data.audio_path.clone())
            .or_else(|| self.soundtrack.as_ref().map(|(p, _)| p.clone()))
    }

    /// Start rendering the loaded video through the graph to `output`
    /// (see `RenderJob`; progress shows in the Video panel).
    pub fn start_video_render(&mut self, output: PathBuf) -> Result<(), String> {
        if !self.group_stack.is_empty() {
            return Err("Leave the group first (Back to parent / Esc), then render.".to_owned());
        }
        if self.render_job.is_some() {
            return Err("A render is already running.".to_owned());
        }
        let (fps, frames) = match &self.video_session {
            Some(s) => (s.fps.clone(), s.frames.clone()),
            None => return Err("No video loaded.".to_owned()),
        };
        let input = self.video_input_path.clone().ok_or_else(|| "No source video path.".to_owned())?;
        let first = frames.first().ok_or_else(|| "The video has no frames.".to_owned())?;
        // Proxy frames are smaller than the original; the render decodes
        // the original, so it needs the original's size.
        let (w, h) = if self.video_proxy > 1 {
            crate::video::probe_size(&input).ok_or_else(|| "Couldn't read the original video's size.".to_owned())?
        } else {
            image::image_dimensions(first).map_err(|e| format!("reading frame size: {e}"))?
        };
        let decoder = crate::video::FrameDecoder::start(&input, w, h)?;
        let out_fps = if self.export_fps > 0.0 { format!("{}", self.export_fps) } else { fps.clone() };
        // An Audio Reactive "Soundtrack" replaces the video's own audio.
        let audio = Some(self.export_soundtrack().unwrap_or(input));
        self.reset_feedback_trails();
        let (first, last) = self.video_range().unwrap_or((0, frames.len().saturating_sub(1)));
        let total = last + 1 - first;
        let audio_offset = (first as f64 / crate::video::fps_value(&fps).max(1.0)) as f32;
        self.render_job = Some(RenderJob {
            first,
            audio_offset,
            kind: RenderJobKind::Video { decoder, frames, in_fps: fps },
            output,
            out_fps,
            audio,
            next: 0,
            total,
            saved_time: self.current_time,
            restored: false,
            started: std::time::Instant::now(),
            stream: None,
            encoder: None,
            cancel: false,
        });
        Ok(())
    }

    /// Start rendering an animation of the current still: the timeline
    /// sweeps 0 -> 1 over `anim_frames` frames (so Curves, Noise speed,
    /// Temporal Noise, Feedback and Audio Reactive all animate); saved as
    /// MP4 (with the Audio Reactive soundtrack, if set) or animated GIF.
    pub fn start_animation_render(&mut self, output: PathBuf) -> Result<(), String> {
        if !self.group_stack.is_empty() {
            return Err("Leave the group first (Back to parent / Esc), then render.".to_owned());
        }
        if self.render_job.is_some() {
            return Err("A render is already running.".to_owned());
        }
        let n = self.anim_frames.max(2) as usize;
        let fps = self.anim_fps.clamp(1.0, 240.0);
        let is_gif = output
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gif"))
            .unwrap_or(false);
        self.reset_feedback_trails();
        self.timeline_override_secs = Some(n as f32 / fps);
        let audio = if is_gif { None } else { self.export_soundtrack() };
        self.render_job = Some(RenderJob {
            first: 0,
            audio_offset: 0.0,
            kind: RenderJobKind::Animation { fps, is_gif, gif_frames: Vec::new() },
            output,
            out_fps: format!("{fps}"),
            audio,
            next: 0,
            total: n,
            saved_time: self.current_time,
            restored: false,
            started: std::time::Instant::now(),
            stream: None,
            encoder: None,
            cancel: false,
        });
        Ok(())
    }

    fn reset_feedback_trails(&mut self) {
        reset_stateful(&mut self.state.graph);
        for (_, (_, sub)) in self.group_subs.iter_mut() {
            reset_stateful(&mut sub.graph);
        }
        self.group_state_gen = self.group_state_gen.wrapping_add(1);
    }

    /// Where the playhead is, 0..1 (video frame or animation time).
    fn timeline_position(&self) -> f32 {
        match &self.video_session {
            Some(v) if v.frames.len() > 1 => self.video_frame as f32 / (v.frames.len() - 1) as f32,
            _ => self.current_time.clamp(0.0, 1.0),
        }
    }

    /// The current timeline frame number (render frame while rendering,
    /// else the working video frame, else the animate-a-still position).
    fn timeline_frame(&self) -> u32 {
        if let Some(f) = self.render_frame {
            return f;
        }
        if self.video_session.is_some() {
            return self.video_frame as u32;
        }
        let n = self.anim_frames.max(2);
        (self.current_time.clamp(0.0, 1.0) * (n - 1) as f32).round() as u32
    }

    /// Advance the running render job, if any (called once per UI frame).
    fn pump_render_job(&mut self, ctx: &egui::Context) {
        let Some(mut job) = self.render_job.take() else {
            return;
        };
        ctx.request_repaint();

        // Final phase: waiting on the encoder thread.
        if let Some(handle) = job.encoder.take() {
            if !handle.is_finished() {
                job.encoder = Some(handle);
                self.render_job = Some(job);
                return;
            }
            let result = handle.join().unwrap_or_else(|_| Err("the encoder thread crashed".to_owned()));
            let total = job.total;
            self.finish_render_job(ctx, &mut job, result.map(|_| total));
            return;
        }
        if job.cancel {
            self.finish_render_job(ctx, &mut job, Err("cancelled".to_owned()));
            return;
        }

        // Render frames for up to ~40 ms of this UI frame.
        let budget = std::time::Instant::now();
        while job.next < job.total {
            match self.render_job_frame(ctx, &mut job) {
                Ok(true) => job.next += 1,
                // The source ran out early: finish with what we have.
                Ok(false) => job.total = job.next,
                Err(e) => {
                    self.finish_render_job(ctx, &mut job, Err(e));
                    return;
                }
            }
            if budget.elapsed() > std::time::Duration::from_millis(40) {
                break;
            }
        }
        if job.next >= job.total {
            self.restore_after_render(ctx, &mut job);
            let handle = match job.stream.take() {
                Some(stream) => stream.finish(),
                None => match &mut job.kind {
                    RenderJobKind::Animation { is_gif: true, gif_frames, .. } if !gif_frames.is_empty() => {
                        let frames = std::mem::take(gif_frames);
                        let output = job.output.clone();
                        std::thread::spawn(move || crate::gif_io::encode_animated_gif(&output, &frames))
                    }
                    _ => std::thread::spawn(|| Err("no frames were rendered".to_owned())),
                },
            };
            job.encoder = Some(handle);
        }
        self.render_job = Some(job);
    }

    /// Render frame `job.next` and store it.
    /// Render frame `job.next` and hand it to the encoder. `Ok(false)` means
    /// the source video ended before the expected frame count.
    fn render_job_frame(&mut self, ctx: &egui::Context, job: &mut RenderJob) -> Result<bool, String> {
        let (i, total) = (job.next, job.total);
        let global = job.first + i;
        self.current_time = if total > 1 { i as f32 / (total - 1) as f32 } else { 0.0 };
        self.render_frame = Some(global as u32);
        let in_fps = match &mut job.kind {
            RenderJobKind::Video { decoder, in_fps, frames } => {
                // Timeline position is the source frame's place in the clip.
                let n = frames.len();
                self.current_time = if n > 1 { global as f32 / (n - 1) as f32 } else { 0.0 };
                if i == 0 {
                    // Skip to the trim start.
                    for _ in 0..job.first {
                        if decoder.next_frame()?.is_none() {
                            return Ok(false);
                        }
                    }
                }
                let Some(source) = decoder.next_frame()? else {
                    return Ok(false);
                };
                self.load_frame_b(global);
                self.set_primary_source_image(source);
                in_fps.clone()
            }
            RenderJobKind::Animation { fps, .. } => format!("{fps}"),
        };
        // Each frame advances the timeline, so Feedback trails build up.
        self.advance_feedback = true;
        self.reevaluate_scaled(ctx, self.render_downscale.max(1));
        let frame = self.last_result.as_deref().cloned().ok_or_else(|| {
            format!(
                "frame {} of {total} didn't render to an image -- check the graph for a missing wire or an \
                 active output that isn't an image.",
                i + 1
            )
        })?;
        if let RenderJobKind::Animation { is_gif: true, gif_frames, fps } = &mut job.kind {
            gif_frames.push((frame, (100.0 / *fps).round().max(1.0) as u16));
            return Ok(true);
        }
        if job.stream.is_none() {
            job.stream = Some(crate::video::FrameEncoder::start(
                frame.width,
                frame.height,
                &in_fps,
                &job.out_fps,
                job.audio.as_deref(),
                job.audio_offset,
                &job.output,
            )?);
        }
        let Some(stream) = job.stream.as_ref() else {
            return Err("encoder unavailable".to_owned());
        };
        if (frame.width, frame.height) != stream.size() {
            return Err(format!(
                "the output size changed mid-render ({}x{} -> {}x{}); every frame must be the same size",
                stream.size().0,
                stream.size().1,
                frame.width,
                frame.height
            ));
        }
        if stream.push(frame.pixels).is_err() {
            // The encoder died: surface its own error message.
            let msg = match job.stream.take().map(|s| s.finish().join()) {
                Some(Ok(Err(e))) => e,
                _ => "the encoder stopped unexpectedly".to_owned(),
            };
            return Err(msg);
        }
        Ok(true)
    }

    /// Put the editor back how it was before the render started.
    fn restore_after_render(&mut self, ctx: &egui::Context, job: &mut RenderJob) {
        if job.restored {
            return;
        }
        job.restored = true;
        self.timeline_override_secs = None;
        self.render_frame = None;
        self.current_time = job.saved_time;
        self.advance_feedback = false;
        match &job.kind {
            RenderJobKind::Video { frames, .. } => {
                if let Some(frame) = frames.get(self.video_frame).cloned() {
                    self.load_frame_b(self.video_frame);
                    self.load_working_frame_path(ctx, &frame);
                }
            }
            RenderJobKind::Animation { .. } => self.reevaluate(ctx),
        }
    }

    fn finish_render_job(&mut self, ctx: &egui::Context, job: &mut RenderJob, result: Result<usize, String>) {
        self.restore_after_render(ctx, job);
        if result.is_err() {
            // Close out a half-written file and remove it.
            if let Some(stream) = job.stream.take() {
                let _ = stream.finish().join();
            }
            let _ = std::fs::remove_file(&job.output);
        }
        let secs = job.started.elapsed().as_secs_f32();
        self.status = match result {
            Ok(n) => format!(
                "Rendered {n} frames to {} in {secs:.1}s ({} encoder)",
                job.output.display(),
                crate::video::encoder_label()
            ),
            Err(e) => format!("Render stopped: {e}"),
        };
    }

    /// Run every image in a chosen folder through the current graph and
    /// save the results (PNG, `<name>_dithered.png`) to another folder.
    /// Returns a status message, or `None` if the user cancelled.
    pub fn batch_process(&mut self, ctx: &egui::Context) -> Option<String> {
        let input_dir = rfd::FileDialog::new().set_title("Folder of images to process").pick_folder()?;
        let output_dir = rfd::FileDialog::new().set_title("Folder to save the results into").pick_folder()?;
        const EXTS: [&str; 7] = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"];
        let mut files: Vec<PathBuf> = match std::fs::read_dir(&input_dir) {
            Ok(rd) => rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| EXTS.contains(&e.to_ascii_lowercase().as_str()))
                        .unwrap_or(false)
                })
                .collect(),
            Err(e) => return Some(format!("Couldn't read {}: {e}", input_dir.display())),
        };
        files.sort();
        if files.is_empty() {
            return Some(format!("No images found in {}", input_dir.display()));
        }

        let input_id = self
            .state
            .graph
            .nodes
            .iter()
            .find(|(_, n)| n.user_data.template == EditorNodeTemplate::ImageInput)
            .map(|(id, _)| id);
        let old_image = input_id
            .and_then(|id| self.state.graph.nodes.get(id))
            .map(|n| n.user_data.image.clone());
        let old_frame = self.video_current_frame.clone();

        let (mut done, mut failed) = (0usize, 0usize);
        for file in &files {
            let Ok(img) = image::open(file) else {
                failed += 1;
                continue;
            };
            let buf = Buffer::from_dynamic_image(&img);
            if let Some(n) = input_id.and_then(|id| self.state.graph.nodes.get_mut(id)) {
                n.user_data.image = Some(buf.clone());
            }
            self.video_current_frame = Some(buf);
            let stem = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "image".to_owned());
            match self.render_full(ctx) {
                Some(out) if out.to_rgba_image().save(output_dir.join(format!("{stem}_dithered.png"))).is_ok() => done += 1,
                _ => failed += 1,
            }
        }

        if let (Some(id), Some(old)) = (input_id, old_image) {
            if let Some(n) = self.state.graph.nodes.get_mut(id) {
                n.user_data.image = old;
            }
        }
        self.video_current_frame = old_frame;
        self.reevaluate(ctx);
        Some(format!(
            "Batch: saved {done} image(s) to {}{}",
            output_dir.display(),
            if failed > 0 { format!(" ({failed} failed)") } else { String::new() }
        ))
    }

    /// Bake the active output's color transform to a `.cube` LUT: run a
    /// 33-point identity color lattice through the graph in place of the
    /// source image, read the colors back, and write them as a 3D LUT.
    pub fn bake_lut(&mut self, ctx: &egui::Context) {
        let Some(path) = rfd::FileDialog::new()
            .set_file_name("baked_look.cube")
            .add_filter("Cube LUT", &["cube"])
            .save_file()
        else {
            return;
        };
        const N: u32 = 33;
        let lattice = dither_core::dither::lut::identity_lattice(N);
        // Swap the lattice in as the source (Image Input and Video Frame In)...
        let input_id = self
            .state
            .graph
            .nodes
            .iter()
            .find(|(_, n)| n.user_data.template == EditorNodeTemplate::ImageInput)
            .map(|(id, _)| id);
        let old_image = input_id
            .and_then(|id| self.state.graph.nodes.get_mut(id))
            .map(|n| n.user_data.image.replace(lattice.clone()));
        let old_frame = self.video_current_frame.replace(lattice);
        let out = self.render_full(ctx);
        // ...then put everything back.
        if let (Some(id), Some(old)) = (input_id, old_image) {
            if let Some(n) = self.state.graph.nodes.get_mut(id) {
                n.user_data.image = old;
            }
        }
        self.video_current_frame = old_frame;
        self.reevaluate(ctx);

        match out.and_then(|b| dither_core::dither::lut::lattice_to_cube(&b, N, "Dither app baked look")) {
            Some(text) => match std::fs::write(&path, text) {
                Ok(()) => self.status = format!("Baked a {N}-point LUT to {}", path.display()),
                Err(e) => self.status = format!("Couldn't write LUT: {e}"),
            },
            None => {
                self.status = "Couldn't bake a LUT: the active output must be the same size as its input \
                               (no crop/tile/rotate/generators in the chain) -- a LUT only captures \
                               per-pixel color changes."
                    .to_owned()
            }
        }
    }

    // ---------------------------------------------------------------
    // Undo / redo, delete, duplicate, node groups (Batch 4)
    // ---------------------------------------------------------------

    /// Move every node's runtime data into `runtime_stash` (call right
    /// before replacing `self.state` wholesale, e.g. loading a preset).
    fn stash_all_runtime(&mut self) {
        let mut taken: Vec<(u64, RuntimeData)> = Vec::new();
        for (_, node) in self.state.graph.nodes.iter_mut() {
            let d = &mut node.user_data;
            taken.push((
                d.uid,
                (d.image.take(), d.image_path.take(), d.gif_frames.take(), d.gif_frame_index, d.feedback_prev.take()),
            ));
        }
        for (uid, data) in taken {
            self.stash_put(uid, data);
        }
    }

    /// Keep `data` for `uid` in the stash, skipping empty entries and
    /// evicting the oldest beyond a small cap so the stash can never grow
    /// without bound (these can be full-size images).
    fn stash_put(&mut self, uid: u64, data: RuntimeData) {
        if data.0.is_none() && data.2.is_none() && data.4.is_none() {
            return;
        }
        const MAX_STASHED: usize = 6;
        if self.runtime_stash.insert(uid, data).is_none() {
            self.runtime_stash_order.push_back(uid);
        }
        while self.runtime_stash_order.len() > MAX_STASHED {
            if let Some(old) = self.runtime_stash_order.pop_front() {
                self.runtime_stash.remove(&old);
            }
        }
    }

    fn snapshot_json(&self) -> String {
        serde_json::to_string(&self.to_project(None, None)).unwrap_or_default()
    }

    /// Record the current graph as an undo step if it changed since the
    /// last commit (the very first call just establishes the baseline).
    fn commit_history(&mut self) {
        let snap = self.snapshot_json();
        match &self.committed {
            None => self.committed = Some(snap),
            Some(prev) if *prev == snap => {}
            Some(_) => {
                if let Some(prev) = self.committed.replace(snap) {
                    self.undo_stack.push(prev);
                }
                const MAX_UNDO: usize = 100;
                if self.undo_stack.len() > MAX_UNDO {
                    self.undo_stack.remove(0);
                }
                self.redo_stack.clear();
            }
        }
        self.history_dirty = false;
        self.history_last_check = std::time::Instant::now();
    }

    /// Forget all history (a new document was opened).
    pub fn reset_history(&mut self) {
        self.runtime_stash.clear();
        self.runtime_stash_order.clear();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.committed = None;
        self.history_dirty = true;
    }

    fn restore_snapshot(&mut self, ctx: &egui::Context, json: &str) {
        if let Ok(project) = serde_json::from_str::<ProjectFile>(json) {
            self.apply_project(ctx, &project, true, false);
        }
        // Re-baseline from the actual restored state so a tiny encoding
        // difference can never register as a "new edit" (which would
        // wipe the redo stack).
        self.committed = Some(self.snapshot_json());
        self.history_dirty = false;
    }

    pub fn undo(&mut self, ctx: &egui::Context) {
        self.commit_history();
        let Some(prev) = self.undo_stack.pop() else {
            self.status = "Nothing to undo.".to_owned();
            return;
        };
        if let Some(cur) = self.committed.take() {
            self.redo_stack.push(cur);
        }
        self.restore_snapshot(ctx, &prev);
        self.status = format!("Undo ({} more)", self.undo_stack.len());
    }

    pub fn redo(&mut self, ctx: &egui::Context) {
        self.commit_history();
        let Some(next) = self.redo_stack.pop() else {
            self.status = "Nothing to redo.".to_owned();
            return;
        };
        if let Some(cur) = self.committed.take() {
            self.undo_stack.push(cur);
        }
        self.restore_snapshot(ctx, &next);
        self.status = format!("Redo ({} more)", self.redo_stack.len());
    }

    /// Currently selected nodes that still exist in the graph.
    fn selected_existing(&self) -> HashSet<ene::NodeId> {
        self.state
            .selected_nodes
            .iter()
            .copied()
            .filter(|id| self.state.graph.nodes.get(*id).is_some())
            .collect()
    }

    /// Delete every selected node (and its wires) in one undoable step.
    pub fn delete_selected(&mut self, ctx: &egui::Context) {
        let sel = self.selected_existing();
        if sel.is_empty() {
            self.status = "Select node(s) to delete (click, or drag a box around them).".to_owned();
            return;
        }
        self.commit_history();
        let keep: HashSet<ene::NodeId> = self
            .state
            .graph
            .nodes
            .iter()
            .map(|(id, _)| id)
            .filter(|id| !sel.contains(id))
            .collect();
        let project = self.to_project(None, Some(&keep));
        self.apply_project(ctx, &project, true, false);
        self.history_dirty = true;
        self.status = format!("Deleted {} node(s). Cmd/Ctrl+Z to undo.", sel.len());
    }

    /// Duplicate the selected nodes (with the wires *between* them),
    /// offset slightly, and select the copies.
    pub fn duplicate_selected(&mut self, ctx: &egui::Context) {
        let sel = self.selected_existing();
        if sel.is_empty() {
            self.status = "Select node(s) to duplicate.".to_owned();
            return;
        }
        let group = self.to_project(None, Some(&sel));
        self.insert_group_project(ctx, &group, egui::vec2(40.0, 40.0), true);
        self.status = format!("Duplicated {} node(s).", sel.len());
    }

    /// Insert a group/duplicate into the current graph at `offset`. When
    /// `copy_images` is set, inserted Image Input nodes get the image of
    /// the node they were copied from (matched by uid).
    fn insert_group_project(&mut self, ctx: &egui::Context, group: &ProjectFile, offset: egui::Vec2, copy_images: bool) {
        let new_ids = self.add_project_nodes(group, offset, false);
        if copy_images {
            for pnode in &group.nodes {
                let Some(&new_id) = new_ids.get(&pnode.id) else { continue };
                let source = self
                    .state
                    .graph
                    .nodes
                    .iter()
                    .find(|(id, n)| *id != new_id && n.user_data.uid == pnode.uid)
                    .map(|(_, n)| (n.user_data.image.clone(), n.user_data.image_path.clone(), n.user_data.gif_frames.clone()));
                if let (Some((image, path, gif)), Some(node)) = (source, self.state.graph.nodes.get_mut(new_id)) {
                    node.user_data.image = image;
                    node.user_data.image_path = path;
                    node.user_data.gif_frames = gif;
                }
            }
        }
        self.state.selected_nodes = new_ids.values().copied().collect();
        self.history_dirty = true;
        self.reevaluate(ctx);
    }

    /// Save the selected nodes (and the wires between them) as a reusable
    /// `.dithergroup` file -- a "macro" you can drop into any graph.
    pub fn save_selection_as_group(&mut self) {
        let sel = self.selected_existing();
        if sel.is_empty() {
            self.status = "Select the nodes to save as a group first.".to_owned();
            return;
        }
        let mut group = self.to_project(None, Some(&sel));
        group.active_output = None;
        // Normalize positions so the group drops in relative to wherever
        // it's inserted.
        let min_x = group.nodes.iter().map(|n| n.x).fold(f32::MAX, f32::min);
        let min_y = group.nodes.iter().map(|n| n.y).fold(f32::MAX, f32::min);
        for n in &mut group.nodes {
            n.x -= min_x;
            n.y -= min_y;
        }
        let _ = std::fs::create_dir_all(extras::groups_dir());
        let Some(path) = rfd::FileDialog::new()
            .set_directory(extras::groups_dir())
            .set_file_name("my_group.dithergroup")
            .add_filter(format!("{} Node Group", crate::brand::APP_NAME), &["dithergroup"])
            .save_file()
        else {
            return;
        };
        self.custom_items = None;
        match serde_json::to_string_pretty(&group).map_err(|e| e.to_string()).and_then(|j| std::fs::write(&path, j).map_err(|e| e.to_string())) {
            Ok(()) => self.status = format!("Saved {}-node group to {}", group.nodes.len(), path.display()),
            Err(e) => self.status = format!("Save group failed: {e}"),
        }
    }

    /// Pick a `.dithergroup` file and add its nodes to the current graph
    /// (nothing is replaced), placed near the top-left of the view.
    pub fn insert_group_from_file(&mut self, ctx: &egui::Context) {
        let Some(path) = rfd::FileDialog::new().add_filter(format!("{} Node Group", crate::brand::APP_NAME), &["dithergroup"]).pick_file() else {
            return;
        };
        self.insert_group_path(ctx, &path);
    }

    /// Insert a saved `.dithergroup` near the top-left of the view.
    pub fn insert_group_path(&mut self, ctx: &egui::Context, path: &std::path::Path) {
        let group: ProjectFile = match std::fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
        {
            Ok(g) => g,
            Err(e) => {
                self.status = format!("Open group failed: {e}");
                return;
            }
        };
        if group.version != ProjectFile::CURRENT_VERSION {
            self.status = format!("Unsupported group file version {}", group.version);
            return;
        }
        self.commit_history();
        let offset = egui::vec2(80.0, 80.0) - self.state.pan_zoom.pan;
        self.insert_group_project(ctx, &group, offset, false);
        self.status = format!("Inserted {}-node group from {}", group.nodes.len(), path.display());
    }

    /// Keyboard shortcuts for the node editor (ignored while typing).
    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        self.help_shortcuts(ctx);
        let cmd = egui::Modifiers::COMMAND;
        let (redo, undo, dup, del, add, solo, compare, play) = ctx.input_mut(|i| {
            // Redo first: Cmd+Z alone would otherwise also match Cmd+Shift+Z.
            let redo = i.consume_key(cmd | egui::Modifiers::SHIFT, egui::Key::Z) || i.consume_key(cmd, egui::Key::Y);
            let undo = i.consume_key(cmd, egui::Key::Z);
            let dup = i.consume_key(cmd, egui::Key::D);
            let del = i.consume_key(egui::Modifiers::NONE, egui::Key::Delete)
                || i.consume_key(egui::Modifiers::NONE, egui::Key::Backspace);
            // Shift+Space (play) before plain Space (add menu).
            let play = i.consume_key(egui::Modifiers::SHIFT, egui::Key::Space);
            let add = i.consume_key(egui::Modifiers::SHIFT, egui::Key::A)
                || (!play && i.consume_key(egui::Modifiers::NONE, egui::Key::Space));
            // Shift+P before P (plain P would also match with Shift held).
            let compare = i.consume_key(egui::Modifiers::SHIFT, egui::Key::P);
            let solo = !compare && i.consume_key(egui::Modifiers::NONE, egui::Key::P);
            (redo, undo, dup, del, add, solo, compare, play)
        });
        if play {
            self.toggle_play();
        }
        if compare && self.set_compare_from_selection() {
            self.reevaluate(ctx);
        }
        let (left, right) = ctx.input(|i| {
            (
                i.modifiers.is_none() && i.key_pressed(egui::Key::ArrowLeft),
                i.modifiers.is_none() && i.key_pressed(egui::Key::ArrowRight),
            )
        });
        if left || right {
            let dir = if right { 1 } else { -1 };
            if self.step_selected_algorithm(ctx, dir) {
                ctx.input_mut(|i| {
                    i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowLeft);
                    i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowRight);
                });
            }
        }
        const NUMS: [egui::Key; 9] = [
            egui::Key::Num1,
            egui::Key::Num2,
            egui::Key::Num3,
            egui::Key::Num4,
            egui::Key::Num5,
            egui::Key::Num6,
            egui::Key::Num7,
            egui::Key::Num8,
            egui::Key::Num9,
        ];
        // Number keys: in Performance mode they are scene slots
        // (Shift+N saves, N recalls); otherwise 1 / 3 toggle the library
        // and preview panels.
        if !self.performance {
            if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Num1)) {
                self.show_library = !self.show_library;
            }
            if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Num3)) {
                self.show_preview_panel = !self.show_preview_panel;
            }
        }
        for (i, k) in NUMS.iter().enumerate() {
            if !self.performance {
                break;
            }
            if ctx.input_mut(|inp| inp.consume_key(egui::Modifiers::SHIFT, *k)) {
                self.scenes[i] = Some(self.snapshot_json());
                self.status = format!("Saved scene {}", i + 1);
            } else if ctx.input_mut(|inp| inp.consume_key(egui::Modifiers::NONE, *k)) {
                if let Some(json) = self.scenes[i].clone() {
                    self.commit_history();
                    self.restore_snapshot(ctx, &json);
                    self.status = format!("Scene {}", i + 1);
                }
            }
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::F)) {
            self.frame_all();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::SHIFT, egui::Key::R)) {
            let sel = self.selected_existing();
            if sel.is_empty() {
                self.status = "Select nodes to randomise (Shift+R).".to_owned();
            } else {
                for id in sel {
                    self.randomise_node(id);
                }
                self.reevaluate(ctx);
            }
        }
        let (grp, ungrp) = ctx.input_mut(|i| {
            let u = i.consume_key(cmd | egui::Modifiers::SHIFT, egui::Key::G);
            let g = !u && i.consume_key(cmd, egui::Key::G);
            (g, u)
        });
        if grp {
            self.group_selected(ctx);
        }
        if ungrp {
            let g = self
                .selected_existing()
                .into_iter()
                .find(|id| self.state.graph.nodes.get(*id).is_some_and(|n| n.user_data.template == EditorNodeTemplate::Group));
            match g {
                Some(g) => self.ungroup(ctx, g),
                None => self.status = "Select a Group node to ungroup.".to_owned(),
            }
        }
        if solo {
            // P = solo-preview the selected node (first image-output node
            // in the selection). Pressing P on an Image Output previews it.
            let pick = self.selected_existing().into_iter().find(|id| {
                self.state.graph.nodes.get(*id).is_some_and(|n| {
                    n.user_data.template == EditorNodeTemplate::ImageOutput
                        || n.user_data.template.ports().1.first() == Some(&"image")
                })
            });
            if let Some(id) = pick {
                self.active_output = Some(id);
                self.reevaluate(ctx);
                self.status = "Previewing selected node (P).".to_string();
            } else {
                self.status = "Select a node with an image output, then press P to preview it.".to_string();
            }
        }
        if redo {
            self.redo(ctx);
        } else if undo {
            self.undo(ctx);
        }
        if dup {
            self.duplicate_selected(ctx);
        }
        if del {
            self.delete_selected(ctx);
        }
        if add {
            let rect = self.last_editor_rect;
            if let Some(p) = ctx.input(|i| i.pointer.hover_pos()).filter(|p| rect.contains(*p)) {
                let graph_pos = p - self.state.pan_zoom.pan - rect.min.to_vec2();
                self.add_menu = Some((p, graph_pos));
                self.add_menu_search.clear();
            }
        }
    }

    /// Build (or reuse) each Group node's sub-graph -- including groups
    /// nested inside groups -- so evaluation can splice them into the
    /// engine.
    fn refresh_group_subs(&mut self) {
        use std::hash::{Hash, Hasher};
        let groups_in = |graph: &EGraph, prefix: &[ene::NodeId]| -> Vec<(GroupPath, std::sync::Arc<ProjectFile>)> {
            graph
                .nodes
                .iter()
                .filter(|(_, n)| n.user_data.template == EditorNodeTemplate::Group)
                .filter_map(|(id, n)| {
                    n.user_data.group_project.clone().map(|p| {
                        let mut path = prefix.to_vec();
                        path.push(id);
                        (path, p)
                    })
                })
                .collect()
        };
        let mut queue = groups_in(&self.state.graph, &[]);
        let mut keep: HashSet<GroupPath> = HashSet::new();
        let mut i = 0;
        while i < queue.len() {
            let (path, proj) = queue[i].clone();
            i += 1;
            if path.len() > 8 {
                continue;
            }
            let sig = match self.group_sig_memo.get(&path) {
                Some((p, sig)) if std::sync::Arc::ptr_eq(p, &proj) => *sig,
                _ => {
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    serde_json::to_string(&*proj).unwrap_or_default().hash(&mut h);
                    let sig = h.finish();
                    self.group_sig_memo.insert(path.clone(), (proj.clone(), sig));
                    sig
                }
            };
            if self.group_subs.get(&path).map(|(s, _)| *s) != Some(sig) {
                // Build the sub-graph with the normal project loader by
                // swapping in a blank editor state for a moment.
                let saved = std::mem::replace(&mut self.state, ene::GraphEditorState::new(1.0));
                self.add_project_nodes(&proj, egui::Vec2::ZERO, true);
                let mut sub = std::mem::replace(&mut self.state, saved);
                for (_, n) in sub.graph.nodes.iter_mut() {
                    if let Some((img, ipath)) = self.group_images.get(&n.user_data.uid) {
                        n.user_data.image = Some(img.clone());
                        n.user_data.image_path = ipath.clone();
                    }
                }
                self.group_subs.insert(path.clone(), (sig, sub));
            }
            if let Some((_, sub)) = self.group_subs.get(&path) {
                queue.extend(groups_in(&sub.graph, &path));
            }
            keep.insert(path);
        }
        self.group_subs.retain(|p, _| keep.contains(p));
        self.group_sig_memo.retain(|p, _| keep.contains(p));
    }

    /// Engine id of the Group Output node inside the group at `path`.
    fn group_output_engine_id(
        &self,
        path: &[ene::NodeId],
        group_maps: &HashMap<GroupPath, HashMap<ene::NodeId, dgraph::NodeId>>,
    ) -> Option<dgraph::NodeId> {
        let (_, sub) = self.group_subs.get(path)?;
        let sid = sub
            .graph
            .nodes
            .iter()
            .find(|(_, n)| n.user_data.template == EditorNodeTemplate::GroupOutput)
            .map(|(sid, _)| sid)?;
        group_maps.get(path)?.get(&sid).copied()
    }

    /// Collapse the selected nodes into one Group node. Wires coming in
    /// become the group's inputs A/B (max two image sources); the one
    /// image leaving becomes its output.
    pub fn group_selected(&mut self, ctx: &egui::Context) {
        use EditorNodeTemplate as T;
        let sel = self.selected_existing();
        if sel.is_empty() {
            self.status = "Select the nodes to group first (drag a box around them).".to_owned();
            return;
        }
        if sel.iter().any(|id| {
            matches!(
                self.state.graph.nodes[*id].user_data.template,
                T::GroupInputA | T::GroupInputB | T::GroupOutput
            )
        }) {
            self.status = "Leave Group Input/Output nodes out of the selection (they belong to the group you're in).".to_owned();
            return;
        }
        let order: Vec<ene::NodeId> = self.state.graph.nodes.iter().map(|(id, _)| id).collect();
        let full = self.to_project(None, None);
        let in_sel: Vec<bool> = order.iter().map(|id| sel.contains(id)).collect();
        let is_image_port = |p: &str| matches!(p, "image" | "out_a" | "out_b");
        let mut ext_in: Vec<(usize, String)> = Vec::new();
        let mut ext_out: Vec<(usize, String)> = Vec::new();
        for c in &full.connections {
            let k = (c.from_node, c.from_port.clone());
            if !in_sel[c.from_node] && in_sel[c.to_node] && !ext_in.contains(&k) {
                ext_in.push(k);
            } else if in_sel[c.from_node] && !in_sel[c.to_node] && !ext_out.contains(&k) {
                ext_out.push(k);
            }
        }
        if ext_in.len() > 2 {
            self.status = format!(
                "A group takes at most 2 incoming wires (inputs A and B) -- this selection has {} sources coming in.",
                ext_in.len()
            );
            return;
        }
        if ext_out.len() > 1 {
            self.status = format!("A group has one output -- {} different outputs leave this selection.", ext_out.len());
            return;
        }
        if ext_in.iter().chain(ext_out.iter()).any(|(_, p)| !is_image_port(p)) {
            self.status = "Only image wires can cross a group's edge -- include the modulation/pattern/palette source nodes in the selection.".to_owned();
            return;
        }
        let sel_idx: Vec<usize> = (0..order.len()).filter(|&i| in_sel[i]).collect();
        // Nothing leaves the selection: use its single unconsumed image output.
        if ext_out.is_empty() {
            let consumed: HashSet<(usize, String)> = full
                .connections
                .iter()
                .filter(|c| in_sel[c.from_node] && in_sel[c.to_node])
                .map(|c| (c.from_node, c.from_port.clone()))
                .collect();
            let sinks: Vec<(usize, String)> = sel_idx
                .iter()
                .filter(|&&i| full.nodes[i].template.ports().1.first() == Some(&"image"))
                .map(|&i| (i, "image".to_owned()))
                .filter(|k| !consumed.contains(k))
                .collect();
            if sinks.len() == 1 {
                ext_out.push(sinks[0].clone());
            }
        }
        self.commit_history();

        let min_x = sel_idx.iter().map(|&i| full.nodes[i].x).fold(f32::MAX, f32::min);
        let max_x = sel_idx.iter().map(|&i| full.nodes[i].x).fold(f32::MIN, f32::max);
        let min_y = sel_idx.iter().map(|&i| full.nodes[i].y).fold(f32::MAX, f32::min);
        let cx = sel_idx.iter().map(|&i| full.nodes[i].x).sum::<f32>() / sel_idx.len() as f32;
        let cy = sel_idx.iter().map(|&i| full.nodes[i].y).sum::<f32>() / sel_idx.len() as f32;
        let base = full.nodes[sel_idx[0]].clone();
        let mk = |template: EditorNodeTemplate, id: usize, x: f32, y: f32| -> ProjectNode {
            let mut n = base.clone();
            n.id = id;
            n.template = template;
            n.x = x;
            n.y = y;
            n.uid = 0;
            n.bypassed = false;
            n.show_modulation = false;
            n.group_project = None;
            n
        };

        // The inside.
        let mut sub_idx: HashMap<usize, usize> = HashMap::new();
        let mut sub_nodes: Vec<ProjectNode> = Vec::new();
        for &i in &sel_idx {
            let mut n = full.nodes[i].clone();
            n.id = sub_nodes.len();
            n.x = n.x - min_x + 260.0;
            n.y -= min_y;
            sub_idx.insert(i, n.id);
            sub_nodes.push(n);
        }
        let mut sub_conns: Vec<ProjectConnection> = Vec::new();
        for c in &full.connections {
            if in_sel[c.from_node] && in_sel[c.to_node] {
                sub_conns.push(ProjectConnection {
                    from_node: sub_idx[&c.from_node],
                    from_port: c.from_port.clone(),
                    to_node: sub_idx[&c.to_node],
                    to_port: c.to_port.clone(),
                });
            }
        }
        for (k, src) in ext_in.iter().enumerate() {
            let id = sub_nodes.len();
            sub_nodes.push(mk(if k == 0 { T::GroupInputA } else { T::GroupInputB }, id, 0.0, k as f32 * 140.0));
            for c in &full.connections {
                if c.from_node == src.0 && c.from_port == src.1 && in_sel[c.to_node] {
                    sub_conns.push(ProjectConnection {
                        from_node: id,
                        from_port: "image".to_owned(),
                        to_node: sub_idx[&c.to_node],
                        to_port: c.to_port.clone(),
                    });
                }
            }
        }
        if let Some((f, p)) = ext_out.first() {
            let id = sub_nodes.len();
            sub_nodes.push(mk(T::GroupOutput, id, max_x - min_x + 560.0, 0.0));
            sub_conns.push(ProjectConnection {
                from_node: sub_idx[f],
                from_port: p.clone(),
                to_node: id,
                to_port: "image".to_owned(),
            });
        }
        let sub = ProjectFile {
            version: ProjectFile::CURRENT_VERSION,
            source_image_path: None,
            active_output: None,
            nodes: sub_nodes,
            connections: sub_conns,
            linear_dither: false,
            soundtrack_path: None,
            frames: Vec::new(),
        };

        // The outside.
        let mut outer_idx: HashMap<usize, usize> = HashMap::new();
        let mut nodes: Vec<ProjectNode> = Vec::new();
        for i in 0..order.len() {
            if !in_sel[i] {
                let mut n = full.nodes[i].clone();
                n.id = nodes.len();
                outer_idx.insert(i, n.id);
                nodes.push(n);
            }
        }
        let gidx = nodes.len();
        let mut g = mk(T::Group, gidx, cx, cy);
        g.group_project = Some(Box::new(sub));
        g.group_name = "Group".to_owned();
        g.group_knobs = [0.5; 4];
        nodes.push(g);
        let mut conns: Vec<ProjectConnection> = Vec::new();
        for c in &full.connections {
            match (in_sel[c.from_node], in_sel[c.to_node]) {
                (false, false) => conns.push(ProjectConnection {
                    from_node: outer_idx[&c.from_node],
                    from_port: c.from_port.clone(),
                    to_node: outer_idx[&c.to_node],
                    to_port: c.to_port.clone(),
                }),
                (true, false) => conns.push(ProjectConnection {
                    from_node: gidx,
                    from_port: "image".to_owned(),
                    to_node: outer_idx[&c.to_node],
                    to_port: c.to_port.clone(),
                }),
                _ => {}
            }
        }
        for (k, (f, p)) in ext_in.iter().enumerate() {
            conns.push(ProjectConnection {
                from_node: outer_idx[f],
                from_port: p.clone(),
                to_node: gidx,
                to_port: if k == 0 { "in_a" } else { "in_b" }.to_owned(),
            });
        }
        let active_output = full.active_output.map(|a| if in_sel[a] { gidx } else { outer_idx[&a] });
        for &id in &sel {
            let d = &self.state.graph.nodes[id].user_data;
            if let Some(img) = &d.image {
                self.group_images.insert(d.uid, (img.clone(), d.image_path.clone()));
            }
        }
        let project = ProjectFile {
            version: ProjectFile::CURRENT_VERSION,
            source_image_path: None,
            active_output,
            nodes,
            connections: conns,
            linear_dither: self.linear_dither,
            soundtrack_path: self.soundtrack.as_ref().map(|(p, _)| p.clone()),
            frames: Vec::new(),
        };
        self.apply_project(ctx, &project, true, false);
        self.history_dirty = true;
        self.status = format!(
            "Grouped {} node(s). Group Knob nodes inside follow the group's knobs; Ungroup (Cmd/Ctrl+Shift+G) to edit.",
            sel.len()
        );
    }

    /// Expand a Group node back into its nodes, rewiring its inputs and
    /// output to what they connected to.
    pub fn ungroup(&mut self, ctx: &egui::Context, gid: ene::NodeId) {
        use EditorNodeTemplate as T;
        let Some(proj) = self.state.graph.nodes.get(gid).and_then(|n| n.user_data.group_project.clone()) else {
            self.status = "That node isn't a group with contents.".to_owned();
            return;
        };
        let order: Vec<ene::NodeId> = self.state.graph.nodes.iter().map(|(id, _)| id).collect();
        let Some(gi) = order.iter().position(|id| *id == gid) else { return };
        self.commit_history();
        let full = self.to_project(None, None);
        let (gx, gy) = (full.nodes[gi].x, full.nodes[gi].y);
        let mut nodes: Vec<ProjectNode> = Vec::new();
        let mut outer_idx: HashMap<usize, usize> = HashMap::new();
        for (i, n) in full.nodes.iter().enumerate() {
            if i != gi {
                let mut n = n.clone();
                n.id = nodes.len();
                outer_idx.insert(i, n.id);
                nodes.push(n);
            }
        }
        let src_of = |port: &str| {
            full.connections
                .iter()
                .find(|c| c.to_node == gi && c.to_port == port)
                .and_then(|c| outer_idx.get(&c.from_node).map(|&f| (f, c.from_port.clone())))
        };
        let in_a = src_of("in_a");
        let in_b = src_of("in_b");
        let mut sub_idx: HashMap<usize, usize> = HashMap::new();
        let mut io: HashMap<usize, EditorNodeTemplate> = HashMap::new();
        for n in &proj.nodes {
            if matches!(n.template, T::GroupInputA | T::GroupInputB | T::GroupOutput) {
                io.insert(n.id, n.template);
                continue;
            }
            let mut m = n.clone();
            m.id = nodes.len();
            m.x += gx - 260.0;
            m.y += gy;
            sub_idx.insert(n.id, m.id);
            nodes.push(m);
        }
        let mut conns: Vec<ProjectConnection> = Vec::new();
        let mut out_src: Option<(usize, String)> = None;
        for c in &proj.connections {
            match (io.get(&c.from_node), io.get(&c.to_node)) {
                (None, None) => {
                    if let (Some(&f), Some(&t)) = (sub_idx.get(&c.from_node), sub_idx.get(&c.to_node)) {
                        conns.push(ProjectConnection {
                            from_node: f,
                            from_port: c.from_port.clone(),
                            to_node: t,
                            to_port: c.to_port.clone(),
                        });
                    }
                }
                (Some(t), None) => {
                    let src = if *t == T::GroupInputA { in_a.clone() } else { in_b.clone() };
                    if let (Some((f, p)), Some(&to)) = (src, sub_idx.get(&c.to_node)) {
                        conns.push(ProjectConnection { from_node: f, from_port: p, to_node: to, to_port: c.to_port.clone() });
                    }
                }
                (None, Some(_)) => {
                    out_src = sub_idx.get(&c.from_node).map(|&f| (f, c.from_port.clone()));
                }
                _ => {}
            }
        }
        for c in &full.connections {
            if c.to_node == gi {
                continue;
            }
            let Some(&to) = outer_idx.get(&c.to_node) else { continue };
            if c.from_node == gi {
                if let Some((f, p)) = &out_src {
                    conns.push(ProjectConnection { from_node: *f, from_port: p.clone(), to_node: to, to_port: c.to_port.clone() });
                }
                continue;
            }
            if let Some(&f) = outer_idx.get(&c.from_node) {
                conns.push(ProjectConnection { from_node: f, from_port: c.from_port.clone(), to_node: to, to_port: c.to_port.clone() });
            }
        }
        let active_output = full
            .active_output
            .and_then(|a| if a == gi { out_src.as_ref().map(|(f, _)| *f) } else { outer_idx.get(&a).copied() });
        let project = ProjectFile {
            version: ProjectFile::CURRENT_VERSION,
            source_image_path: None,
            active_output,
            nodes,
            connections: conns,
            linear_dither: self.linear_dither,
            soundtrack_path: self.soundtrack.as_ref().map(|(p, _)| p.clone()),
            frames: Vec::new(),
        };
        self.apply_project(ctx, &project, true, false);
        for (_, n) in self.state.graph.nodes.iter_mut() {
            if n.user_data.image.is_none() {
                if let Some((img, path)) = self.group_images.get(&n.user_data.uid) {
                    n.user_data.image = Some(img.clone());
                    n.user_data.image_path = path.clone();
                }
            }
        }
        self.history_dirty = true;
        self.reevaluate(ctx);
        self.status = "Ungrouped. Select the nodes and press Cmd/Ctrl+G to group them again.".to_owned();
    }

    /// Open a Group node's inside on the canvas for editing. Its inputs
    /// are frozen to what they were on entry (shown live via Group Input
    /// nodes); Back to parent (Esc) writes the edits back into the group.
    pub fn enter_group(&mut self, ctx: &egui::Context, gid: ene::NodeId) {
        if self.group_stack.len() >= 8 {
            self.status = "Groups are nested too deep.".to_owned();
            return;
        }
        let Some(gnode) = self.state.graph.nodes.get(gid) else { return };
        let Some(proj) = gnode.user_data.group_project.clone() else {
            self.status = "This group is empty.".to_owned();
            return;
        };
        let knobs = gnode.user_data.group_knobs;
        let name = gnode.user_data.group_name.clone();
        // Capture the images currently flowing into the group's inputs.
        let mut inputs: [Option<(Buffer, u32)>; 2] = [None, None];
        if let Some(cache) = self.engine_cache.as_ref() {
            for (k, port) in ["in_a", "in_b"].iter().enumerate() {
                if let Some(r) = resolve_input(&self.state.graph, gnode, port, &cache.id_map) {
                    if let Some(dgraph::Value::Image(img)) = cache.engine.cached(r.node) {
                        inputs[k] = Some((Buffer::clone(img), cache.downscale));
                    }
                }
            }
        }
        let order: Vec<ene::NodeId> = self.state.graph.nodes.iter().map(|(id, _)| id).collect();
        let Some(group_index) = order.iter().position(|id| *id == gid) else { return };
        let outer_project = self.to_project(None, None);
        let frame = GroupFrame {
            outer_state: std::mem::replace(&mut self.state, ene::GraphEditorState::new(1.0)),
            outer_project,
            group_editor_id: gid,
            group_index,
            outer_active: self.active_output,
            knobs,
            name,
            undo: std::mem::take(&mut self.undo_stack),
            redo: std::mem::take(&mut self.redo_stack),
            committed: self.committed.take(),
            stash: std::mem::take(&mut self.runtime_stash),
            stash_order: std::mem::take(&mut self.runtime_stash_order),
            saved_inputs: std::mem::replace(&mut self.group_input_images, [None, None]),
        };
        self.group_stack.push(frame);
        self.group_input_images = inputs;
        self.add_project_nodes(&proj, egui::Vec2::ZERO, true);
        for (_, n) in self.state.graph.nodes.iter_mut() {
            if let Some((img, path)) = self.group_images.get(&n.user_data.uid) {
                n.user_data.image = Some(img.clone());
                n.user_data.image_path = path.clone();
            }
        }
        self.active_output = self
            .state
            .graph
            .nodes
            .iter()
            .find(|(_, n)| n.user_data.template == EditorNodeTemplate::GroupOutput)
            .map(|(id, _)| id);
        self.engine_cache = None;
        self.group_subs.clear();
        self.history_dirty = true;
        self.reevaluate(ctx);
        self.status = "Editing inside the group. Its inputs are frozen to the frame you entered on. Esc / Back to parent when done.".to_owned();
    }

    /// Leave the group being edited, saving its contents back.
    pub fn exit_group(&mut self, ctx: &egui::Context) {
        let Some(frame) = self.group_stack.pop() else { return };
        let mut sub = self.to_project(None, None);
        sub.active_output = None;
        sub.soundtrack_path = None;
        for (_, n) in self.state.graph.nodes.iter() {
            if let Some(img) = &n.user_data.image {
                self.group_images.insert(n.user_data.uid, (img.clone(), n.user_data.image_path.clone()));
            }
        }
        self.state = frame.outer_state;
        if let Some(node) = self.state.graph.nodes.get_mut(frame.group_editor_id) {
            node.user_data.group_project = Some(std::sync::Arc::new(sub));
        }
        self.active_output = frame.outer_active;
        self.undo_stack = frame.undo;
        self.redo_stack = frame.redo;
        self.committed = frame.committed;
        self.runtime_stash = frame.stash;
        self.runtime_stash_order = frame.stash_order;
        self.group_input_images = frame.saved_inputs;
        self.engine_cache = None;
        self.group_subs.clear();
        self.history_dirty = true;
        self.reevaluate(ctx);
        self.status = "Back in the main graph; group updated (Cmd/Ctrl+Z undoes the whole edit).".to_owned();
    }

    /// The whole project, even while editing inside a group.
    pub fn to_project_root(&self, source_image_path: Option<PathBuf>) -> ProjectFile {
        if self.group_stack.is_empty() {
            return self.to_project(source_image_path, None);
        }
        let mut sub = self.to_project(None, None);
        for f in self.group_stack.iter().rev() {
            sub.active_output = None;
            sub.soundtrack_path = None;
            let mut p = f.outer_project.clone();
            if let Some(n) = p.nodes.get_mut(f.group_index) {
                n.group_project = Some(Box::new(sub));
            }
            sub = p;
        }
        sub.source_image_path = source_image_path;
        sub.soundtrack_path = self.soundtrack.as_ref().map(|(sp, _)| sp.clone());
        sub
    }

    /// The extracted frame file a Video Frame Picker points at right now.
    fn picker_frame_path(&self, d: &EditorNodeData) -> Option<PathBuf> {
        let session = if d.picker_source_b { self.video_session_b.as_ref() } else { self.video_session.as_ref() }?;
        let n = session.frames.len();
        if n == 0 {
            return None;
        }
        let idx = if d.picker_relative {
            self.timeline_frame() as i64 + d.picker_frame as i64
        } else {
            d.picker_frame as i64
        };
        session.frames.get(idx.clamp(0, n as i64 - 1) as usize).cloned()
    }

    /// Decode a frame file through a small cache (48 frames).
    /// Up to 12 frames from across the loaded video, shrunk and tiled into
    /// one picture (for Palette Extract's "whole clip" mode).
    fn clip_montage(&self) -> Option<dgraph::ImageRef> {
        let session = self.video_session.as_ref()?;
        let n = session.frames.len();
        if n == 0 {
            return None;
        }
        let key = format!("{}|{n}", session.frames[0].display());
        if let Some((k, img)) = self.clip_montage_cache.lock().ok()?.as_ref() {
            if *k == key {
                return Some(img.clone());
            }
        }
        let picks: Vec<usize> = (0..12.min(n)).map(|i| i * n / 12.min(n)).collect();
        let tiles: Vec<Buffer> = picks
            .iter()
            .filter_map(|&i| self.load_cached_frame(&session.frames[i]))
            .map(|b| {
                let f = (b.width / 96).max(1);
                dither_core::resize::downscale_box(&b, f)
            })
            .collect();
        let first = tiles.first()?;
        let (tw, th) = (first.width, first.height);
        let cols = 4u32;
        let rows = (tiles.len() as u32).div_ceil(cols);
        let mut out = Buffer::new(tw * cols, th * rows);
        for (i, t) in tiles.iter().enumerate() {
            let (ox, oy) = ((i as u32 % cols) * tw, (i as u32 / cols) * th);
            for y in 0..th.min(t.height) {
                for x in 0..tw.min(t.width) {
                    let s = ((y * t.width + x) * 4) as usize;
                    let d = (((oy + y) * out.width + ox + x) * 4) as usize;
                    out.pixels[d..d + 4].copy_from_slice(&t.pixels[s..s + 4]);
                }
            }
        }
        let img = std::sync::Arc::new(out);
        if let Ok(mut c) = self.clip_montage_cache.lock() {
            *c = Some((key, img.clone()));
        }
        Some(img)
    }

    fn load_cached_frame(&self, path: &std::path::Path) -> Option<std::sync::Arc<Buffer>> {
        let mut guard = self.frame_cache.lock().ok()?;
        let (map, order) = &mut *guard;
        if let Some(b) = map.get(path) {
            return Some(b.clone());
        }
        let img = image::open(path).ok()?;
        let buf = std::sync::Arc::new(Buffer::from_dynamic_image(&img));
        map.insert(path.to_path_buf(), buf.clone());
        order.push_back(path.to_path_buf());
        while order.len() > 48 {
            if let Some(old) = order.pop_front() {
                map.remove(&old);
            }
        }
        Some(buf)
    }

    /// The video frame range to play/render, from the first Video Frame
    /// In node's trim (inclusive frame indices).
    fn video_range(&self) -> Option<(usize, usize)> {
        let s = self.video_session.as_ref()?;
        let n = s.frames.len();
        if n == 0 {
            return None;
        }
        let fps = crate::video::fps_value(&s.fps).max(1.0);
        let find = |g: &EGraph| {
            g.nodes
                .iter()
                .find(|(_, n)| n.user_data.template == EditorNodeTemplate::VideoFrameIn)
                .map(|(_, n)| (n.user_data.video_trim_start, n.user_data.video_trim_end))
        };
        let trim = find(&self.state.graph)
            .or_else(|| self.group_stack.iter().find_map(|f| find(&f.outer_state.graph)))
            .unwrap_or((0.0, 0.0));
        let a = ((trim.0.max(0.0) as f64 * fps).round() as usize).min(n - 1);
        let b = if trim.1 > 0.0 { ((trim.1 as f64 * fps).round() as usize).min(n - 1) } else { n - 1 };
        Some((a, b.max(a)))
    }

    /// (Re)read the built-in templates and the user's template folder.
    fn reload_templates(&mut self) {
        let mut out: Vec<TemplateEntry> = Vec::new();
        let mut bad: Vec<String> = Vec::new();
        for (i, text) in BUILTIN_TEMPLATES.iter().enumerate() {
            match parse_template(text, true) {
                Ok(t) => out.push(t),
                Err(e) => bad.push(format!("built-in #{i}: {e}")),
            }
        }
        if let Ok(rd) = std::fs::read_dir(user_templates_dir()) {
            let mut paths: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "dithertemplate"))
                .collect();
            paths.sort();
            for p in paths {
                match std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|t| parse_template(&t, false)) {
                    Ok(t) => out.push(t),
                    Err(e) => bad.push(format!("{}: {e}", p.display())),
                }
            }
        }
        self.templates = out;
        if !bad.is_empty() {
            self.status = format!("Some templates couldn't be read: {}", bad.join("; "));
        }
    }

    /// A node of `template` with all default settings, as JSON.
    fn default_project_node_value(&mut self, template: EditorNodeTemplate) -> serde_json::Value {
        let saved = std::mem::replace(&mut self.state, ene::GraphEditorState::new(1.0));
        let id = self.add_node_from_template(template, egui::pos2(0.0, 0.0));
        let pnode = self.project_node_of(0, id);
        self.state = saved;
        serde_json::to_value(&pnode).unwrap_or(serde_json::Value::Null)
    }

    /// Turn a template's (possibly partial) graph JSON into a full project:
    /// every node starts from its defaults and the template's keys override.
    fn template_to_project(&mut self, graph: &serde_json::Value) -> Result<ProjectFile, String> {
        let nodes = graph
            .get("nodes")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "the template has no nodes".to_owned())?;
        let mut full_nodes: Vec<serde_json::Value> = Vec::new();
        for (i, n) in nodes.iter().enumerate() {
            let t = n.get("template").cloned().ok_or_else(|| format!("node {i} has no template"))?;
            let template: EditorNodeTemplate =
                serde_json::from_value(t.clone()).map_err(|e| format!("node {i}: unknown node type {t} ({e})"))?;
            let mut base = self.default_project_node_value(template);
            if let (Some(obj), Some(over)) = (base.as_object_mut(), n.as_object()) {
                obj.insert("id".to_owned(), serde_json::json!(i));
                obj.insert("uid".to_owned(), serde_json::json!(0));
                for (k, v) in over {
                    obj.insert(k.clone(), v.clone());
                }
            }
            full_nodes.push(base);
        }
        let proj = serde_json::json!({
            "version": ProjectFile::CURRENT_VERSION,
            "source_image_path": null,
            "active_output": graph.get("active_output").cloned().unwrap_or(serde_json::Value::Null),
            "nodes": full_nodes,
            "connections": graph.get("connections").cloned().unwrap_or_else(|| serde_json::json!([])),
            "linear_dither": graph.get("linear_dither").cloned().unwrap_or(serde_json::json!(false)),
        });
        serde_json::from_value(proj).map_err(|e| format!("template graph: {e}"))
    }

    /// Replace the graph with template `idx`, keeping the current source
    /// image (or loaded video) and soundtrack.
    fn apply_template(&mut self, ctx: &egui::Context, idx: usize) {
        let Some(entry) = self.templates.get(idx).cloned() else { return };
        while !self.group_stack.is_empty() {
            self.exit_group(ctx);
        }
        let mut proj = match self.template_to_project(&entry.graph) {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("Template \"{}\" couldn't be loaded: {e}", entry.name);
                return;
            }
        };
        let src = self
            .state
            .graph
            .nodes
            .iter()
            .find(|(_, n)| n.user_data.template == EditorNodeTemplate::ImageInput)
            .map(|(_, n)| (n.user_data.image.clone(), n.user_data.image_path.clone()));
        if self.video_session.is_some() {
            if let Some(n) = proj.nodes.iter_mut().find(|n| n.template == EditorNodeTemplate::ImageInput) {
                n.template = EditorNodeTemplate::VideoFrameIn;
            }
            if let Some(n) = proj.nodes.iter_mut().find(|n| n.template == EditorNodeTemplate::ImageOutput) {
                n.template = EditorNodeTemplate::VideoFrameOut;
            }
        }
        proj.soundtrack_path = self.soundtrack.as_ref().map(|(p, _)| p.clone());
        self.commit_history();
        self.stash_all_runtime();
        self.apply_project(ctx, &proj, false, true);
        if let Some((img, path)) = src {
            if let Some((_, n)) = self
                .state
                .graph
                .nodes
                .iter_mut()
                .find(|(_, n)| n.user_data.template == EditorNodeTemplate::ImageInput)
            {
                n.user_data.image = img;
                n.user_data.image_path = path;
            }
        }
        self.engine_cache = None;
        self.history_dirty = true;
        self.reevaluate(ctx);
        self.status = format!("Template \"{}\" loaded -- tweak away (Cmd/Ctrl+Z to go back).", entry.name);
    }

    /// Save the current graph as a template in `user_templates_dir()`.
    fn save_current_as_template(&mut self) {
        let name = self.template_save_name.trim().to_owned();
        if name.is_empty() {
            return;
        }
        let mut proj = self.to_project_root(None);
        proj.soundtrack_path = None;
        let tags: Vec<String> = self
            .template_save_tags
            .split(',')
            .map(|t| t.trim().to_owned())
            .filter(|t| !t.is_empty())
            .collect();
        let value = serde_json::json!({
            "name": name,
            "description": self.template_save_desc.trim(),
            "tags": tags,
            "graph": proj,
        });
        let slug: String = name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
            .collect();
        let dir = user_templates_dir();
        let path = dir.join(format!("{slug}.dithertemplate"));
        let result = std::fs::create_dir_all(&dir)
            .map_err(|e| e.to_string())
            .and_then(|_| serde_json::to_string_pretty(&value).map_err(|e| e.to_string()))
            .and_then(|json| std::fs::write(&path, json).map_err(|e| e.to_string()));
        match result {
            Ok(()) => {
                self.status = format!("Saved template to {}", path.display());
                self.template_save_name.clear();
                self.template_save_desc.clear();
                self.template_save_tags.clear();
                self.reload_templates();
            }
            Err(e) => self.status = format!("Couldn't save template: {e}"),
        }
    }

    /// Copy a .dithertemplate file into the templates folder.
    fn import_template_file(&mut self) {
        let Some(src) = rfd::FileDialog::new().add_filter(format!("{} template", crate::brand::APP_NAME), &["dithertemplate"]).pick_file() else {
            return;
        };
        let dir = user_templates_dir();
        let dest = dir.join(src.file_name().unwrap_or_default());
        match std::fs::create_dir_all(&dir).and_then(|_| std::fs::copy(&src, &dest)) {
            Ok(_) => {
                self.status = format!("Imported {}", dest.display());
                self.reload_templates();
            }
            Err(e) => self.status = format!("Couldn't import: {e}"),
        }
    }

    fn settings_window(&mut self, ctx: &egui::Context) {
        if !self.settings_open {
            return;
        }
        let mut open = true;
        egui::Window::new("Settings").open(&mut open).default_width(460.0).show(ctx, |ui| {
            ui.label(egui::RichText::new("View").strong());
            ui.horizontal_wrapped(|ui| {
                    ui.label("Zoom:");
                    if ui.button("-").clicked() {
                        self.state.pan_zoom.zoom = (self.state.pan_zoom.zoom / 1.15).clamp(0.6, 1.6);
                    }
                    if ui.button("+").clicked() {
                        self.state.pan_zoom.zoom = (self.state.pan_zoom.zoom * 1.15).clamp(0.6, 1.6);
                    }
                    ui.label(format!("{:.0}%", self.state.pan_zoom.zoom * 100.0));
                    ui.separator();
                    ui.label("Pan:");
                    let pan_step = 120.0 / self.state.pan_zoom.zoom.max(0.1);
                    // Plain ASCII labels rather than the Unicode arrow
                    // glyphs from last round (U+2190 etc) -- those didn't
                    // render ("icons don't load"), almost certainly
                    // because egui's default embedded font doesn't
                    // include that glyph range. Plain text is guaranteed
                    // to render in any font.
                    if ui.button("Left").clicked() {
                        self.state.pan_zoom.pan.x += pan_step;
                    }
                    if ui.button("Right").clicked() {
                        self.state.pan_zoom.pan.x -= pan_step;
                    }
                    if ui.button("Up").clicked() {
                        self.state.pan_zoom.pan.y += pan_step;
                    }
                    if ui.button("Down").clicked() {
                        self.state.pan_zoom.pan.y -= pan_step;
                    }
                    if ui.button("Reset View").clicked() {
                        self.state.pan_zoom.zoom = 1.0;
                        self.state.pan_zoom.pan = egui::Vec2::ZERO;
                    }
            });
            ui.label(
                egui::RichText::new(
                    "Pan: Ctrl/Option + drag on empty canvas (works on a trackpad); scroll to zoom. \
                     Clean Up (toolbar) arranges nodes left to right.",
                )
                .small()
                .weak(),
            );
            ui.separator();
            ui.label(egui::RichText::new("Look").strong());
            egui::ComboBox::from_label("Theme")
                .selected_text(THEMES[(self.theme as usize).min(THEMES.len() - 1)])
                .show_ui(ui, |ui| {
                    for (i, name) in THEMES.iter().enumerate() {
                        if ui.selectable_value(&mut self.theme, i as u8, *name).changed() {
                            set_setting("theme", serde_json::json!(i));
                        }
                    }
                });
            egui::ComboBox::from_label("Accent")
                .selected_text(ACCENTS[(self.accent as usize).min(ACCENTS.len() - 1)].0)
                .show_ui(ui, |ui| {
                    for (i, (name, rgb)) in ACCENTS.iter().enumerate() {
                        let c = egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                        if ui.selectable_value(&mut self.accent, i as u8, egui::RichText::new(*name).color(c)).changed() {
                            set_setting("accent", serde_json::json!(i));
                        }
                    }
                });
            if ui
                .checkbox(&mut self.performance, "Performance mode")
                .on_hover_text("Full-screen preview window (drag it to a projector / second display). Shift+1..9 saves the graph to a scene slot, 1..9 recalls it.")
                .changed()
            {
                self.preview_popout = self.performance;
            }
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut self.show_library, "Node Library panel");
                ui.checkbox(&mut self.show_preview_panel, "Preview panel");
                ui.checkbox(&mut self.preview_popout, "Preview in its own window");
                ui.checkbox(&mut self.show_minimap, "Mini-map");
                if ui.checkbox(&mut self.node_thumbs_on, "Thumbnails on nodes").changed() {
                    set_setting("node_thumbs", serde_json::json!(self.node_thumbs_on));
                }
            });
            if ui.button("Fit all nodes in view (F)").clicked() {
                self.frame_all();
            }
            ui.separator();
            ui.label(egui::RichText::new("Performance").strong());
            let before = self.gpu_enabled;
            ui.checkbox(&mut self.gpu_enabled, "Use the GPU").on_hover_text(
                "Runs Line Contour, Blur, Bloom and Ordered Dither on the graphics card. Off = everything on the CPU. \
                 Remembered between launches; if the GPU causes trouble, turn it off here.",
            );
            if before != self.gpu_enabled {
                if self.gpu_enabled && self.gpu.is_none() {
                    self.gpu = crate::gpu::GpuContext::new();
                    if self.gpu.is_none() {
                        self.status = "No usable GPU found -- staying on the CPU.".to_owned();
                    }
                }
                save_app_settings(self.gpu_enabled);
                self.engine_cache = None;
                self.reevaluate(ctx);
            }
            match (&self.gpu, self.gpu_enabled) {
                (Some(g), true) => ui.label(egui::RichText::new(format!("GPU: {}", g.adapter_name)).small().weak()),
                (_, false) => ui.label(egui::RichText::new("Running on the CPU.").small().weak()),
                (None, true) => ui.label(egui::RichText::new("No GPU available -- running on the CPU.").small().weak()),
            };
            ui.checkbox(&mut self.preview_on_release, "Update preview when I let go of a slider")
                .on_hover_text("Instead of updating live while you drag -- smoother on slow machines / heavy graphs.");
            ui.checkbox(&mut self.auto_preview, "Auto preview resolution")
                .on_hover_text("Lower the preview resolution automatically when the graph is slow. Renders are always full resolution.");
            ui.separator();
            ui.label(egui::RichText::new("Node groups").strong());
            ui.horizontal(|ui| {
                    if ui
                        .button("Save Group...")
                        .on_hover_text("Save the selected nodes + their wires as a reusable .dithergroup")
                        .clicked()
                    {
                        self.save_selection_as_group();
                    }
                    if ui
                        .button("Insert Group...")
                        .on_hover_text("Add a saved .dithergroup's nodes to this graph")
                        .clicked()
                    {
                        self.insert_group_from_file(ctx);
                    }
            });
            ui.separator();
            if ui.button("Show the getting-started guide").clicked() {
                self.welcome_open = true;
            }
        });
        self.settings_open = open;
    }

    /// Render template `idx` on a small copy of the current picture.
    fn make_template_thumb(&mut self, ctx: &egui::Context, idx: usize, src: &Buffer) -> Option<egui::TextureHandle> {
        let entry = self.templates.get(idx)?.clone();
        let mut proj = self.template_to_project(&entry.graph).ok()?;
        if let Some(n) = proj.nodes.iter_mut().find(|n| n.template == EditorNodeTemplate::VideoFrameIn) {
            n.template = EditorNodeTemplate::ImageInput;
        }
        let mut sc = NodeEditorScreen::new_with_gpu(false);
        sc.headless = true;
        sc.auto_preview = false;
        sc.welcome_open = false;
        sc.apply_project(ctx, &proj, false, false);
        if let Some((_, n)) = sc
            .state
            .graph
            .nodes
            .iter_mut()
            .find(|(_, n)| n.user_data.template == EditorNodeTemplate::ImageInput)
        {
            n.user_data.image = Some(src.clone());
        }
        sc.video_current_frame = Some(src.clone());
        sc.engine_cache = None;
        let factor = (src.width.max(src.height) / 160).max(1);
        sc.reevaluate_scaled(ctx, factor);
        let out = sc.last_result.take()?;
        let image = egui::ColorImage::from_rgba_unmultiplied([out.width as usize, out.height as usize], &out.pixels);
        Some(ctx.load_texture(format!("template_thumb_{idx}"), image, egui::TextureOptions::LINEAR))
    }

    fn templates_window(&mut self, ctx: &egui::Context) {
        if !self.templates_open {
            return;
        }
        // Thumbnails: one per frame, on the current picture; redone when
        // the picture changes.
        let src = self.primary_source_image().or_else(|| self.video_current_frame.clone());
        if let Some(src) = src {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            hash_buffer_sig(Some(&src), &mut h);
            self.templates.len().hash(&mut h);
            let sig = h.finish();
            if sig != self.template_thumb_sig {
                self.template_thumb_sig = sig;
                self.template_thumbs.clear();
            }
            if let Some(i) = (0..self.templates.len()).find(|i| !self.template_thumbs.contains_key(i)) {
                if let Some(tex) = self.make_template_thumb(ctx, i, &src) {
                    self.template_thumbs.insert(i, tex);
                } else {
                    // Keep a blank so a broken template isn't retried forever.
                    let blank = egui::ColorImage::new([1, 1], vec![egui::Color32::from_gray(30)]);
                    self.template_thumbs.insert(i, ctx.load_texture(format!("template_thumb_{i}"), blank, egui::TextureOptions::LINEAR));
                }
                ctx.request_repaint();
            }
        }
        let mut open = true;
        let mut use_idx: Option<usize> = None;
        let mut want_save = false;
        let mut want_import = false;
        let mut want_reload = false;
        egui::Window::new("Templates")
            .open(&mut open)
            .default_width(440.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Search:");
                    ui.add(egui::TextEdit::singleline(&mut self.template_search).hint_text("name, look or tag").desired_width(220.0));
                    if ui.small_button("Reload").clicked() {
                        want_reload = true;
                    }
                });
                let q = self.template_search.trim().to_lowercase();
                egui::ScrollArea::vertical().max_height(380.0).show(ui, |ui| {
                    for (i, t) in self.templates.iter().enumerate() {
                        if !q.is_empty()
                            && !t.name.to_lowercase().contains(&q)
                            && !t.description.to_lowercase().contains(&q)
                            && !t.tags.iter().any(|g| g.to_lowercase().contains(&q))
                        {
                            continue;
                        }
                        ui.group(|ui| {
                            ui.set_width(ui.available_width());
                            if let Some(tex) = self.template_thumbs.get(&i) {
                                let sz = tex.size_vec2();
                                if sz.x > 1.0 {
                                    let w = 200.0f32.min(ui.available_width());
                                    ui.image((tex.id(), egui::vec2(w, w * sz.y / sz.x.max(1.0))));
                                }
                            }
                            ui.horizontal(|ui| {
                                if ui.button("Use").on_hover_text("Replace the graph with this template, keeping your image/video.").clicked() {
                                    use_idx = Some(i);
                                }
                                ui.label(egui::RichText::new(&t.name).strong());
                                if !t.builtin {
                                    ui.label(egui::RichText::new("(yours)").small().weak());
                                }
                            });
                            if !t.description.is_empty() {
                                ui.label(egui::RichText::new(&t.description).small());
                            }
                            if !t.tags.is_empty() {
                                ui.label(egui::RichText::new(t.tags.join(", ")).small().weak());
                            }
                        });
                    }
                });
                ui.separator();
                ui.label(egui::RichText::new("Save the current graph as a template").strong());
                ui.add(egui::TextEdit::singleline(&mut self.template_save_name).hint_text("Name"));
                ui.add(egui::TextEdit::singleline(&mut self.template_save_desc).hint_text("Description"));
                ui.add(egui::TextEdit::singleline(&mut self.template_save_tags).hint_text("Tags, comma separated"));
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!self.template_save_name.trim().is_empty(), egui::Button::new("Save template"))
                        .clicked()
                    {
                        want_save = true;
                    }
                    if ui.button("Import file...").clicked() {
                        want_import = true;
                    }
                });
                ui.label(egui::RichText::new(format!("Your templates live in {}", user_templates_dir().display())).small().weak());
            });
        self.templates_open = open;
        if want_reload {
            self.reload_templates();
        }
        if want_save {
            self.save_current_as_template();
        }
        if want_import {
            self.import_template_file();
        }
        if let Some(i) = use_idx {
            self.apply_template(ctx, i);
        }
    }

    /// Size of the primary source image (first Image Input / video frame).
    fn primary_source_size(&self) -> Option<(u32, u32)> {
        if let Some(b) = self.video_current_frame.as_ref() {
            return Some((b.width, b.height));
        }
        self.state
            .graph
            .nodes
            .iter()
            .find(|(_, n)| n.user_data.template == EditorNodeTemplate::ImageInput)
            .and_then(|(_, n)| n.user_data.image.as_ref().map(|b| (b.width, b.height)))
    }

    /// Keep live captures and the MIDI/OSC listener in step with the graph,
    /// and re-evaluate when new frames / control values arrive.
    fn update_live_and_controls(&mut self, ctx: &egui::Context) {
        let wanted: Vec<(String, String, u32, u32, u32)> = self
            .state
            .graph
            .nodes
            .iter()
            .filter(|(_, n)| n.user_data.template == EditorNodeTemplate::LiveInput)
            .map(|(_, n)| {
                let d = &n.user_data;
                (live_key(d), d.live_device.clone(), d.live_w, d.live_h, d.live_fps)
            })
            .collect();
        self.live.retain(|k, _| wanted.iter().any(|w| w.0 == *k));
        for (key, dev, w, h, fps) in &wanted {
            if !self.live.contains_key(key) {
                if self.live_devices.is_empty() {
                    self.live_devices = crate::video::list_capture_devices();
                }
                match crate::video::LiveCapture::start(dev, *w, *h, *fps) {
                    Ok(c) => {
                        self.live.insert(key.clone(), c);
                    }
                    Err(e) => self.status = format!("Live input: {e}"),
                }
            }
        }
        let mut need_eval = false;
        if !self.live.is_empty() {
            ctx.request_repaint_after(std::time::Duration::from_millis(15));
            let gen: u64 = self.live.values().map(|c| c.generation()).sum();
            if gen != self.live_seen_gen {
                self.live_seen_gen = gen;
                need_eval = true;
            }
        }
        let has_ctrl = self
            .state
            .graph
            .nodes
            .iter()
            .any(|(_, n)| n.user_data.template == EditorNodeTemplate::Controller);
        if has_ctrl || self.learning.is_some() {
            self.control.ensure_started();
            ctx.request_repaint_after(std::time::Duration::from_millis(30));
            let gen = self.control.generation();
            if gen != self.control_seen_gen {
                self.control_seen_gen = gen;
                need_eval = true;
                if let (Some(id), true) = (self.learning, gen != self.learn_from_gen) {
                    if let Some(key) = self.control.last_key() {
                        if let Some(node) = self.state.graph.nodes.get_mut(id) {
                            node.user_data.ctrl_key = key.clone();
                        }
                        self.status = format!("Controller learned: {key}");
                        self.history_dirty = true;
                    }
                    self.learning = None;
                }
            }
        }
        if need_eval && self.render_job.is_none() && !self.playing {
            self.reevaluate(ctx);
        }
    }

    /// Paint brush dabs onto the selected Paint Mask node from a drag on
    /// the preview image (`rect` is where the preview was drawn).
    fn paint_on_preview(&mut self, resp: &egui::Response, rect: egui::Rect) -> bool {
        let target = self.selected_existing().into_iter().find(|id| {
            self.state
                .graph
                .nodes
                .get(*id)
                .is_some_and(|n| n.user_data.template == EditorNodeTemplate::PaintMask && n.user_data.paint_active)
        });
        let Some(target) = target else { return false };
        if !(resp.dragged() || resp.drag_started() || resp.clicked()) {
            self.paint_last = None;
            return false;
        }
        let Some(pos) = resp.interact_pointer_pos() else { return false };
        let Some(node) = self.state.graph.nodes.get_mut(target) else { return false };
        let d = &mut node.user_data;
        let spacing = d.paint_brush * rect.width() * 0.3;
        if let Some(last) = self.paint_last {
            if last.distance(pos) < spacing.max(1.0) {
                return false;
            }
        }
        self.paint_last = Some(pos);
        let u = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
        let v = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
        d.paint_strokes.push([u, v, d.paint_brush, if d.paint_erase { 1.0 } else { 0.0 }]);
        self.history_dirty = true;
        true
    }

    fn welcome_window(&mut self, ctx: &egui::Context) {
        if !self.welcome_open {
            return;
        }
        let mut open = true;
        let mut action: Option<u8> = None;
        let mut open_recent: Option<PathBuf> = None;
        let mut start = self.start_screen;
        egui::Window::new("Welcome")
            .open(&mut open)
            .collapsible(false)
            .default_width(420.0)
            .show(ctx, |ui| {
                crate::brand::wordmark(ui, 34.0);
                ui.label(egui::RichText::new(crate::brand::TAGLINE).weak());
                ui.separator();
                if !self.recent.is_empty() {
                    ui.heading("Recent projects");
                    for p in self.recent.clone() {
                        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                        if ui.button(name).on_hover_text(p.display().to_string()).clicked() {
                            open_recent = Some(p);
                        }
                    }
                    ui.separator();
                }
                ui.heading("Getting started");
                for (n, step) in [
                    "Open a picture (File > Open Image) or a video (File > Load Video).",
                    "Pick a look: Graph > Templates (or Cmd+K and type a name), then tweak the settings on each node.",
                    "Right-click the canvas (or Space) to add nodes; drag between dots to wire them.",
                    "Select a node and press P to preview it; Shift+P compares it with a wipe.",
                    "Animate: LFO / Beat Pulse / Controller nodes, or right-click any node > Animate & randomise, then Key here. Shift+Space plays.",
                    "Export: Export Image / SVG, or Render Video (MP4, ProRes .mov with alpha, GIF, PNG sequence).",
                ]
                .iter()
                .enumerate()
                {
                    ui.label(format!("{}. {step}", n + 1));
                }
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("Browse templates").clicked() {
                        action = Some(1);
                    }
                    if ui.button("Got it").clicked() {
                        action = Some(2);
                    }
                });
                ui.checkbox(&mut start, "Show this at startup");
            });
        if start != self.start_screen {
            self.start_screen = start;
            set_setting("start_screen", serde_json::json!(start));
        }
        if let Some(p) = open_recent {
            match self.load_project(ctx, &p) {
                Ok(_) => self.welcome_open = false,
                Err(e) => self.status = format!("Couldn't open {}: {e}", p.display()),
            }
            return;
        }
        if action == Some(1) {
            if self.templates.is_empty() {
                self.reload_templates();
            }
            self.templates_open = true;
        }
        if !open || action.is_some() {
            self.welcome_open = false;
            let dir = user_templates_dir();
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(dir.join(".welcome_seen"), "1");
        }
    }

    /// If nothing valid is being previewed (no active output, it was
    /// deleted, or its input isn't wired) but an Image Output / Video Frame
    /// Out node *is* wired, preview that one automatically.
    fn ensure_active_output(&mut self, ctx: &egui::Context) {
        let is_out = |t: EditorNodeTemplate| matches!(t, EditorNodeTemplate::ImageOutput | EditorNodeTemplate::VideoFrameOut);
        let wired = |id: ene::NodeId| {
            self.state.graph.nodes.get(id).is_some_and(|n| {
                n.get_input("image").ok().is_some_and(|i| self.state.graph.connections.get(i).is_some())
            })
        };
        let current_ok = self.active_output.is_some_and(|id| {
            self.state.graph.nodes.get(id).is_some()
                && (!is_out(self.state.graph.nodes[id].user_data.template) || wired(id))
        });
        if current_ok {
            return;
        }
        let candidate = self
            .state
            .graph
            .nodes
            .iter()
            .filter(|(id, n)| is_out(n.user_data.template) && wired(*id))
            .map(|(id, n)| (id, n.user_data.template))
            .min_by_key(|(_, t)| if *t == EditorNodeTemplate::VideoFrameOut { 0 } else { 1 })
            .map(|(id, _)| id);
        if let Some(id) = candidate {
            if Some(id) != self.active_output {
                self.active_output = Some(id);
                self.reevaluate(ctx);
            }
        }
    }

    fn edit_node(&mut self, id: ene::NodeId, f: impl FnOnce(&mut EditorNodeData)) {
        if let Some(n) = self.state.graph.nodes.get_mut(id) {
            f(&mut n.user_data);
        }
    }

    /// Replace the graph with one of the `STARTERS` example graphs,
    /// reusing the current source image (or the loaded video).
    pub fn load_starter(&mut self, ctx: &egui::Context, which: usize) {
        use EditorNodeTemplate as T;
        if !self.group_stack.is_empty() {
            self.exit_group(ctx);
        }
        let src = self
            .state
            .graph
            .nodes
            .iter()
            .find(|(_, n)| n.user_data.template == T::ImageInput)
            .map(|(_, n)| (n.user_data.image.clone(), n.user_data.image_path.clone()));
        self.commit_history();
        self.stash_all_runtime();
        self.state = ene::GraphEditorState::new(1.0);
        self.engine_cache = None;
        self.active_output = None;
        self.result_texture = None;
        self.last_result = None;
        let video = self.video_session.is_some();
        let at = |c: f32, r: f32| egui::pos2(40.0 + c * 250.0, 140.0 + r * 230.0);
        let input = if video {
            self.add_node_from_template(T::VideoFrameIn, at(0.0, 0.0))
        } else {
            let id = self.add_node_from_template(T::ImageInput, at(0.0, 0.0));
            if let Some((img, path)) = src {
                self.edit_node(id, |d| {
                    d.image = img;
                    d.image_path = path;
                });
            }
            id
        };
        let out_t = if video { T::VideoFrameOut } else { T::ImageOutput };
        let (out, hint) = match which {
            0 => {
                let m = self.add_node_from_template(T::DatamoshTransition, at(1.0, 0.0));
                self.edit_node(m, |d| d.mosh_start = 30);
                self.connect(input, "image", m, "image");
                let key = if self.video_session_b.is_some() {
                    self.add_node_from_template(T::VideoFrameInB, at(0.0, 1.0))
                } else {
                    self.add_node_from_template(T::ImageInput, at(0.0, 1.0))
                };
                self.connect(key, "image", m, "keyframe");
                let out = self.add_node_from_template(out_t, at(2.0, 0.0));
                self.connect(m, "image", out, "image");
                (out, "At frame 30 the picture switches to the keyframe input (Video B, or load an image into the lower Image Input) and then melts with the clip's motion. Press Play.")
            }
            1 => {
                let vhs = self.add_node_from_template(T::Vhs, at(1.0, 0.0));
                let inv = self.add_node_from_template(T::Invert, at(2.0, 1.0));
                let beat = self.add_node_from_template(T::BeatPulse, at(1.0, 1.0));
                self.edit_node(beat, |d| {
                    d.beat_use_bpm = true;
                    d.beat_decay = 0.15;
                });
                let mix = self.add_node_from_template(T::ModMix, at(3.0, 0.0));
                self.edit_node(mix, |d| d.modmix_amount = 0.8);
                self.connect(input, "image", vhs, "image");
                self.connect(vhs, "image", mix, "a");
                self.connect(vhs, "image", inv, "image");
                self.connect(inv, "image", mix, "b");
                self.connect(beat, "modulation", mix, "modulation");
                let out = self.add_node_from_template(out_t, at(4.0, 0.0));
                self.connect(mix, "image", out, "image");
                (out, "VHS look with an inverted flash on every beat (120 BPM metronome -- load audio in the Beat Pulse for real beats). Press Play.")
            }
            2 => {
                let td = self.add_node_from_template(T::TimeDisplace, at(1.0, 0.0));
                let stats = self.add_node_from_template(T::ImageStats, at(1.0, 1.0));
                self.edit_node(stats, |d| {
                    d.stats_kind = dither_core::dither::signals::StatKind::Motion;
                    d.stats_gain = 8.0;
                });
                let mix = self.add_node_from_template(T::ModMix, at(2.0, 0.0));
                self.connect(input, "image", td, "image");
                self.connect(input, "image", mix, "a");
                self.connect(td, "image", mix, "b");
                self.connect(input, "image", stats, "image");
                self.connect(stats, "modulation", mix, "modulation");
                let out = self.add_node_from_template(out_t, at(3.0, 0.0));
                self.connect(mix, "image", out, "image");
                (out, "Slit-scan that appears as the footage moves (Image Stats motion drives the mix). Press Play on a video.")
            }
            3 => {
                let lfo = self.add_node_from_template(T::Lfo, at(0.0, 1.0));
                self.edit_node(lfo, |d| d.lfo_rate = 0.5);
                let tw = self.add_node_from_template(T::Twirl, at(1.0, 0.0));
                self.edit_node(tw, |d| d.twirl_strength = 240.0);
                let ed = self.add_node_from_template(T::ErrorDiffusion, at(2.0, 0.0));
                self.connect(input, "image", tw, "image");
                self.connect(lfo, "modulation", tw, "modulation");
                self.connect(tw, "image", ed, "image");
                let out = self.add_node_from_template(out_t, at(3.0, 0.0));
                self.connect(ed, "image", out, "image");
                (out, "An LFO swings the twirl in and out before dithering. Press Play (works on a still too).")
            }
            _ => {
                let sm = self.add_node_from_template(T::MotionSmear, at(1.0, 0.0));
                self.edit_node(sm, |d| {
                    d.mosh_amplify = 1.3;
                    d.mosh_heal = 0.03;
                });
                self.connect(input, "image", sm, "image");
                let out = self.add_node_from_template(out_t, at(2.0, 0.0));
                self.connect(sm, "image", out, "image");
                (out, "Liquid datamosh smear that slowly heals. Press Play on a video.")
            }
        };
        self.active_output = Some(out);
        self.history_dirty = true;
        self.reevaluate(ctx);
        self.status = hint.to_owned();
    }

    /// Start rendering the video (`animation` = false) or the still's
    /// animation on a background thread, from a snapshot of the graph.
    pub fn start_background_render(&mut self, animation: bool, output: PathBuf) -> Result<(), String> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;
        if self.bg_render.is_some() || self.render_job.is_some() {
            return Err("A render is already running.".to_owned());
        }
        if !animation && self.video_session.is_none() {
            return Err("No video loaded.".to_owned());
        }
        let project = self.to_project_root(None);
        // Pixels aren't in the project: carry every node's image by uid.
        let mut images = self.group_images.clone();
        let mut grab = |g: &EGraph| {
            for (_, n) in g.nodes.iter() {
                if let Some(img) = &n.user_data.image {
                    images.insert(n.user_data.uid, (img.clone(), n.user_data.image_path.clone()));
                }
            }
        };
        grab(&self.state.graph);
        for f in &self.group_stack {
            grab(&f.outer_state.graph);
        }
        let copy = |s: &crate::video::VideoSession| crate::video::VideoSession {
            work: s.work.clone(),
            frames: s.frames.clone(),
            fps: s.fps.clone(),
        };
        let session = self.video_session.as_ref().map(copy);
        let session_b = self.video_session_b.as_ref().map(copy);
        let (vin, vin_b) = (self.video_input_path.clone(), self.video_input_path_b.clone());
        let (export_fps, anim_frames, anim_fps) = (self.export_fps, self.anim_frames, self.anim_fps);
        let (gpu_on, downscale) = (self.gpu_enabled, self.render_downscale);
        let proxy = self.video_proxy;
        let (frame_a, frame_b) = (self.video_current_frame.clone(), self.video_current_frame_b.clone());
        let progress = Arc::new(AtomicUsize::new(0));
        let total = Arc::new(AtomicUsize::new(0));
        let finishing = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let (p2, t2, f2, c2) = (progress.clone(), total.clone(), finishing.clone(), cancel.clone());
        let handle = std::thread::spawn(move || -> String {
            let ctx = egui::Context::default();
            let mut sc = NodeEditorScreen::new();
            sc.headless = true;
            sc.welcome_open = false;
            sc.auto_preview = false;
            sc.gpu_enabled = gpu_on;
            if gpu_on && sc.gpu.is_none() {
                sc.gpu = crate::gpu::GpuContext::new();
            }
            sc.render_downscale = downscale;
            sc.video_proxy = proxy;
            sc.group_images = images.clone();
            sc.video_session = session;
            sc.video_session_b = session_b;
            sc.video_input_path = vin;
            sc.video_input_path_b = vin_b;
            sc.video_current_frame = frame_a;
            sc.video_current_frame_b = frame_b;
            sc.export_fps = export_fps;
            sc.anim_frames = anim_frames;
            sc.anim_fps = anim_fps;
            sc.apply_project(&ctx, &project, false, false);
            for (_, n) in sc.state.graph.nodes.iter_mut() {
                if let Some((img, p)) = images.get(&n.user_data.uid) {
                    n.user_data.image = Some(img.clone());
                    n.user_data.image_path = p.clone();
                }
            }
            sc.engine_cache = None;
            let started = if animation { sc.start_animation_render(output) } else { sc.start_video_render(output) };
            if let Err(e) = started {
                return format!("Render failed: {e}");
            }
            loop {
                if c2.load(Ordering::Relaxed) {
                    if let Some(j) = sc.render_job.as_mut() {
                        j.cancel = true;
                    }
                }
                sc.pump_render_job(&ctx);
                match sc.render_job.as_ref() {
                    Some(j) => {
                        p2.store(j.next, Ordering::Relaxed);
                        t2.store(j.total, Ordering::Relaxed);
                        if j.encoder.is_some() {
                            f2.store(true, Ordering::Relaxed);
                            std::thread::sleep(std::time::Duration::from_millis(20));
                        }
                    }
                    None => break,
                }
            }
            // The shared frame folders belong to the main window's session.
            sc.video_session = None;
            sc.video_session_b = None;
            sc.status.clone()
        });
        self.bg_render = Some(BgRender {
            progress,
            total,
            finishing,
            cancel,
            started: std::time::Instant::now(),
            handle: Some(handle),
        });
        self.status = "Rendering in the background -- you can keep working or switch apps.".to_owned();
        Ok(())
    }

    /// Check on the background render (called every UI frame).
    fn poll_background_render(&mut self, ctx: &egui::Context) {
        let Some(bg) = self.bg_render.as_mut() else { return };
        ctx.request_repaint_after(std::time::Duration::from_millis(250));
        if !bg.handle.as_ref().is_some_and(|h| h.is_finished()) {
            return;
        }
        let msg = bg
            .handle
            .take()
            .map(|h| h.join().unwrap_or_else(|_| "The render thread crashed.".to_owned()))
            .unwrap_or_default();
        let secs = bg.started.elapsed().as_secs_f32();
        let frames = bg.progress.load(std::sync::atomic::Ordering::Relaxed);
        self.bg_render = None;
        self.status = if frames > 0 && secs > 0.0 {
            format!("{msg} ({frames} frames in {secs:.0}s, {:.1} fps)", frames as f32 / secs)
        } else {
            msg
        };
    }

    /// xorshift random in 0..1.
    fn rand01(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        (x >> 40) as f32 / (1u64 << 24) as f32
    }

    /// The image currently flowing into `port` of node `id` (from the last
    /// evaluation), if any.
    fn upstream_image(&self, id: ene::NodeId, port: &str) -> Option<Buffer> {
        let cache = self.engine_cache.as_ref()?;
        let node = self.state.graph.nodes.get(id)?;
        let r = resolve_input(&self.state.graph, node, port, &cache.id_map)?;
        match cache.engine.cached(r.node) {
            Some(dgraph::Value::Image(b)) => Some(Buffer::clone(b)),
            _ => None,
        }
    }

    /// Palette Editor buttons: 0 shuffle, 1 from picture, 2 import, 3 export.
    fn palette_action(&mut self, id: ene::NodeId, action: u8) {
        let Some(node) = self.state.graph.nodes.get(id) else { return };
        let mut cols = node.user_data.pal_colors.clone();
        let mut locks = node.user_data.pal_locks.clone();
        let count = node.user_data.pal_count;
        locks.resize(cols.len(), false);
        match action {
            0 => {
                for i in 0..cols.len() {
                    if !locks[i] {
                        let (r, g, b) = (self.rand01(), self.rand01(), self.rand01());
                        cols[i] = [r, g, b, 1.0];
                    }
                }
            }
            1 => {
                let Some(img) = self.upstream_image(id, "image") else {
                    self.status = "Wire an image into the Palette Editor's input (and preview once) to grab its colours.".to_owned();
                    return;
                };
                let src = dither_core::dither::palette::extract_palette(&img, count.max(1));
                if cols.len() < src.len() {
                    cols.resize(src.len(), [0.0, 0.0, 0.0, 1.0]);
                    locks.resize(src.len(), false);
                }
                for (i, c) in src.into_iter().enumerate() {
                    if !locks[i] {
                        cols[i] = c;
                    }
                }
            }
            2 => {
                let Some(path) = rfd::FileDialog::new().add_filter("Palette", &["hex", "gpl", "txt", "pal"]).pick_file() else {
                    return;
                };
                match std::fs::read_to_string(&path) {
                    Ok(text) => {
                        let parsed = parse_palette_text(&text);
                        if parsed.is_empty() {
                            self.status = "No colours found in that file.".to_owned();
                            return;
                        }
                        locks = vec![false; parsed.len()];
                        cols = parsed;
                    }
                    Err(e) => {
                        self.status = format!("Couldn't read palette: {e}");
                        return;
                    }
                }
            }
            _ => {
                let Some(path) = rfd::FileDialog::new()
                    .add_filter("Hex list", &["hex"])
                    .add_filter("GIMP palette", &["gpl"])
                    .set_file_name("palette.hex")
                    .save_file()
                else {
                    return;
                };
                let to8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                let gpl = path.extension().is_some_and(|e| e == "gpl");
                let mut out = String::new();
                if gpl {
                    out.push_str(&format!("GIMP Palette\nName: {}\n#\n", crate::brand::APP_NAME));
                }
                for c in &cols {
                    let (r, g, b) = (to8(c[0]), to8(c[1]), to8(c[2]));
                    if gpl {
                        out.push_str(&format!("{r:3} {g:3} {b:3}\t#{r:02x}{g:02x}{b:02x}\n"));
                    } else {
                        out.push_str(&format!("{r:02x}{g:02x}{b:02x}\n"));
                    }
                }
                self.status = match std::fs::write(&path, out) {
                    Ok(()) => format!("Saved palette to {}", path.display()),
                    Err(e) => format!("Couldn't save palette: {e}"),
                };
                return;
            }
        }
        if let Some(node) = self.state.graph.nodes.get_mut(id) {
            node.user_data.pal_colors = cols;
            node.user_data.pal_locks = locks;
        }
        self.history_dirty = true;
    }

    /// Randomise every unlocked numeric setting of node `id`.
    fn randomise_node(&mut self, id: ene::NodeId) {
        let Some(node) = self.state.graph.nodes.get(id) else { return };
        let template = node.user_data.template;
        let locks = node.user_data.rand_locks.clone();
        let mut d = node.user_data.clone();
        for f in template.driver_fields() {
            if locks.iter().any(|l| l == f) {
                continue;
            }
            let cur = get_driver_field(&d, f);
            let spec = template.fx_kind().and_then(|k| fx_index(f).and_then(|i| k.params().get(i)));
            // "Lock seeds" (View menu) keeps every seed when randomising.
            if self.seed_lock && (f.contains("seed") || spec.is_some_and(|s| s.name == "seed")) {
                continue;
            }
            let r = self.rand01();
            let v = match spec {
                Some(sp) => {
                    let v = sp.min + (sp.max - sp.min) * r;
                    if sp.int {
                        v.round()
                    } else {
                        v
                    }
                }
                None if f.contains("seed") => (r * 999.0).round() + 1.0,
                None if cur == 0.0 => r,
                None => (cur * (0.5 + r)).max(0.0),
            };
            set_driver_field(&mut d, f, v);
        }
        if let Some(node) = self.state.graph.nodes.get_mut(id) {
            node.user_data = d;
        }
        self.history_dirty = true;
        self.status = "Randomised (Cmd/Ctrl+Z to undo).".to_owned();
    }

    /// Start pre-rendering every frame (video range, or the still's
    /// animation) into the playback cache.
    fn start_prerender(&mut self) {
        let total = match &self.video_session {
            Some(s) => {
                let (a, b) = self.video_range().unwrap_or((0, s.frames.len().saturating_sub(1)));
                (b + 1 - a) as u32
            }
            None => self.anim_frames.max(2),
        };
        self.playing = false;
        self.play_cache_on = true;
        self.play_cache.clear();
        self.reset_feedback_trails();
        self.prerender = Some((0, total));
    }

    /// Advance the pre-render by up to ~40 ms of frames per UI frame.
    fn pump_prerender(&mut self, ctx: &egui::Context) {
        let Some((mut next, total)) = self.prerender else { return };
        ctx.request_repaint();
        let start = std::time::Instant::now();
        while next < total && start.elapsed().as_millis() < 40 {
            let key = match self.video_session.is_some() {
                true => {
                    let first = self.video_range().map(|r| r.0).unwrap_or(0);
                    let idx = first + next as usize;
                    self.in_play_advance = true;
                    self.set_working_frame(ctx, idx);
                    self.in_play_advance = false;
                    idx as u32
                }
                false => {
                    let n = self.anim_frames.max(2);
                    self.current_time = next as f32 / (n - 1) as f32;
                    self.advance_feedback = true;
                    self.in_play_advance = true;
                    self.reevaluate(ctx);
                    self.in_play_advance = false;
                    next
                }
            };
            if let Some(tex) = self.result_texture.clone() {
                self.play_cache.insert(key, tex);
            }
            next += 1;
        }
        if next >= total {
            self.prerender = None;
            self.status = format!("Pre-rendered {total} frames -- press Play for full-speed playback.");
        } else {
            self.prerender = Some((next, total));
        }
    }

    /// Left/Right arrows step the selected node's algorithm / pattern.
    fn step_selected_algorithm(&mut self, ctx: &egui::Context, dir: i32) -> bool {
        let sel = self.selected_existing();
        if sel.len() != 1 {
            return false;
        }
        let id = *sel.iter().next().unwrap();
        let Some(node) = self.state.graph.nodes.get_mut(id) else { return false };
        let d = &mut node.user_data;
        let step = |cur: usize, n: usize| ((cur as i32 + dir).rem_euclid(n as i32)) as usize;
        match d.template {
            EditorNodeTemplate::ErrorDiffusion => {
                let all = KernelChoice::ALL;
                let i = all.iter().position(|k| *k == d.kernel_choice).unwrap_or(0);
                d.kernel_choice = all[step(i, all.len())];
                self.status = format!("Kernel: {}", d.kernel_choice.label());
            }
            EditorNodeTemplate::DitherLab => {
                let n = dither_core::dither::fx::LAB_ALGOS.len();
                let i = step(d.fx[0].round().max(0.0) as usize, n);
                d.fx[0] = i as f32;
                self.status = format!("Dither Lab: {}", dither_core::dither::fx::LAB_ALGOS[i]);
            }
            EditorNodeTemplate::TemporalNoise => {
                let n = dither_core::dither::effects::TEMPORAL_PATTERNS.len();
                d.temporal_pattern = step(d.temporal_pattern as usize, n) as u32;
                self.status = format!("Pattern: {}", dither_core::dither::effects::TEMPORAL_PATTERNS[d.temporal_pattern as usize]);
            }
            _ => return false,
        }
        self.history_dirty = true;
        self.reevaluate(ctx);
        true
    }

    /// Simple mode: every node's settings as one list of sliders.
    fn simple_mode_ui(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        ui.heading("Simple mode");
        ui.label(egui::RichText::new("All the graph's settings in one place. Untick Simple in the toolbar to see the nodes.").small().weak());
        let order: Vec<ene::NodeId> = self.state.node_order.iter().copied().collect();
        let mut changed = false;
        egui::ScrollArea::vertical().show(ui, |ui| {
            for id in order {
                let Some(node) = self.state.graph.nodes.get_mut(id) else { continue };
                let t = node.user_data.template;
                let fields = t.driver_fields();
                if fields.is_empty() {
                    continue;
                }
                egui::CollapsingHeader::new(t.label()).id_salt(("simple", id)).default_open(true).show(ui, |ui| {
                    for f in fields {
                        let mut v = get_driver_field(&node.user_data, f);
                        let spec = t.fx_kind().and_then(|k| fx_index(f).and_then(|i| k.params().get(i)));
                        let name = pretty_field_for(t, f);
                        let r = match spec {
                            Some(sp) => ui.add(egui::Slider::new(&mut v, sp.min..=sp.max).text(name)),
                            None => ui.add(egui::DragValue::new(&mut v).speed(0.05).prefix(format!("{name} "))),
                        };
                        if r.changed() {
                            set_driver_field(&mut node.user_data, f, v);
                            changed = true;
                        }
                    }
                });
            }
        });
        if changed {
            self.history_dirty = true;
            self.reevaluate(ctx);
        }
    }

    /// Overview of the whole graph in the canvas corner; click to jump.
    fn draw_minimap(&mut self, ui: &mut egui::Ui, editor_rect: egui::Rect) {
        let positions: Vec<egui::Pos2> = self.state.node_order.iter().filter_map(|id| self.state.node_positions.get(*id).copied()).collect();
        if positions.is_empty() {
            return;
        }
        let node = egui::vec2(240.0, 200.0);
        let mut bb = egui::Rect::from_min_size(positions[0], node);
        for p in &positions {
            bb = bb.union(egui::Rect::from_min_size(*p, node));
        }
        let zoom = self.state.pan_zoom.zoom.max(0.1);
        let view = egui::Rect::from_min_size((-self.state.pan_zoom.pan).to_pos2(), editor_rect.size() / zoom);
        bb = bb.union(view);
        let mm = egui::Rect::from_min_size(editor_rect.right_bottom() - egui::vec2(176.0, 126.0), egui::vec2(166.0, 116.0));
        let sc = (mm.width() / bb.width()).min(mm.height() / bb.height());
        let to_mm = |p: egui::Pos2| mm.min + (p - bb.min) * sc;
        let painter = ui.painter_at(mm.expand(2.0));
        painter.rect_filled(mm, egui::CornerRadius::same(4), egui::Color32::from_black_alpha(170));
        for p in &positions {
            painter.rect_filled(egui::Rect::from_min_size(to_mm(*p), node * sc), egui::CornerRadius::same(1), egui::Color32::from_gray(150));
        }
        let vr = egui::Rect::from_min_max(to_mm(view.min), to_mm(view.max));
        painter.line_segment([vr.left_top(), vr.right_top()], egui::Stroke::new(1.0_f32, egui::Color32::WHITE));
        painter.line_segment([vr.right_top(), vr.right_bottom()], egui::Stroke::new(1.0_f32, egui::Color32::WHITE));
        painter.line_segment([vr.right_bottom(), vr.left_bottom()], egui::Stroke::new(1.0_f32, egui::Color32::WHITE));
        painter.line_segment([vr.left_bottom(), vr.left_top()], egui::Stroke::new(1.0_f32, egui::Color32::WHITE));
        let resp = ui.interact(mm, ui.id().with("minimap"), egui::Sense::click_and_drag());
        if let Some(pos) = resp.interact_pointer_pos().filter(|_| resp.clicked() || resp.dragged()) {
            let g = bb.min + (pos - mm.min) / sc;
            self.state.pan_zoom.pan = -(g.to_vec2() - view.size() * 0.5);
        }
    }

    /// Fit every node into view (F).
    fn frame_all(&mut self) {
        let positions: Vec<egui::Pos2> = self.state.node_order.iter().filter_map(|id| self.state.node_positions.get(*id).copied()).collect();
        if positions.is_empty() || self.last_editor_rect.width() <= 0.0 {
            return;
        }
        let node = egui::vec2(240.0, 220.0);
        let mut bb = egui::Rect::from_min_size(positions[0], node);
        for p in &positions {
            bb = bb.union(egui::Rect::from_min_size(*p, node));
        }
        let area = self.last_editor_rect.size();
        let zoom = (area.x / (bb.width() + 80.0)).min(area.y / (bb.height() + 80.0)).clamp(0.6, 1.6);
        self.state.pan_zoom.zoom = zoom;
        let view = area / zoom;
        self.state.pan_zoom.pan = -(bb.center().to_vec2() - view * 0.5);
    }

    /// Optional separate window showing just the preview (second screen).
    fn preview_popout_window(&mut self, ctx: &egui::Context) {
        if !self.preview_popout || self.headless {
            return;
        }
        let tex = self.result_texture.clone();
        let mut close = false;
        ctx.show_viewport_immediate(
            egui::ViewportId::from_hash_of("dither_preview_popout"),
            egui::ViewportBuilder::default()
                .with_title(format!("{} - preview", crate::brand::APP_NAME))
                .with_inner_size([900.0, 650.0])
                .with_fullscreen(self.performance),
            |ctx, _class| {
                // A separate viewport has no parent Ui to show_inside().
                #[allow(deprecated)]
                egui::CentralPanel::default().show(ctx, |ui| match &tex {
                    Some(t) => {
                        let size = fit_within(t.size_vec2(), ui.available_size());
                        ui.centered_and_justified(|ui| {
                            ui.image((t.id(), size));
                        });
                    }
                    None => {
                        ui.label("No preview yet.");
                    }
                });
                if ctx.input(|i| i.viewport().close_requested()) {
                    close = true;
                }
            },
        );
        if close {
            self.preview_popout = false;
        }
    }

    /// Export the last result as plotter/laser paths (horizontal strokes
    /// over dark pixels, joined per row).
    fn export_plotter_svg(&mut self) {
        let Some(img) = self.last_result.clone() else { return };
        let Some(path) = rfd::FileDialog::new().add_filter("SVG", &["svg"]).set_file_name("plot.svg").save_file() else {
            return;
        };
        let (w, h) = (img.width as usize, img.height as usize);
        let mut d = String::new();
        let mut strokes = 0usize;
        for y in 0..h {
            let mut x = 0;
            while x < w {
                let o = (y * w + x) * 4;
                let l = (0.299 * img.pixels[o] as f32 + 0.587 * img.pixels[o + 1] as f32 + 0.114 * img.pixels[o + 2] as f32) / 255.0;
                if l < 0.5 {
                    let start = x;
                    while x < w {
                        let o2 = (y * w + x) * 4;
                        let l2 = (0.299 * img.pixels[o2] as f32 + 0.587 * img.pixels[o2 + 1] as f32 + 0.114 * img.pixels[o2 + 2] as f32) / 255.0;
                        if l2 >= 0.5 {
                            break;
                        }
                        x += 1;
                    }
                    d.push_str(&format!("M{start} {}.5H{x}", y));
                    strokes += 1;
                } else {
                    x += 1;
                }
            }
        }
        let svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\"><path d=\"{d}\" fill=\"none\" stroke=\"black\" stroke-width=\"1\" stroke-linecap=\"round\"/></svg>"
        );
        self.status = match std::fs::write(&path, svg) {
            Ok(()) => format!("Saved {strokes} plotter strokes to {}", path.display()),
            Err(e) => format!("Couldn't save: {e}"),
        };
    }

    /// Remember a project in the recent list (start screen).
    pub fn note_recent(&mut self, path: &std::path::Path) {
        self.recent.retain(|p| p != path);
        self.recent.insert(0, path.to_path_buf());
        self.recent.truncate(8);
        set_setting(
            "recent",
            serde_json::Value::Array(self.recent.iter().map(|p| serde_json::json!(p.to_string_lossy())).collect()),
        );
    }

    fn toggle_play(&mut self) {
        self.playing = !self.playing;
        self.play_clock = None;
        self.play_accum = 0.0;
        self.play_last_frame = None;
        self.status = if self.playing { "Playing (Shift+Space to pause).".to_owned() } else { "Paused.".to_owned() };
    }

    /// Advance playback by one frame when it's due. Always steps exactly
    /// one frame (never skips), so Feedback / Datamosh / Time Displace see
    /// every frame; if the graph is slower than the clip's fps, playback
    /// simply runs slower.
    fn play_tick(&mut self, ctx: &egui::Context) {
        if !self.playing || self.render_job.is_some() {
            self.play_clock = None;
            return;
        }
        ctx.request_repaint();
        let now = std::time::Instant::now();
        let dt = self.play_clock.map(|t| now.duration_since(t).as_secs_f32()).unwrap_or(0.0);
        self.play_clock = Some(now);
        let fps = match &self.video_session {
            Some(s) => crate::video::fps_value(&s.fps) as f32,
            None => self.anim_fps,
        };
        let period = 1.0 / fps.max(1.0);
        self.play_accum = (self.play_accum + dt).min(period * 2.0);
        if self.play_accum < period && self.play_last_frame.is_some() {
            return;
        }
        self.play_accum = (self.play_accum - period).max(0.0);
        if let Some(last) = self.play_last_frame {
            let inst = 1.0 / now.duration_since(last).as_secs_f32().max(1e-3);
            self.play_fps = if self.play_fps <= 0.0 { inst } else { self.play_fps * 0.85 + inst * 0.15 };
        }
        self.play_last_frame = Some(now);
        if let Some(n) = self.video_session.as_ref().map(|s| s.frames.len()) {
            if n < 2 {
                self.playing = false;
                return;
            }
            let (first, last) = self.video_range().unwrap_or((0, n - 1));
            let next = self.video_frame + 1;
            let target = if self.video_frame < first || next > last {
                if self.play_loop || self.video_frame < first {
                    first
                } else {
                    self.playing = false;
                    return;
                }
            } else {
                next
            };
            if self.play_cache_on {
                if let Some(tex) = self.play_cache.get(&(target as u32)).cloned() {
                    self.video_frame = target;
                    self.current_time = if n > 1 { target as f32 / (n - 1) as f32 } else { 0.0 };
                    self.result_texture = Some(tex);
                    return;
                }
            }
            if target == first {
                self.reset_feedback_trails();
            }
            self.in_play_advance = true;
            self.set_working_frame(ctx, target);
            self.in_play_advance = false;
            if self.play_cache_on && self.play_cache.len() < 4000 {
                if let Some(tex) = self.result_texture.clone() {
                    self.play_cache.insert(target as u32, tex);
                }
            }
        } else {
            let n = self.anim_frames.max(2);
            let next = self.timeline_frame() + 1;
            let frame = if next >= n {
                if !self.play_loop {
                    self.playing = false;
                    return;
                }
                self.reset_feedback_trails();
                0
            } else {
                next
            };
            self.current_time = frame as f32 / (n - 1) as f32;
            if self.play_cache_on {
                if let Some(tex) = self.play_cache.get(&frame).cloned() {
                    self.result_texture = Some(tex);
                    return;
                }
            }
            self.advance_feedback = true;
            self.in_play_advance = true;
            self.reevaluate(ctx);
            self.in_play_advance = false;
            if self.play_cache_on && self.play_cache.len() < 4000 {
                if let Some(tex) = self.result_texture.clone() {
                    self.play_cache.insert(frame, tex);
                }
            }
        }
    }

    /// Make the first selected image-producing node the A/B compare
    /// target. Returns whether anything changed.
    fn set_compare_from_selection(&mut self) -> bool {
        let pick = self.selected_existing().into_iter().find(|id| {
            self.state.graph.nodes.get(*id).is_some_and(|n| {
                n.user_data.template == EditorNodeTemplate::ImageOutput
                    || n.user_data.template.ports().1.first() == Some(&"image")
            })
        });
        match pick {
            Some(id) => {
                self.compare_output = Some(id);
                self.status = "Comparing: drag the wipe slider in the Preview panel (Shift+P sets, x clears).".to_owned();
                true
            }
            None => {
                self.status = "Select a node with an image output, then press Shift+P to compare it.".to_owned();
                false
            }
        }
    }

    /// Evaluate the compare node and wipe it against `base` (the active
    /// output) for display. `None` when compare is off or not an image.
    fn compare_composite(
        &self,
        engine: &mut dgraph::Graph,
        id_map: &HashMap<ene::NodeId, dgraph::NodeId>,
        base: &Buffer,
        gpu: Option<&dyn dgraph::GpuAccelerator>,
        active: ene::NodeId,
    ) -> Option<Buffer> {
        let cmp = self.compare_output?;
        if cmp == active {
            return None;
        }
        let id = *id_map.get(&cmp)?;
        let other = match engine.evaluate_with_gpu(id, gpu) {
            Ok(dgraph::Value::Image(b)) => b,
            _ => return None,
        };
        let (w, h) = (base.width, base.height);
        let other = dither_core::dither::crossmod::fit(&other, w, h);
        let mut out = base.clone();
        let split = if self.compare_vertical {
            (self.compare_wipe.clamp(0.0, 1.0) * w as f32) as u32
        } else {
            (self.compare_wipe.clamp(0.0, 1.0) * h as f32) as u32
        };
        for y in 0..h {
            for x in 0..w {
                let along = if self.compare_vertical { x } else { y };
                let o = ((y * w + x) * 4) as usize;
                if along == split || along + 1 == split {
                    out.pixels[o..o + 3].copy_from_slice(&[255, 255, 255]);
                } else if along > split {
                    out.pixels[o..o + 4].copy_from_slice(&other.pixels[o..o + 4]);
                }
            }
        }
        Some(out)
    }

    pub fn load_project(&mut self, ctx: &egui::Context, path: &std::path::Path) -> Result<Option<PathBuf>, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        self.group_stack.clear();
        self.group_input_images = [None, None];
        let project: ProjectFile = serde_json::from_str(&text).map_err(|e| e.to_string())?;

        if project.version != ProjectFile::CURRENT_VERSION {
            return Err(format!(
                "Unsupported project file version {} (this build supports version {})",
                project.version,
                ProjectFile::CURRENT_VERSION
            ));
        }

        let source = self.apply_project(ctx, &project, false, true);
        self.note_recent(path);
        self.reset_history();
        self.status = format!("Loaded project from {}", path.display());
        Ok(source)
    }

    /// Replace the whole graph with `project`. With `carry`, every node's
    /// runtime-only data (loaded image + its path, GIF frames, feedback
    /// trail) is moved over from the outgoing graph by `uid`, and the
    /// view's pan/zoom is kept -- that's how undo/redo/delete rebuild the
    /// graph without touching the disk. Without it (opening a file), the
    /// project's source image is reloaded from disk. `full_res` evaluates
    /// at export quality (file loads) instead of the preview downscale.
    fn apply_project(&mut self, ctx: &egui::Context, project: &ProjectFile, carry: bool, full_res: bool) -> Option<PathBuf> {
        self.frames = project.frames.clone();
        self.soundtrack = project
            .soundtrack_path
            .as_ref()
            .and_then(|p| load_audio_envelope(p, false).ok().map(|e| (p.clone(), e)));
        let mut carried: HashMap<u64, RuntimeData> = HashMap::new();
        if carry {
            for (_, node) in self.state.graph.nodes.iter_mut() {
                let d = &mut node.user_data;
                carried.insert(
                    d.uid,
                    (d.image.take(), d.image_path.take(), d.gif_frames.take(), d.gif_frame_index, d.feedback_prev.take()),
                );
            }
        }
        let (pan, zoom) = (self.state.pan_zoom.pan, self.state.pan_zoom.zoom);

        self.state = ene::GraphEditorState::new(1.0);
        self.engine_cache = None;
        if carry {
            self.state.pan_zoom.pan = pan;
            self.state.pan_zoom.zoom = zoom;
        }
        self.active_output = None;
        self.result_texture = None;
        self.last_result = None;
        self.linear_dither = project.linear_dither;

        let id_by_local = self.add_project_nodes(project, egui::Vec2::ZERO, true);

        if carry {
            for (_, node) in self.state.graph.nodes.iter_mut() {
                let uid = node.user_data.uid;
                let runtime = carried.remove(&uid).or_else(|| {
                    self.runtime_stash_order.retain(|u| *u != uid);
                    self.runtime_stash.remove(&uid)
                });
                if let Some((image, image_path, gif_frames, gif_frame_index, feedback_prev)) = runtime {
                    let d = &mut node.user_data;
                    d.image = image;
                    d.image_path = image_path;
                    d.gif_frames = gif_frames;
                    d.gif_frame_index = gif_frame_index;
                    d.feedback_prev = feedback_prev;
                }
            }
            // Nodes that didn't survive (deleted): keep their data for undo.
            for (uid, data) in carried {
                self.stash_put(uid, data);
            }
        } else {
            // Reload the source image (if any) into the first Image Input
            // node -- projects only store its path, not its pixels.
            if let Some(image_path) = &project.source_image_path {
                if let Ok(img) = image::open(image_path) {
                    let buffer = Buffer::from_dynamic_image(&img);
                    let input_local_id = project
                        .nodes
                        .iter()
                        .find(|n| n.template == EditorNodeTemplate::ImageInput)
                        .map(|n| n.id);
                    if let Some(input_id) = input_local_id.and_then(|local| id_by_local.get(&local)).copied() {
                        if let Some(node) = self.state.graph.nodes.get_mut(input_id) {
                            node.user_data.image = Some(buffer);
                            node.user_data.image_path = Some(image_path.clone());
                        }
                    }
                }
            }
        }

        self.active_output = project.active_output.and_then(|idx| id_by_local.get(&idx).copied());
        if full_res {
            self.reevaluate_scaled(ctx, 1);
        } else {
            self.reevaluate(ctx);
        }
        project.source_image_path.clone()
    }

    /// Add every node + connection in `project` to the *current* graph
    /// (nothing is cleared), positions shifted by `offset`. Returns the
    /// project-local index -> new editor node id map. `keep_uids` reuses
    /// the saved uids (restores); `false` gives the new nodes fresh ones
    /// (duplicates / inserted groups are new nodes).
    fn add_project_nodes(&mut self, project: &ProjectFile, offset: egui::Vec2, keep_uids: bool) -> HashMap<usize, ene::NodeId> {
        let mut id_by_local: HashMap<usize, ene::NodeId> = HashMap::new();

        for pnode in &project.nodes {
            let node_id = self.add_node_from_template(pnode.template, egui::pos2(pnode.x + offset.x, pnode.y + offset.y));
            if let Some(node) = self.state.graph.nodes.get_mut(node_id) {
                if keep_uids && pnode.uid != 0 {
                    node.user_data.uid = pnode.uid;
                    reserve_node_uid(pnode.uid);
                }
                node.user_data.kernel_choice = pnode.kernel_choice;
                node.user_data.bayer_size = pnode.bayer_size;
                node.user_data.line_scale = pnode.line_scale;
                node.user_data.warp_scale = pnode.warp_scale;
                node.user_data.downscale_factor = pnode.downscale_factor;
                node.user_data.upscale_factor = pnode.upscale_factor;
                node.user_data.blend_mix = pnode.blend_mix;
                node.user_data.quantize_levels = pnode.quantize_levels;
                node.user_data.expression = pnode.expression.clone();
                node.user_data.solid_color = pnode.solid_color;
                node.user_data.sample_use_point = pnode.sample_use_point;
                node.user_data.sample_x = pnode.sample_x;
                node.user_data.sample_y = pnode.sample_y;
                node.user_data.sample_chunk_radius = pnode.sample_chunk_radius;
                node.user_data.duotone_shadow = pnode.duotone_shadow;
                node.user_data.duotone_highlight = pnode.duotone_highlight;
                node.user_data.shift_r = pnode.shift_r;
                node.user_data.shift_g = pnode.shift_g;
                node.user_data.shift_b = pnode.shift_b;
                node.user_data.pixel_sort_low = pnode.pixel_sort_low;
                node.user_data.pixel_sort_high = pnode.pixel_sort_high;
                node.user_data.pixel_sort_vertical = pnode.pixel_sort_vertical;
                node.user_data.block_size = pnode.block_size;
                node.user_data.block_max_offset = pnode.block_max_offset;
                node.user_data.block_seed = pnode.block_seed;
                node.user_data.noise_amount = pnode.noise_amount;
                node.user_data.noise_seed = pnode.noise_seed;
                node.user_data.composite_mode = pnode.composite_mode;
                node.user_data.blur_radius = pnode.blur_radius;
                node.user_data.sharpen_amount = pnode.sharpen_amount;
                node.user_data.brightness = pnode.brightness;
                node.user_data.contrast = pnode.contrast;
                node.user_data.gamma_value = pnode.gamma_value;
                node.user_data.hue_shift = pnode.hue_shift;
                node.user_data.sat_mul = pnode.sat_mul;
                node.user_data.val_mul = pnode.val_mul;
                node.user_data.vignette_strength = pnode.vignette_strength;
                node.user_data.vignette_radius = pnode.vignette_radius;
                node.user_data.flip_rotate_mode = pnode.flip_rotate_mode;
                node.user_data.gen_width = pnode.gen_width;
                node.user_data.gen_height = pnode.gen_height;
                node.user_data.gen_cell_size = pnode.gen_cell_size;
                node.user_data.gen_vertical = pnode.gen_vertical;
                node.user_data.gen_color_a = pnode.gen_color_a;
                node.user_data.gen_color_b = pnode.gen_color_b;
                node.user_data.stripes_angle = pnode.stripes_angle;
                node.user_data.stripes_phase = pnode.stripes_phase;
                node.user_data.stripes_spacing = pnode.stripes_spacing;
                node.user_data.stripes_thickness = pnode.stripes_thickness;
                node.user_data.stripes_hard_edge = pnode.stripes_hard_edge;
                node.user_data.pattern_invert = pnode.pattern_invert;
                node.user_data.pattern_binarize = pnode.pattern_binarize;
                node.user_data.pattern_threshold = pnode.pattern_threshold;
                node.user_data.pattern_contrast = pnode.pattern_contrast;
                node.user_data.bars_softness = pnode.bars_softness;
                node.user_data.warp_amount = pnode.warp_amount;
                node.user_data.distort_scale = pnode.distort_scale;
                node.user_data.scanline_spacing = pnode.scanline_spacing;
                node.user_data.scanline_thickness = pnode.scanline_thickness;
                node.user_data.scanline_strength = pnode.scanline_strength;
                node.user_data.scanline_vertical = pnode.scanline_vertical;
                node.user_data.pattern_cells_w = pnode.pattern_cells_w;
                node.user_data.pattern_cells_h = pnode.pattern_cells_h;
                node.user_data.number_value = pnode.number_value;
                node.user_data.displace_x_strength = pnode.displace_x_strength;
                node.user_data.displace_y_strength = pnode.displace_y_strength;
                node.user_data.displace_amount = pnode.displace_amount;
                node.user_data.cb_shadows = pnode.cb_shadows;
                node.user_data.cb_midtones = pnode.cb_midtones;
                node.user_data.cb_highlights = pnode.cb_highlights;
                node.user_data.perspective_skew = pnode.perspective_skew;
                node.user_data.bit_crush_bits = pnode.bit_crush_bits;
                node.user_data.crop_x0 = pnode.crop_x0;
                node.user_data.crop_y0 = pnode.crop_y0;
                node.user_data.crop_x1 = pnode.crop_x1;
                node.user_data.crop_y1 = pnode.crop_y1;
                node.user_data.threshold_value = pnode.threshold_value;
                node.user_data.palette_size = pnode.palette_size;
                node.user_data.convert_from = pnode.convert_from;
                node.user_data.convert_to = pnode.convert_to;
                node.user_data.map_is_pattern = pnode.map_is_pattern;
                node.user_data.color_grid_interval = pnode.color_grid_interval;
                node.user_data.color_grid_brightness_mix = pnode.color_grid_brightness_mix;
                node.user_data.mask_invert = pnode.mask_invert;
                node.user_data.sensor_kind = pnode.sensor_kind;
                node.user_data.sensor_area = pnode.sensor_area;
                node.user_data.sensor_gain = pnode.sensor_gain;
                node.user_data.sensor_gamma = pnode.sensor_gamma;
                node.user_data.sensor_invert = pnode.sensor_invert;
                node.user_data.field_kind = pnode.field_kind;
                node.user_data.field_cx = pnode.field_cx;
                node.user_data.field_cy = pnode.field_cy;
                node.user_data.field_angle = pnode.field_angle;
                node.user_data.field_phase = pnode.field_phase;
                node.user_data.field_scale = pnode.field_scale;
                node.user_data.mod_op = pnode.mod_op;
                node.user_data.mod_a_const = pnode.mod_a_const;
                node.user_data.mod_b_const = pnode.mod_b_const;
                node.user_data.mod_mix = pnode.mod_mix;
                node.user_data.show_modulation = pnode.show_modulation;
                node.user_data.curve_points = pnode.curve_points.clone();
                node.user_data.contour_bands = pnode.contour_bands;
                node.user_data.contour_thickness = pnode.contour_thickness;
                node.user_data.contour_invert = pnode.contour_invert;
                node.user_data.halftone_cell = pnode.halftone_cell;
                node.user_data.halftone_angle = pnode.halftone_angle;
                node.user_data.halftone_invert = pnode.halftone_invert;
                node.user_data.chroma_amount = pnode.chroma_amount;
                node.user_data.bloom_threshold = pnode.bloom_threshold;
                node.user_data.bloom_intensity = pnode.bloom_intensity;
                node.user_data.channel_kind = pnode.channel_kind;
                node.user_data.join_mode = pnode.join_mode;
                node.user_data.palette_preset = pnode.palette_preset;
                node.user_data.cmyk_cell = pnode.cmyk_cell;
                node.user_data.error_serpentine = pnode.error_serpentine;
                node.user_data.flow_spacing = pnode.flow_spacing;
                node.user_data.flow_length = pnode.flow_length;
                node.user_data.flow_invert = pnode.flow_invert;
                node.user_data.ascii_cell = pnode.ascii_cell;
                node.user_data.ascii_invert = pnode.ascii_invert;
                node.user_data.jpeg_quality = pnode.jpeg_quality;
                node.user_data.jpeg_block_shift = pnode.jpeg_block_shift;
                node.user_data.jpeg_corruption = pnode.jpeg_corruption;
                node.user_data.jpeg_seed = pnode.jpeg_seed;
                node.user_data.line_spacing = pnode.line_spacing;
                node.user_data.line_thickness = pnode.line_thickness;
                node.user_data.line_amount = pnode.line_amount;
                node.user_data.line_vertical = pnode.line_vertical;
                node.user_data.line_invert = pnode.line_invert;
                node.user_data.line_dot_spacing = pnode.line_dot_spacing;
                node.user_data.line_noise_amount = pnode.line_noise_amount;
                node.user_data.line_noise_length = pnode.line_noise_length;
                node.user_data.line_noise_speed = pnode.line_noise_speed;
                node.user_data.line_noise_spike = pnode.line_noise_spike;
                node.user_data.line_noise_seed = pnode.line_noise_seed;
                node.user_data.bypassed = pnode.bypassed;
                node.user_data.xp = pnode.xp;
                node.user_data.ascii_chars = pnode.ascii_chars.clone();
                node.user_data.apply_to = pnode.apply_to;
                node.user_data.effect_mask_on = pnode.effect_mask_on;
                node.user_data.effect_mask_invert = pnode.effect_mask_invert;
                node.user_data.effect_mask_feather = pnode.effect_mask_feather;
                node.user_data.effect_mask_amount = pnode.effect_mask_amount;
                node.user_data.switch_use_b = pnode.switch_use_b;
                node.user_data.tone_curve_points = pnode.tone_curve_points.clone();
                node.user_data.tone_channel = pnode.tone_channel;
                node.user_data.halftone_shape = pnode.halftone_shape;
                node.user_data.warp_cx = pnode.warp_cx;
                node.user_data.warp_cy = pnode.warp_cy;
                node.user_data.polar_to_polar = pnode.polar_to_polar;
                node.user_data.kaleido_segments = pnode.kaleido_segments;
                node.user_data.kaleido_angle = pnode.kaleido_angle;
                node.user_data.twirl_strength = pnode.twirl_strength;
                node.user_data.twirl_radius = pnode.twirl_radius;
                node.user_data.temporal_scale = pnode.temporal_scale;
                node.user_data.temporal_seed = pnode.temporal_seed;
                node.user_data.temporal_speed = pnode.temporal_speed;
                node.user_data.feedback_decay = pnode.feedback_decay;
                node.user_data.feedback_mode = pnode.feedback_mode;
                node.user_data.mosh_block = pnode.mosh_block;
                node.user_data.mosh_search = pnode.mosh_search;
                node.user_data.mosh_amplify = pnode.mosh_amplify;
                node.user_data.mosh_residual = pnode.mosh_residual;
                node.user_data.mosh_heal = pnode.mosh_heal;
                node.user_data.mosh_start = pnode.mosh_start;
                node.user_data.mosh_refresh = pnode.mosh_refresh;
                node.user_data.modmix_mode = pnode.modmix_mode;
                node.user_data.modmix_amount = pnode.modmix_amount;
                node.user_data.modmix_invert = pnode.modmix_invert;
                node.user_data.sig_op = pnode.sig_op;
                node.user_data.sig_depth = pnode.sig_depth;
                node.user_data.sig_freq = pnode.sig_freq;
                node.user_data.sig_angle = pnode.sig_angle;
                node.user_data.xfer_mode = pnode.xfer_mode;
                node.user_data.xfer_amount = pnode.xfer_amount;
                node.user_data.xfer_radius = pnode.xfer_radius;
                node.user_data.lfo_shape = pnode.lfo_shape;
                node.user_data.lfo_rate = pnode.lfo_rate;
                node.user_data.lfo_phase = pnode.lfo_phase;
                node.user_data.lfo_duty = pnode.lfo_duty;
                node.user_data.lfo_min = pnode.lfo_min;
                node.user_data.lfo_max = pnode.lfo_max;
                node.user_data.lfo_seed = pnode.lfo_seed;
                node.user_data.beat_sensitivity = pnode.beat_sensitivity;
                node.user_data.beat_min_gap = pnode.beat_min_gap;
                node.user_data.beat_use_bpm = pnode.beat_use_bpm;
                node.user_data.beat_bpm = pnode.beat_bpm;
                node.user_data.beat_attack = pnode.beat_attack;
                node.user_data.beat_decay = pnode.beat_decay;
                node.user_data.stats_kind = pnode.stats_kind;
                node.user_data.stats_gain = pnode.stats_gain;
                node.user_data.stats_invert = pnode.stats_invert;
                node.user_data.slit_mode = pnode.slit_mode;
                node.user_data.slit_depth = pnode.slit_depth;
                node.user_data.slit_block = pnode.slit_block;
                node.user_data.slit_smooth = pnode.slit_smooth;
                node.user_data.vhs_bleed = pnode.vhs_bleed;
                node.user_data.vhs_tracking = pnode.vhs_tracking;
                node.user_data.vhs_noise = pnode.vhs_noise;
                node.user_data.vhs_wobble = pnode.vhs_wobble;
                node.user_data.vhs_fade = pnode.vhs_fade;
                node.user_data.vhs_seed = pnode.vhs_seed;
                node.user_data.pattern_equalize = pnode.pattern_equalize;
                node.user_data.group_project = pnode.group_project.as_ref().map(|p| std::sync::Arc::new((**p).clone()));
                node.user_data.group_name = pnode.group_name.clone();
                node.user_data.group_knobs = pnode.group_knobs;
                node.user_data.knob_index = pnode.knob_index;
                node.user_data.knob_value = pnode.knob_value;
                node.user_data.drivers = pnode.drivers.clone();
                node.user_data.picker_source_b = pnode.picker_source_b;
                node.user_data.picker_relative = pnode.picker_relative;
                node.user_data.picker_frame = pnode.picker_frame;
                node.user_data.video_trim_start = pnode.video_trim_start;
                node.user_data.video_trim_end = pnode.video_trim_end;
                node.user_data.mask_shape = pnode.mask_shape;
                node.user_data.mask_cx = pnode.mask_cx;
                node.user_data.mask_cy = pnode.mask_cy;
                node.user_data.mask_w = pnode.mask_w;
                node.user_data.mask_h = pnode.mask_h;
                node.user_data.mask_angle = pnode.mask_angle;
                node.user_data.mask_feather = pnode.mask_feather;
                node.user_data.shape_invert = pnode.shape_invert;
                node.user_data.paint_soft = pnode.paint_soft;
                node.user_data.paint_brush = pnode.paint_brush;
                node.user_data.paint_invert = pnode.paint_invert;
                node.user_data.live_w = pnode.live_w;
                node.user_data.live_h = pnode.live_h;
                node.user_data.live_fps = pnode.live_fps;
                node.user_data.paint_strokes = pnode.paint_strokes.clone();
                node.user_data.script_r = pnode.script_r.clone();
                node.user_data.script_g = pnode.script_g.clone();
                node.user_data.script_b = pnode.script_b.clone();
                node.user_data.live_device = pnode.live_device.clone();
                node.user_data.ctrl_key = pnode.ctrl_key.clone();
                node.user_data.jitter_band = pnode.jitter_band;
                node.user_data.jitter_amount = pnode.jitter_amount;
                node.user_data.jitter_flicker = pnode.jitter_flicker;
                node.user_data.jitter_hold = pnode.jitter_hold;
                node.user_data.jitter_seed = pnode.jitter_seed;
                if pnode.template == EditorNodeTemplate::PaletteEditor {
                    node.user_data.pal_colors = pnode.pal_colors.clone();
                    node.user_data.pal_locks = pnode.pal_locks.clone();
                }
                node.user_data.pal_count = pnode.pal_count;
                node.user_data.pal_bits = pnode.pal_bits;
                node.user_data.pal_live = pnode.pal_live;
                node.user_data.temporal_pattern = pnode.temporal_pattern;
                node.user_data.rand_locks = pnode.rand_locks.clone();
                node.user_data.collapsed = pnode.collapsed;
                if pnode.template.fx_kind().is_some() {
                    node.user_data.fx = pnode.fx;
                    node.user_data.fx_text = pnode.fx_text.clone();
                }
                node.user_data.noise_kind = pnode.noise_kind;
                node.user_data.noise_scale = pnode.noise_scale;
                node.user_data.noise_octaves = pnode.noise_octaves;
                node.user_data.noise_gen_seed = pnode.noise_gen_seed;
                node.user_data.noise_speed = pnode.noise_speed;
                node.user_data.ramp_stops = pnode.ramp_stops.clone();
                node.user_data.lut_mix = pnode.lut_mix;
                node.user_data.lut_path = pnode.lut_path.clone();
                // The table itself isn't saved -- re-read it from its file
                // (served from the in-memory cache on undo/redo).
                node.user_data.lut = pnode.lut_path.as_ref().and_then(|p| load_lut_file(p, false).ok());
                node.user_data.audio_path = pnode.audio_path.clone();
                node.user_data.audio_band = pnode.audio_band;
                node.user_data.audio_gain = pnode.audio_gain;
                node.user_data.audio_smooth = pnode.audio_smooth;
                node.user_data.audio_floor = pnode.audio_floor;
                node.user_data.audio_for_export = pnode.audio_for_export;
                node.user_data.audio_env = pnode.audio_path.as_ref().and_then(|p| load_audio_envelope(p, false).ok());
            }
            // `add_node_from_template` above already built this node's
            // ports using its freshly-*defaulted* user_data (before the
            // loaded values above were applied) -- for every other field
            // that's harmless since ports don't depend on them, but
            // Convert's and Displace's map port *types* do. Rebuild
            // those specific ports now so they match what was actually
            // saved, same as `SetConvertTypes`/`SetMapIsPattern` do when
            // the dropdowns change live.
            match pnode.template {
                EditorNodeTemplate::Convert => {
                    retype_input_port(&mut self.state.graph, node_id, "input", pnode.convert_from);
                    retype_output_port(&mut self.state.graph, node_id, "output", pnode.convert_to);
                }
                EditorNodeTemplate::DisplaceImage | EditorNodeTemplate::DisplacePattern => {
                    let map_type = if pnode.map_is_pattern { EditorDataType::Pattern } else { EditorDataType::Image };
                    retype_input_port(&mut self.state.graph, node_id, "map", map_type);
                }
                EditorNodeTemplate::Mask => {
                    let mask_type = if pnode.map_is_pattern { EditorDataType::Pattern } else { EditorDataType::Image };
                    retype_input_port(&mut self.state.graph, node_id, "mask", mask_type);
                }
                _ => {}
            }
            // Modulatable nodes build with their Modulation ports hidden
            // (default `show_modulation = false`); if this node was saved
            // with the drawer open, add its ports back now -- generically,
            // for any node kind -- so the connection loop below can rewire
            // any saved modulation wires. Mirrors the generic block in
            // `build_node`.
            if pnode.show_modulation {
                for &name in pnode.template.modulation_ports() {
                    self.state.graph.add_input_param(
                        node_id,
                        name.to_owned(),
                        EditorDataType::Modulation,
                        EditorValueType::Modulation,
                        ene::InputParamKind::ConnectionOnly,
                        true,
                    );
                }
            }
            id_by_local.insert(pnode.id, node_id);
        }
        for &node_id in id_by_local.values() {
            if self.state.graph.nodes.get(node_id).is_some_and(|n| n.user_data.effect_mask_on) {
                self.set_effect_mask(node_id, true);
            }
        }

        for conn in &project.connections {
            let (Some(&from_id), Some(&to_id)) =
                (id_by_local.get(&conn.from_node), id_by_local.get(&conn.to_node))
            else {
                continue;
            };
            self.connect(from_id, &conn.from_port, to_id, &conn.to_port);
        }

        id_by_local
    }

    pub fn ui(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let theme_key = self.theme as u16 * 100 + self.accent as u16;
        if self.applied_theme != Some(theme_key) && !self.headless {
            apply_theme_accent(ctx, self.theme, Some(self.accent as usize));
            self.applied_theme = Some(theme_key);
        }
        self.preview_popout_window(ctx);
        self.pump_render_job(ctx);
        self.pump_prerender(ctx);
        self.poll_background_render(ctx);
        if self.pending_reeval && !self.preview_paused && !ctx.input(|i| i.pointer.any_down()) {
            self.pending_reeval = false;
            self.reevaluate(ctx);
        }
        self.poll_video_load(ctx);
        self.play_tick(ctx);
        self.update_live_and_controls(ctx);
        self.templates_window(ctx);
        self.welcome_window(ctx);
        self.settings_window(ctx);
        self.shell_shortcuts(ctx);
        self.help_window(ctx);
        self.command_palette(ctx);
        if self.render_job.is_none() && !self.palette_open {
            self.handle_shortcuts(ctx);
            if let Some(g) = self.pending_ungroup.take() {
                self.ungroup(ctx, g);
            }
            if let Some(g) = self.pending_open_group.take() {
                self.enter_group(ctx, g);
            }
            if let Some(b) = self.pending_video_dialog.take() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Video", &["mp4", "mov", "mkv", "avi", "webm", "m4v"])
                    .pick_file()
                {
                    if b {
                        self.load_video_b(ctx, path);
                    } else {
                        self.status = "Extracting video frames...".to_owned();
                        self.load_video(ctx, path);
                    }
                }
            }
            self.ensure_active_output(ctx);
            if !self.group_stack.is_empty()
                && self.add_menu.is_none()
                && !ctx.egui_wants_keyboard_input()
                && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
            {
                self.exit_group(ctx);
            }
        }

        // View controls. Traced this round: `egui_node_editor`'s own
        // drag-to-pan only fires on a *middle-mouse-button* drag over
        // empty canvas (confirmed straight from its source,
        // `editor_ui.rs`: `if r.dragged() && pointer.middle_down() {
        // pan_zoom.pan += pointer.delta() }`) -- a left-button drag on
        // empty canvas instead starts a box-selection, which is exactly
        // why it "just selects." Most trackpads have no middle button at
        // all, so for a trackpad user drag-to-pan is realistically never
        // going to fire -- this isn't a bug in this app's code, and isn't
        // fixable here short of forking the library to change what
        // gesture starts a pan. The buttons below remain the reliable
        // way to navigate; scroll-to-zoom is unrelated and does work as
        // reported.
        //
        // Zoom stays clamped to 0.6x..=1.6x since node widgets visibly
        // stop laying out correctly away from 1.0x -- an inherent
        // limitation of how this style of node editor renders
        // (immediate-mode widgets re-laid-out at an arbitrary scale, not
        // a bug in this app's code), see the README for the full
        // explanation.
        self.menu_bar(ctx, ui);

        egui::Panel::bottom("node_editor_status").show_inside(ui, |ui| {
            ui.label(egui::RichText::new(&self.status).small().weak());
        });
        self.timeline_panel(ctx, ui);

        // The "node carousel": every node template, rendered as a small
        // mockup of what it looks like on the canvas (a colored title
        // strip + its actual input/output port names with the same dot
        // colors the real wires use), each draggable straight onto the
        // canvas -- or click "Add" as a non-drag fallback. This is meant
        // to answer "what does this node look like and connect to"
        // before you commit to placing it, the same question the old
        // plain-text list answered with words instead of a look-alike.
        let mut to_add: Option<EditorNodeTemplate> = None;
        if self.show_library {
            to_add = self.library_panel(ctx, ui);
        }

        if let Some(template) = to_add {
            let pos = self.next_library_pos;
            self.next_library_pos += egui::vec2(24.0, 24.0);
            let node_id = self.add_node_from_template(template, pos);
            self.status = format!("Added \"{}\" to the canvas.", template.label());
            // A freshly-added, unconnected node can't change any
            // existing evaluation, so no reevaluate() needed here --
            // it'll run naturally once the user wires it up.
            let _ = node_id;
        }

        let mut new_downscale = self.preview_downscale;
        let mut linear_changed = false;
        let mut want_load_video = false;
        let mut want_load_video_b = false;
        let mut want_render_video = false;
        let mut want_bake_lut = false;
        let mut want_load_soundtrack = false;
        let mut want_plotter = false;
        let mut paint_changed = false;
        let mut want_render_anim = false;
        let mut cancel_render = false;
        let mut new_time: Option<f32> = None;
        let mut new_video_frame = self.video_frame;
        if self.show_preview_panel {
        egui::Panel::right("node_editor_preview")
            .min_size(330.0)
            .show_inside(ui, |ui| {
                // Preview on top.
                ui.add_space(6.0);
                let ph = (ui.available_height() * 0.42).clamp(160.0, 480.0);
                match self.result_texture.clone() {
                    Some(tex) => {
                        let size = fit_within(tex.size_vec2(), egui::vec2(ui.available_width(), ph));
                        ui.vertical_centered(|ui| {
                            let resp = ui.add(
                                egui::Image::new((tex.id(), size)).corner_radius(6).sense(egui::Sense::click_and_drag()),
                            );
                            if self.paint_on_preview(&resp, resp.rect) {
                                paint_changed = true;
                            }
                        });
                    }
                    None => {
                        let (r, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), ph), egui::Sense::hover());
                        ui.painter().rect_filled(r, egui::CornerRadius::same(6), ui.visuals().extreme_bg_color);
                        ui.painter().text(
                            r.center(),
                            egui::Align2::CENTER_CENTER,
                            "No preview yet -- open an image or video (File menu)",
                            egui::FontId::proportional(13.0),
                            ui.visuals().weak_text_color(),
                        );
                    }
                }
                ui.horizontal(|ui| {
                    let info = match &self.video_session {
                        Some(v) => format!("frame {} / {}", self.video_frame + 1, v.frames.len()),
                        None => format!("t {:.2}", self.current_time),
                    };
                    ui.label(egui::RichText::new(info).monospace().small().weak());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(egui::RichText::new(format!("{:.0} ms", self.last_eval_ms)).monospace().small().weak());
                    });
                });
                ui.separator();
                egui::ScrollArea::vertical().id_salt("shell_project").show(ui, |ui| {
                // Video panel (16d): load a clip, scrub to a frame to
                // build the graph on, then render the whole thing.
                ui.heading("Video");
                let mut cancel_bg = false;
                if let Some(bg) = &self.bg_render {
                    use std::sync::atomic::Ordering;
                    let (done, total) = (bg.progress.load(Ordering::Relaxed), bg.total.load(Ordering::Relaxed));
                    let fps = done as f32 / bg.started.elapsed().as_secs_f32().max(0.1);
                    let (frac, text) = if bg.finishing.load(Ordering::Relaxed) {
                        (1.0, "Finishing the file...".to_owned())
                    } else if total > 0 {
                        let eta = (total.saturating_sub(done)) as f32 / fps.max(0.01);
                        (done as f32 / total as f32, format!("Frame {done} / {total}  -  {fps:.1} fps  -  ~{eta:.0}s left"))
                    } else {
                        (0.0, "Starting render...".to_owned())
                    };
                    ui.add(egui::ProgressBar::new(frac).text(text).animate(true));
                    ui.horizontal(|ui| {
                        if ui.button("Cancel render").clicked() {
                            cancel_bg = true;
                        }
                        ui.label(
                            egui::RichText::new("Renders in the background -- keep editing or switch apps.")
                                .small()
                                .weak(),
                        );
                    });
                }
                if cancel_bg {
                    if let Some(bg) = &self.bg_render {
                        bg.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                ui.horizontal(|ui| {
                    ui.label("Render size");
                    egui::ComboBox::from_id_salt("render_downscale")
                        .selected_text(match self.render_downscale {
                            1 => "Full",
                            2 => "1/2",
                            3 => "1/3",
                            _ => "1/4",
                        })
                        .show_ui(ui, |ui| {
                            for (v, l) in [(1u32, "Full"), (2, "1/2 (about 4x faster)"), (3, "1/3"), (4, "1/4")] {
                                ui.selectable_value(&mut self.render_downscale, v, l);
                            }
                        })
                        .response
                        .on_hover_text("Render at a smaller size for speed. Line spacing, glow etc. scale with it, so the look stays the same.");
                });
                if let Some(job) = &self.render_job {
                    let (frac, text) = if job.encoder.is_some() {
                        (1.0, "Finishing the file...".to_owned())
                    } else {
                        (job.next as f32 / job.total.max(1) as f32, format!("Rendering frame {} / {}", job.next, job.total))
                    };
                    ui.add(egui::ProgressBar::new(frac).text(text).animate(job.encoder.is_some()));
                    if job.encoder.is_none() && ui.button("Cancel render").clicked() {
                        cancel_render = true;
                    }
                    ui.label(egui::RichText::new("Avoid editing the graph until the render finishes.").small().weak());
                }
                let mut cancel_load = false;
                if let Some((job, b)) = &self.video_load {
                    let done = job.progress.load(std::sync::atomic::Ordering::Relaxed);
                    let text = if job.total > 0 {
                        format!("Loading {}: frame {done} / {}", if *b { "video B" } else { "video" }, job.total)
                    } else {
                        format!("Loading {}: frame {done}", if *b { "video B" } else { "video" })
                    };
                    let bar = egui::ProgressBar::new(job.fraction()).text(text);
                    ui.add(if job.total == 0 { bar.animate(true) } else { bar });
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("You can start building on the first frame while it loads.")
                                .small()
                                .weak(),
                        );
                        if ui.small_button("Cancel").clicked() {
                            cancel_load = true;
                        }
                    });
                }
                if cancel_load {
                    if let Some((mut job, _)) = self.video_load.take() {
                        job.cancel();
                    }
                    self.video_load_preview_shown = false;
                    self.status = "Video load cancelled.".to_owned();
                }
                ui.horizontal(|ui| {
                    let label = if self.playing { "Pause" } else { "Play" };
                    if ui
                        .add_enabled(self.render_job.is_none(), egui::Button::new(label))
                        .on_hover_text(
                            "Play the video (or the still's animation) in the preview, advancing Feedback, \
                             Datamosh, Time Displace and motion stats every frame. Shift+Space.",
                        )
                        .clicked()
                    {
                        self.toggle_play();
                    }
                    ui.checkbox(&mut self.play_loop, "Loop");
                    if ui
                        .checkbox(&mut self.play_cache_on, "Cache")
                        .on_hover_text("Keep each played frame so later loops play back at full speed. Any edit clears it.")
                        .changed()
                        && !self.play_cache_on
                    {
                        self.play_cache.clear();
                    }
                    if self.play_cache_on && !self.play_cache.is_empty() {
                        ui.label(egui::RichText::new(format!("{} cached", self.play_cache.len())).small().weak());
                    }
                });
                ui.horizontal(|ui| {
                    if self.prerender.is_none() {
                        if ui
                            .add_enabled(self.render_job.is_none(), egui::Button::new("Pre-render"))
                            .on_hover_text("Render every frame now so playback runs at full speed (fills the Cache).")
                            .clicked()
                        {
                            self.start_prerender();
                        }
                    } else if ui.button("Stop pre-render").clicked() {
                        self.prerender = None;
                    }
                    if let Some((n, t)) = self.prerender {
                        ui.add(egui::ProgressBar::new(n as f32 / t.max(1) as f32).text(format!("{n} / {t}")).desired_width(140.0));
                    }
                    let was = self.preview_paused;
                    ui.checkbox(&mut self.preview_paused, "Pause preview")
                        .on_hover_text("Stop updating the preview while you make several changes; it catches up when you untick this.");
                    if was && !self.preview_paused {
                        self.pending_reeval = true;
                    }
                    if self.playing {
                        ui.label(egui::RichText::new(format!("{:.0} fps", self.play_fps)).small().weak());
                    }
                });
                ui.horizontal(|ui| {
                    if ui.button("Load Video...").clicked() {
                        want_load_video = true;
                    }
                    if self.video_session.is_some()
                        && ui.add_enabled(self.render_job.is_none(), egui::Button::new("Render Video...")).clicked()
                    {
                        want_render_video = true;
                    }
                });
                ui.horizontal(|ui| {
                    if ui.button("Load Video B...").clicked() {
                        want_load_video_b = true;
                    }
                    if self.video_session_b.is_some() {
                        ui.label(egui::RichText::new("Video B loaded").small().weak());
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Soundtrack:");
                    let name = self
                        .soundtrack
                        .as_ref()
                        .and_then(|(p, _)| p.file_name())
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "none".to_owned());
                    ui.label(egui::RichText::new(name).small());
                    if ui
                        .small_button("Load...")
                        .on_hover_text("One audio track for the whole project: exported with renders, and used by Audio Reactive / Beat Pulse nodes that have no file of their own.")
                        .clicked()
                    {
                        want_load_soundtrack = true;
                    }
                    if self.soundtrack.is_some() && ui.small_button("x").clicked() {
                        self.soundtrack = None;
                        linear_changed = true;
                    }
                });
                if let Some(session) = &self.video_session {
                    let n = session.frames.len();
                    ui.label(
                        egui::RichText::new(format!("{n} frames @ {} fps", session.fps))
                            .small()
                            .weak(),
                    );
                    if n > 1 {
                        ui.add(egui::Slider::new(&mut new_video_frame, 0..=n - 1).text("working frame"));
                    }
                    if let Some((a, b)) = self.video_range() {
                        if a > 0 || b + 1 < n {
                            ui.label(egui::RichText::new(format!("Trimmed to frames {a}-{b} (Video Frame In node)")).small().weak());
                        }
                    }
                    ui.label(
                        egui::RichText::new("Build the graph on this frame, then Render Video applies it to all frames.")
                            .small()
                            .weak(),
                    );
                    ui.horizontal(|ui| {
                        ui.label("Output fps");
                        ui.add(
                            egui::DragValue::new(&mut self.export_fps)
                                .speed(0.5)
                                .range(0.0..=240.0),
                        )
                        .on_hover_text("0 = keep the source's frame rate. Otherwise re-encode at this fps (same duration, frames dup/drop).");
                        if self.export_fps <= 0.0 {
                            ui.label(egui::RichText::new("(source)").small().weak());
                        }
                    });
                } else {
                    ui.label(
                        egui::RichText::new("Load a video to apply this graph across every frame. Needs ffmpeg installed.")
                            .small()
                            .weak(),
                    );
                }
                ui.separator();
                ui.label(egui::RichText::new("Animate the current still").strong());
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut self.anim_frames).range(2..=3000).prefix("frames "));
                    ui.add(egui::DragValue::new(&mut self.anim_fps).range(1.0..=120.0).speed(0.5).prefix("fps "));
                });
                if self.video_session.is_none() {
                    let mut t = self.current_time;
                    if ui
                        .add(egui::Slider::new(&mut t, 0.0..=1.0).text("time"))
                        .on_hover_text("Scrub the timeline to preview Curves, Noise speed, Temporal Noise and Audio Reactive on a still.")
                        .changed()
                    {
                        new_time = Some(t);
                    }
                }
                if ui
                    .add_enabled(self.render_job.is_none(), egui::Button::new("Render Animation..."))
                    .on_hover_text(
                        "Sweep the timeline 0 -> 1 over the frame count and save an MP4 (with the Audio \
                         Reactive soundtrack, if set) or animated GIF.",
                    )
                    .clicked()
                {
                    want_render_anim = true;
                }
                ui.separator();

                ui.heading("Preview");
                // 16e: live-preview speed. Downscaling the source before
                // the graph runs makes slider drags on big images far
                // snappier; exports always run at full resolution.
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.auto_preview, "Auto")
                        .on_hover_text("Automatically pick preview quality to keep the live preview responsive (~30fps). Exports always use full resolution.");
                    ui.add_enabled_ui(!self.auto_preview, |ui| {
                        ui.label("quality");
                        let label = match new_downscale {
                            1 => "Full",
                            2 => "Half",
                            _ => "Quarter",
                        };
                        egui::ComboBox::from_id_salt("preview_quality")
                            .selected_text(label)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut new_downscale, 1, "Full");
                                ui.selectable_value(&mut new_downscale, 2, "Half");
                                ui.selectable_value(&mut new_downscale, 4, "Quarter");
                            });
                    });
                });
                if self.last_eval_ms > 0.0 {
                    let q = match self.preview_downscale {
                        1 => "Full",
                        2 => "Half",
                        _ => "Quarter",
                    };
                    ui.label(
                        egui::RichText::new(format!("{:.0} ms/eval · {q}", self.last_eval_ms))
                            .small()
                            .weak(),
                    );
                }
                if ui
                    .checkbox(&mut self.linear_dither, "Linear-light dithering")
                    .on_hover_text(
                        "Gamma-correct dithering: black/white dither nodes work in linear light, so \
                         dithered midtones read at the right brightness (plain sRGB dithering looks \
                         too bright). Affects Error Diffusion, Ordered, Random, Riemersma, Modulated \
                         Diffuse and Halftone.",
                    )
                    .changed()
                {
                    linear_changed = true;
                }
                if new_downscale > 1 && !self.auto_preview {
                    ui.label(
                        egui::RichText::new("Preview only -- exports use full resolution.")
                            .small()
                            .weak(),
                    );
                }
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(self.last_result.is_some(), egui::Button::new("Bake LUT..."))
                        .on_hover_text(
                            "Save the active output's color transform as a .cube LUT (33-point) for use in \
                             other apps or the Apply LUT node. Captures per-pixel color nodes (curves, \
                             grading, ramps, palettes); spatial effects like dithering or blur don't \
                             translate to a LUT.",
                        )
                        .clicked()
                    {
                        want_bake_lut = true;
                    }
                    if ui
                        .add_enabled(self.last_result.is_some(), egui::Button::new("Plotter SVG..."))
                        .on_hover_text("Export the result as pen-plotter / laser lines: one stroke per run of dark pixels on each row.")
                        .clicked()
                    {
                        want_plotter = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Compare:");
                    let label = self
                        .compare_output
                        .and_then(|id| self.state.graph.nodes.get(id))
                        .map(|n| n.user_data.template.label())
                        .unwrap_or("off");
                    ui.label(egui::RichText::new(label).strong());
                    if ui
                        .button("Use selected")
                        .on_hover_text("Show the selected node on the far side of a wipe line (Shift+P).")
                        .clicked()
                        && self.set_compare_from_selection()
                    {
                        linear_changed = true;
                    }
                    if self.compare_output.is_some() && ui.small_button("x").clicked() {
                        self.compare_output = None;
                        linear_changed = true;
                    }
                });
                if self.compare_output.is_some() {
                    ui.horizontal(|ui| {
                        linear_changed |= ui.add(egui::Slider::new(&mut self.compare_wipe, 0.0..=1.0).text("wipe")).changed();
                        linear_changed |= ui.checkbox(&mut self.compare_vertical, "left/right").changed();
                    });
                }
                egui::CollapsingHeader::new("Scopes")
                    .id_salt("node_editor_scopes")
                    .default_open(false)
                    .show(ui, |ui| {
                        let stale = self.scope_cache.as_ref().map(|c| c.generation) != Some(self.result_generation);
                        if stale {
                            if let Some(buf) = self.last_result.as_deref() {
                                let cache = compute_scopes(ctx, buf, self.result_generation);
                                self.scope_cache = Some(cache);
                            }
                        }
                        let Some(cache) = self.scope_cache.as_ref() else {
                            ui.label(egui::RichText::new("No output yet.").small().weak());
                            return;
                        };
                        // Histogram: luma (white) + R/G/B.
                        let width = ui.available_width().clamp(120.0, 320.0);
                        let (rect, _) = ui.allocate_exact_size(egui::vec2(width, 80.0), egui::Sense::hover());
                        let painter = ui.painter_at(rect);
                        painter.rect_filled(rect, egui::CornerRadius::same(2), egui::Color32::from_gray(18));
                        let colors = [
                            egui::Color32::from_rgb(235, 80, 80),
                            egui::Color32::from_rgb(80, 210, 100),
                            egui::Color32::from_rgb(90, 140, 255),
                            egui::Color32::from_gray(225),
                        ];
                        for ch in [3usize, 0, 1, 2] {
                            let pts: Vec<egui::Pos2> = (0..256)
                                .map(|i| {
                                    let v = (cache.hist[i][ch] as f32 / cache.hist_max as f32).min(1.0);
                                    egui::pos2(rect.left() + i as f32 / 255.0 * rect.width(), rect.bottom() - v * (rect.height() - 2.0))
                                })
                                .collect();
                            painter.add(egui::Shape::line(pts, egui::Stroke::new(1.0_f32, colors[ch])));
                        }
                        ui.label(egui::RichText::new("Histogram (R, G, B, luma)").small().weak());
                        // Waveform: luma by horizontal position.
                        ui.image((cache.waveform.id(), egui::vec2(width, 100.0)));
                        ui.label(egui::RichText::new("Waveform (luma across the frame, left to right)").small().weak());
                    });
                });
            });
        }
        if linear_changed {
            self.reevaluate(ctx);
        }
        if new_downscale != self.preview_downscale {
            self.preview_downscale = new_downscale;
            self.reevaluate(ctx);
        }
        if new_video_frame != self.video_frame {
            self.set_working_frame(ctx, new_video_frame);
        }
        if want_load_video {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Video", &["mp4", "mov", "mkv", "avi", "webm", "m4v"])
                .pick_file()
            {
                self.status = "Extracting video frames...".to_owned();
                self.load_video(ctx, path);
            }
        }
        if want_load_video_b {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Video", &["mp4", "mov", "mkv", "avi", "webm", "m4v"])
                .pick_file()
            {
                self.status = "Extracting second video's frames...".to_owned();
                self.load_video_b(ctx, path);
            }
        }
        if cancel_render {
            if let Some(job) = self.render_job.as_mut() {
                job.cancel = true;
            }
        }
        if want_bake_lut {
            self.bake_lut(ctx);
        }
        if paint_changed {
            self.reevaluate(ctx);
        }
        if want_plotter {
            self.export_plotter_svg();
        }
        if want_load_soundtrack {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Audio or video", &["mp3", "wav", "flac", "ogg", "m4a", "aac", "aiff", "aif", "mp4", "mov", "mkv", "webm"])
                .pick_file()
            {
                match load_audio_envelope(&path, true) {
                    Ok(env) => {
                        self.status = format!("Soundtrack: {:.1}s from {}", env.duration, path.display());
                        self.soundtrack = Some((path, env));
                        self.history_dirty = true;
                        self.reevaluate(ctx);
                    }
                    Err(e) => self.status = format!("Couldn't load audio: {e}"),
                }
            }
        }
        if let Some(t) = new_time {
            self.current_time = t;
            self.reevaluate(ctx);
        }
        if want_render_anim {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("animation.mp4")
                .add_filter("MP4 video", &["mp4"])
                .add_filter("ProRes 4444 with alpha", &["mov"])
                .add_filter("Animated GIF", &["gif"])
                .add_filter("PNG sequence", &["png"])
                .save_file()
            {
                match self.start_background_render(true, path) {
                    Ok(()) => self.status = "Rendering animation...".to_owned(),
                    Err(e) => self.status = format!("Animation render failed: {e}"),
                }
            }
        }
        if want_render_video {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("MP4", &["mp4"])
                .add_filter("ProRes 4444 with alpha", &["mov"])
                .add_filter("Animated GIF (optimised palette)", &["gif"])
                .add_filter("PNG sequence", &["png"])
                .set_file_name("dithered.mp4")
                .save_file()
            {
                match self.start_background_render(false, path) {
                    Ok(()) => self.status = "Rendering video...".to_owned(),
                    Err(e) => self.status = format!("Video render failed: {e}"),
                }
            }
        }

        egui::CentralPanel::default().show_inside(ui, |ui| {
            if self.simple_mode {
                self.simple_mode_ui(ctx, ui);
                return;
            }
            // Wrapping the canvas in a drop zone is what makes the Node
            // Library's cards droppable, on top of their existing
            // click-to-add "Add" button -- dropping a card here adds
            // that node the same way `add_node_from_template` always
            // has. `editor_rect` is captured right here, immediately
            // before `draw_graph_editor` is called on this same `ui`, so
            // it matches the `editor_rect = ui.max_rect()` the library
            // computes for itself inside `draw_graph_editor_inside_zoom`
            // -- needed below to convert the drop's screen position into
            // the same graph-space coordinates the library uses for node
            // positions.
            let editor_rect = ui.max_rect();
            self.last_editor_rect = editor_rect;
            self.user_state.selected = self.state.selected_nodes.iter().copied().collect();
            self.user_state.time = self.current_time;
            self.user_state.theme = self.theme;
            self.user_state.node_thumbs = self.node_thumb_tex.iter().map(|(k, t)| (*k, (t.id(), t.size_vec2()))).collect();
            self.user_state.node_info = self.node_info.clone();
            self.user_state.video_name = self
                .video_input_path
                .as_ref()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .or_else(|| self.video_error.as_ref().map(|e| format!("Couldn't load: {e}")));
            if let Some((job, false)) = &self.video_load {
                self.user_state.video_name = Some(format!("Loading... {:.0}%", job.fraction() * 100.0));
            }
            self.user_state.ctrl_info = self.control.info.clone();
            self.user_state.live_devices = self.live_devices.clone();
            self.user_state.live_status = self
                .live
                .iter()
                .map(|(k, c)| {
                    let st = match (c.error(), c.generation()) {
                        (Some(e), _) => (true, e),
                        (None, 0) => (false, "Starting capture...".to_owned()),
                        (None, n) => (false, format!("Live ({n} frames)")),
                    };
                    (k.clone(), st)
                })
                .collect();
            self.user_state.ctrl_values = self
                .state
                .graph
                .nodes
                .iter()
                .filter(|(_, n)| n.user_data.template == EditorNodeTemplate::Controller)
                .map(|(_, n)| (n.user_data.ctrl_key.clone(), self.control.value(&n.user_data.ctrl_key)))
                .collect();
            self.user_state.mod_sources = self
                .state
                .graph
                .nodes
                .iter()
                .filter(|(_, n)| n.user_data.template.ports().1.first() == Some(&"modulation"))
                .map(|(_, n)| (n.user_data.uid, format!("{} #{}", n.user_data.template.label(), n.user_data.uid % 1000)))
                .collect();
            let (inner, dropped_template) = ui.dnd_drop_zone::<EditorNodeTemplate, _>(egui::Frame::default(), |ui| {
                self.state
                    .draw_graph_editor(ui, AllEditorNodeTemplates, &mut self.user_state, Vec::new())
            });
            let graph_response = inner.inner;
            self.paint_wires(ctx);
            if self.show_minimap {
                self.draw_minimap(ui, editor_rect);
            }

            // Ctrl/Option-drag pan, handled directly rather than through
            // the library's own interaction system (which only starts a
            // pan on a middle-mouse-button drag -- see the toolbar hint
            // above). Reading raw pointer state here, rather than trying
            // to get a `Response` for the whole canvas to report
            // `.dragged()`, sidesteps needing to know whether the
            // library's own inner widgets (box-select, node dragging)
            // would otherwise swallow that response. This runs
            // unconditionally alongside whatever the library did with
            // the same drag -- on empty canvas that's normally a
            // box-selection, which may flash its outline for the
            // duration of the drag but selects nothing new (nothing
            // under an empty-canvas drag) and is harmless.
            let modifier_held = ctx.input(|i| i.modifiers.command || i.modifiers.alt);
            if modifier_held {
                let pointer_over_canvas = ctx
                    .input(|i| i.pointer.hover_pos())
                    .map(|p| editor_rect.contains(p))
                    .unwrap_or(false);
                if pointer_over_canvas && ctx.input(|i| i.pointer.primary_down()) {
                    self.state.pan_zoom.pan += ctx.input(|i| i.pointer.delta());
                }
            }

            let mut should_reevaluate = false;

            if let Some(template) = dropped_template {
                // `node_positions` is stored in the same graph-space
                // `egui_node_editor` itself uses when placing a node from
                // its own node-finder popup -- confirmed directly from
                // `editor_ui.rs`'s node-finder handling: `node_positions
                // .insert(new_node, cursor_pos - pan_zoom.pan -
                // editor_rect.min.to_vec2())`. Using that exact formula
                // here (rather than the running `next_library_pos`
                // fallback from Round 4/5) is what makes a dropped card
                // land under the cursor instead of in the corner. Note
                // this deliberately does *not* divide by `pan_zoom.zoom`
                // -- per the same source, node position math in this
                // library isn't scaled by zoom at all; zoom there only
                // changes font/spacing size via a swapped `Style`, not a
                // true coordinate transform (see the README's "canvas
                // navigation" notes for why zooming visibly deforms node
                // layout instead of cleanly scaling it).
                let drop_screen_pos = ctx
                    .input(|i| i.pointer.interact_pos().or(i.pointer.hover_pos()))
                    .unwrap_or(editor_rect.center());
                let pos = drop_screen_pos - self.state.pan_zoom.pan - editor_rect.min.to_vec2();
                self.add_node_from_template(*template, pos);
                self.status = format!("Added \"{}\" to the canvas (dropped).", template.label());
            }

            // Right-click anywhere on the canvas opens a searchable
            // "add node" popup that drops the chosen node right where you
            // clicked. This is our own menu (reliable), not the built-in
            // node-graph finder.
            if ctx.input(|i| i.pointer.secondary_clicked()) {
                self.canvas_right_click(ctx, editor_rect);
            }
            self.node_context_menu(ctx);
            self.frame_context_menu(ctx);
            self.queue_window(ctx);
            self.pump_queue(ctx);
            if let Some((screen_pos, graph_pos)) = self.add_menu {
                let mut chosen: Option<EditorNodeTemplate> = None;
                let mut keep_open = true;
                let area = egui::Area::new(egui::Id::new("add_node_menu"))
                    .fixed_pos(screen_pos)
                    .order(egui::Order::Foreground)
                    .show(ctx, |ui| {
                        egui::Frame::popup(ui.style()).show(ui, |ui| {
                            ui.set_min_width(220.0);
                            let te = ui.add(
                                egui::TextEdit::singleline(&mut self.add_menu_search)
                                    .hint_text("Add node...")
                                    .desired_width(205.0),
                            );
                            te.request_focus();
                            let s = self.add_menu_search.trim().to_lowercase();
                            egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                                for t in EditorNodeTemplate::listed() {
                                    if !s.is_empty()
                                        && !t.label().to_lowercase().contains(&s)
                                        && !t.description().to_lowercase().contains(&s)
                                    {
                                        continue;
                                    }
                                    if ui.selectable_label(false, t.label()).clicked() {
                                        chosen = Some(t);
                                    }
                                }
                            });
                        });
                    });
                if let Some(t) = chosen {
                    self.add_node_from_template(t, graph_pos);
                    self.status = format!("Added \"{}\" to the canvas.", t.label());
                    keep_open = false;
                }
                let pointer = ctx.input(|i| i.pointer.interact_pos());
                let clicked_outside = ctx.input(|i| i.pointer.any_click())
                    && pointer.map(|p| !area.response.rect.contains(p)).unwrap_or(false);
                if clicked_outside || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                    keep_open = false;
                }
                if !keep_open {
                    self.add_menu = None;
                }
            }

            if !graph_response.node_responses.is_empty() {
                self.history_dirty = true;
            }
            for response in &graph_response.node_responses {
                match response {
                    ene::NodeResponse::User(EditorResponse::LoadImage(node_id)) => {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Images", &["png", "jpg", "jpeg", "tiff", "tif", "bmp", "webp", "gif"])
                            .pick_file()
                        {
                            // Phase 7: a `.gif` gets decoded frame-by-
                            // frame instead of `image::open` -- every
                            // other extension is unchanged from before.
                            let is_gif = path
                                .extension()
                                .and_then(|e| e.to_str())
                                .map(|e| e.eq_ignore_ascii_case("gif"))
                                .unwrap_or(false);
                            if is_gif {
                                match crate::gif_io::decode_animated_gif(&path) {
                                    Ok(frames) => {
                                        let first = frames[0].0.clone();
                                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                                            node.user_data.image = Some(first);
                                            node.user_data.image_path = Some(path);
                                            node.user_data.gif_frame_index = 0;
                                            node.user_data.gif_frames = Some(frames);
                                        }
                                        should_reevaluate = true;
                                    }
                                    Err(e) => self.status = format!("Failed to open GIF: {e}"),
                                }
                            } else {
                                match image::open(&path) {
                                    Ok(img) => {
                                        let buffer = Buffer::from_dynamic_image(&img);
                                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                                            node.user_data.image = Some(buffer);
                                            node.user_data.image_path = Some(path);
                                            node.user_data.gif_frame_index = 0;
                                            node.user_data.gif_frames = None;
                                        }
                                        should_reevaluate = true;
                                    }
                                    Err(e) => self.status = format!("Failed to open image: {e}"),
                                }
                            }
                        }
                    }
                    ene::NodeResponse::User(EditorResponse::SetGifFrame(node_id, index)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            if let Some(frames) = &node.user_data.gif_frames {
                                if let Some((buf, _)) = frames.get(*index) {
                                    node.user_data.image = Some(buf.clone());
                                    node.user_data.gif_frame_index = *index;
                                }
                            }
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::ExportAnimatedGif(node_id)) => {
                        self.export_animated_gif(ctx, *node_id);
                    }
                    ene::NodeResponse::User(EditorResponse::SetKernel(node_id, kernel)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.kernel_choice = *kernel;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetBayerSize(node_id, size)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.bayer_size = *size;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetModulatedDiffuseParams(
                        node_id,
                        line_scale,
                        warp_scale,
                    )) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.line_scale = *line_scale;
                            node.user_data.warp_scale = *warp_scale;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetDownscaleFactor(node_id, factor)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.downscale_factor = *factor;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetUpscaleFactor(node_id, factor)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.upscale_factor = *factor;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetBlendMix(node_id, mix)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.blend_mix = *mix;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetQuantizeLevels(node_id, levels)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.quantize_levels = *levels;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetExpression(node_id, expression)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.expression = expression.clone();
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetSolidColor(node_id, color)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.solid_color = *color;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetSampleParams(node_id, use_point, x, y, chunk_radius)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.sample_use_point = *use_point;
                            node.user_data.sample_x = *x;
                            node.user_data.sample_y = *y;
                            node.user_data.sample_chunk_radius = *chunk_radius;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetDisplaceImage(node_id, x_strength, y_strength)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.displace_x_strength = *x_strength;
                            node.user_data.displace_y_strength = *y_strength;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetDisplacePattern(node_id, amount)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.displace_amount = *amount;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetColorDither(node_id, levels, kernel)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.quantize_levels = *levels;
                            node.user_data.kernel_choice = *kernel;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetConvertTypes(node_id, from, to)) => {
                        retype_input_port(&mut self.state.graph, *node_id, "input", *from);
                        retype_output_port(&mut self.state.graph, *node_id, "output", *to);
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.convert_from = *from;
                            node.user_data.convert_to = *to;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetMapIsPattern(node_id, is_pattern)) => {
                        let new_type = if *is_pattern { EditorDataType::Pattern } else { EditorDataType::Image };
                        retype_input_port(&mut self.state.graph, *node_id, "map", new_type);
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.map_is_pattern = *is_pattern;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::ToggleModulation(node_id, show)) => {
                        let template = self.state.graph.nodes[*node_id].user_data.template;
                        let ports = template.modulation_ports();
                        if *show {
                            // Reveal: add any modulation port that isn't
                            // already present (appended after the image
                            // input; reevaluate resolves inputs by name so
                            // order doesn't matter for correctness).
                            for &name in ports {
                                if self.state.graph.nodes[*node_id].get_input(name).is_err() {
                                    self.state.graph.add_input_param(
                                        *node_id,
                                        name.to_owned(),
                                        EditorDataType::Modulation,
                                        EditorValueType::Modulation,
                                        ene::InputParamKind::ConnectionOnly,
                                        true,
                                    );
                                }
                            }
                            if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                                node.user_data.show_modulation = true;
                            }
                            should_reevaluate = true;
                        } else {
                            // Hide: guarded so it can never silently drop a
                            // live wire -- if any modulation port is
                            // connected, refuse and ask the user to
                            // disconnect first.
                            let any_wired = ports.iter().any(|&name| {
                                self.state.graph.nodes[*node_id]
                                    .get_input(name)
                                    .ok()
                                    .map(|id| self.state.graph.connections.get(id).is_some())
                                    .unwrap_or(false)
                            });
                            if any_wired {
                                self.status = "Disconnect the modulation wires before hiding these inputs.".to_owned();
                            } else {
                                for &name in ports {
                                    if let Ok(existing) = self.state.graph.nodes[*node_id].get_input(name) {
                                        self.state.graph.remove_input_param(existing);
                                    }
                                }
                                if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                                    node.user_data.show_modulation = false;
                                }
                                should_reevaluate = true;
                            }
                        }
                    }
                    ene::NodeResponse::User(EditorResponse::SetPaletteExtract(node_id, colors)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.palette_size = *colors;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPaletteFromRegion(node_id, x, y, radius, colors)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.sample_x = *x;
                            node.user_data.sample_y = *y;
                            node.user_data.sample_chunk_radius = *radius;
                            node.user_data.palette_size = *colors;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPaletteDither(node_id, matrix_size)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.bayer_size = *matrix_size;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetBlueNoise(node_id, size, seed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.bayer_size = *size;
                            node.user_data.block_seed = *seed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetHueRotate(node_id, degrees)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.hue_shift = *degrees;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetColorBalance(node_id, shadows, midtones, highlights)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.cb_shadows = *shadows;
                            node.user_data.cb_midtones = *midtones;
                            node.user_data.cb_highlights = *highlights;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetMosaic(node_id, cell_size)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.gen_cell_size = *cell_size;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetKuwahara(node_id, radius)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.blur_radius = *radius;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPinchBulge(node_id, strength, radius, cx, cy)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.warp_amount = *strength;
                            node.user_data.vignette_radius = *radius;
                            node.user_data.sample_x = *cx;
                            node.user_data.sample_y = *cy;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetRipple(node_id, amplitude, wavelength, cx, cy)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.warp_amount = *amplitude;
                            node.user_data.distort_scale = *wavelength / 100.0;
                            node.user_data.sample_x = *cx;
                            node.user_data.sample_y = *cy;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetSensor(node_id, kind, area)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.sensor_kind = *kind;
                            node.user_data.sensor_area = *area;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetSensorAdjust(node_id, gain, gamma, smooth_radius, invert)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.sensor_gain = *gain;
                            node.user_data.sensor_gamma = *gamma;
                            node.user_data.blur_radius = *smooth_radius;
                            node.user_data.sensor_invert = *invert;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetField(node_id, kind, width, height, cx, cy, angle, phase, scale)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.field_kind = *kind;
                            node.user_data.gen_width = *width;
                            node.user_data.gen_height = *height;
                            node.user_data.field_cx = *cx;
                            node.user_data.field_cy = *cy;
                            node.user_data.field_angle = *angle;
                            node.user_data.field_phase = *phase;
                            node.user_data.field_scale = *scale;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetModMath(node_id, op, a_const, b_const, mix)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.mod_op = *op;
                            node.user_data.mod_a_const = *a_const;
                            node.user_data.mod_b_const = *b_const;
                            node.user_data.mod_mix = *mix;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetCurve(node_id, points, commit)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.curve_points = points.clone();
                        }
                        if *commit {
                            should_reevaluate = true;
                        }
                    }
                    ene::NodeResponse::User(EditorResponse::SetContourLines(node_id, bands, thickness, invert)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.contour_bands = *bands;
                            node.user_data.contour_thickness = *thickness;
                            node.user_data.contour_invert = *invert;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetHalftone(node_id, cell, angle, shape, invert)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.halftone_cell = *cell;
                            node.user_data.halftone_angle = *angle;
                            node.user_data.halftone_shape = *shape;
                            node.user_data.halftone_invert = *invert;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetToneCurve(node_id, points, commit)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.tone_curve_points = points.clone();
                        }
                        if *commit {
                            should_reevaluate = true;
                        }
                    }
                    ene::NodeResponse::User(EditorResponse::SetToneChannel(node_id, channel)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.tone_channel = *channel;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPolar(node_id, to_polar, cx, cy)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.polar_to_polar = *to_polar;
                            node.user_data.warp_cx = *cx;
                            node.user_data.warp_cy = *cy;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetKaleidoscope(node_id, seg, angle, cx, cy)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.kaleido_segments = *seg;
                            node.user_data.kaleido_angle = *angle;
                            node.user_data.warp_cx = *cx;
                            node.user_data.warp_cy = *cy;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetTwirl(node_id, strength, radius, cx, cy)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.twirl_strength = *strength;
                            node.user_data.twirl_radius = *radius;
                            node.user_data.warp_cx = *cx;
                            node.user_data.warp_cy = *cy;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetTemporalNoise(node_id, w, h, scale, seed, speed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.gen_width = *w;
                            node.user_data.gen_height = *h;
                            node.user_data.temporal_scale = *scale;
                            node.user_data.temporal_seed = *seed;
                            node.user_data.temporal_speed = *speed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetFeedback(node_id, decay, mode)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.feedback_decay = *decay;
                            node.user_data.feedback_mode = *mode;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::ResetFeedback(node_id)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.feedback_prev = None;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetNoise(node_id, w, h, kind, scale, octaves, seed, speed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.gen_width = *w;
                            node.user_data.gen_height = *h;
                            node.user_data.noise_kind = *kind;
                            node.user_data.noise_scale = *scale;
                            node.user_data.noise_octaves = *octaves;
                            node.user_data.noise_gen_seed = *seed;
                            node.user_data.noise_speed = *speed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetRampStops(node_id, stops, commit)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.ramp_stops = stops.clone();
                        }
                        if *commit {
                            should_reevaluate = true;
                        }
                    }
                    ene::NodeResponse::User(EditorResponse::LoadLut(node_id)) => {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("LUT (.cube or Hald CLUT image)", &["cube", "png", "tif", "tiff"])
                            .pick_file()
                        {
                            match load_lut_file(&path, true) {
                                Ok(table) => {
                                    let desc = format!("{} LUT, size {}", if table.is_3d { "3D" } else { "1D" }, table.size);
                                    if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                                        node.user_data.lut = Some(table);
                                        node.user_data.lut_path = Some(path.clone());
                                    }
                                    self.status = format!("Loaded {desc} from {}", path.display());
                                    should_reevaluate = true;
                                }
                                Err(e) => self.status = format!("Couldn't load LUT: {e}"),
                            }
                        }
                    }
                    ene::NodeResponse::User(EditorResponse::LoadAudio(node_id)) => {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Audio or video", &["mp3", "wav", "flac", "ogg", "m4a", "aac", "aiff", "aif", "mp4", "mov", "mkv", "webm"])
                            .pick_file()
                        {
                            match load_audio_envelope(&path, true) {
                                Ok(env) => {
                                    let secs = env.duration;
                                    if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                                        node.user_data.audio_env = Some(env);
                                        node.user_data.audio_path = Some(path.clone());
                                    }
                                    self.status = format!("Analyzed {secs:.1}s of audio from {}", path.display());
                                    should_reevaluate = true;
                                }
                                Err(e) => self.status = format!("Couldn't load audio: {e}"),
                            }
                        }
                    }
                    ene::NodeResponse::User(EditorResponse::SetAudio(node_id, band, gain, smooth, floor, for_export)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.audio_band = *band;
                            node.user_data.audio_gain = *gain;
                            node.user_data.audio_smooth = *smooth;
                            node.user_data.audio_floor = *floor;
                            node.user_data.audio_for_export = *for_export;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetLutMix(node_id, mix)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.lut_mix = *mix;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetChromaticAberration(node_id, amount)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.chroma_amount = *amount;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetBloom(node_id, threshold, radius, intensity)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.bloom_threshold = *threshold;
                            node.user_data.blur_radius = *radius;
                            node.user_data.bloom_intensity = *intensity;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetExtractChannel(node_id, kind)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.channel_kind = *kind;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetCombineChannels(node_id, mode)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.join_mode = *mode;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetBuiltinPalette(node_id, preset)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.palette_preset = *preset;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetCmykHalftone(node_id, cell)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.cmyk_cell = *cell;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetErrorSerpentine(node_id, s)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.error_serpentine = *s;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetFlowField(node_id, spacing, length, invert)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.flow_spacing = *spacing;
                            node.user_data.flow_length = *length;
                            node.user_data.flow_invert = *invert;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetAsciiDither(node_id, cell, invert)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.ascii_cell = *cell;
                            node.user_data.ascii_invert = *invert;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetJpegGlitch(node_id, quality, shift, corruption, seed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.jpeg_quality = *quality;
                            node.user_data.jpeg_block_shift = *shift;
                            node.user_data.jpeg_corruption = *corruption;
                            node.user_data.jpeg_seed = *seed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetLineContour(node_id, spacing, thickness, amount, vertical, invert, dot)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.line_spacing = *spacing;
                            node.user_data.line_thickness = *thickness;
                            node.user_data.line_amount = *amount;
                            node.user_data.line_vertical = *vertical;
                            node.user_data.line_invert = *invert;
                            node.user_data.line_dot_spacing = *dot;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetLineNoise(node_id, nv, nseed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            let d = &mut node.user_data;
                            d.line_noise_amount = nv[0];
                            d.line_noise_length = nv[1];
                            d.line_noise_speed = nv[2];
                            d.line_noise_spike = nv[3];
                            d.line_noise_seed = *nseed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetEffectMask(node_id, inv, feather, amount)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.effect_mask_invert = *inv;
                            node.user_data.effect_mask_feather = *feather;
                            node.user_data.effect_mask_amount = *amount;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetXp(node_id, xp, chars)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.xp = *xp;
                            node.user_data.ascii_chars = chars.clone();
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetBypass(node_id, bypassed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.bypassed = *bypassed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetSwitch(node_id, use_b)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.switch_use_b = *use_b;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPerspectiveSkew(node_id, skew)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.perspective_skew = *skew;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetSliceGlitch(node_id, slice_height, max_offset, seed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.block_size = *slice_height;
                            node.user_data.block_max_offset = *max_offset;
                            node.user_data.block_seed = *seed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetBitCrush(node_id, bits)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.bit_crush_bits = *bits;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetVoronoiCells(node_id, cell_count, seed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.pattern_cells_w = *cell_count;
                            node.user_data.block_seed = *seed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetCrop(node_id, x0, y0, x1, y1)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.crop_x0 = *x0;
                            node.user_data.crop_y0 = *y0;
                            node.user_data.crop_x1 = *x1;
                            node.user_data.crop_y1 = *y1;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetTile(node_id, repeat_x, repeat_y)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.pattern_cells_w = *repeat_x;
                            node.user_data.pattern_cells_h = *repeat_y;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetLevels(node_id, black_point, white_point, gamma)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.brightness = *black_point;
                            node.user_data.contrast = *white_point;
                            node.user_data.gamma_value = *gamma;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetThresholdHard(node_id, threshold)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.threshold_value = *threshold;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetMosh(node_id, st)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            let d = &mut node.user_data;
                            d.mosh_block = st.block;
                            d.mosh_search = st.search;
                            d.mosh_amplify = st.amplify;
                            d.mosh_residual = st.residual;
                            d.mosh_heal = st.heal;
                            d.mosh_start = st.start;
                            d.mosh_refresh = st.refresh;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::ResetMosh(node_id)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.mosh_prev = None;
                            node.user_data.mosh_held = None;
                            node.user_data.mosh_pair = None;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetMoshStartHere(node_id)) => {
                        let frame = self.timeline_frame();
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.mosh_start = frame;
                            node.user_data.mosh_prev = None;
                            node.user_data.mosh_held = None;
                            node.user_data.mosh_pair = None;
                        }
                        self.status = format!("Datamosh starts at frame {frame}.");
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetModMix(node_id, mode, amount, invert)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.modmix_mode = *mode;
                            node.user_data.modmix_amount = *amount;
                            node.user_data.modmix_invert = *invert;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetSignalMod(node_id, op, depth, freq, angle)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.sig_op = *op;
                            node.user_data.sig_depth = *depth;
                            node.user_data.sig_freq = *freq;
                            node.user_data.sig_angle = *angle;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetTransfer(node_id, mode, amount, radius)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.xfer_mode = *mode;
                            node.user_data.xfer_amount = *amount;
                            node.user_data.xfer_radius = *radius;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetLfo(node_id, shape, v, seed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            let d = &mut node.user_data;
                            d.lfo_shape = *shape;
                            d.lfo_rate = v[0];
                            d.lfo_phase = v[1];
                            d.lfo_duty = v[2];
                            d.lfo_min = v[3];
                            d.lfo_max = v[4];
                            d.lfo_seed = *seed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetBeat(node_id, band, v, use_bpm)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            let d = &mut node.user_data;
                            d.audio_band = *band;
                            d.beat_sensitivity = v[0];
                            d.beat_min_gap = v[1];
                            d.beat_bpm = v[2];
                            d.beat_attack = v[3];
                            d.beat_decay = v[4];
                            d.beat_use_bpm = *use_bpm;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetStats(node_id, kind, gain, invert)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.stats_kind = *kind;
                            node.user_data.stats_gain = *gain;
                            node.user_data.stats_invert = *invert;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetSlit(node_id, mode, depth, block, smooth)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            let d = &mut node.user_data;
                            d.slit_mode = *mode;
                            d.slit_depth = *depth;
                            d.slit_block = *block;
                            d.slit_smooth = *smooth;
                            let keep = d.slit_depth.saturating_sub(1) as usize;
                            d.slit_history.truncate(keep);
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::ResetSlit(node_id)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.slit_history.clear();
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetVhs(node_id, v, seed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            let d = &mut node.user_data;
                            d.vhs_bleed = v[0];
                            d.vhs_tracking = v[1];
                            d.vhs_noise = v[2];
                            d.vhs_wobble = v[3];
                            d.vhs_fade = v[4];
                            d.vhs_seed = *seed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPatternEqualize(node_id, eq)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.pattern_equalize = *eq;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetGroup(node_id, name, knobs)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.group_name = name.clone();
                            node.user_data.group_knobs = *knobs;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::Ungroup(node_id)) => {
                        self.pending_ungroup = Some(*node_id);
                    }
                    ene::NodeResponse::User(EditorResponse::OpenGroup(node_id)) => {
                        self.pending_open_group = Some(*node_id);
                    }
                    ene::NodeResponse::User(EditorResponse::SetDrivers(node_id, drivers)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.drivers = drivers.clone();
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPicker(node_id, b, rel, frame)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.picker_source_b = *b;
                            node.user_data.picker_relative = *rel;
                            node.user_data.picker_frame = *frame;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPickerHere(node_id)) => {
                        let f = self.timeline_frame() as i32;
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.picker_relative = false;
                            node.user_data.picker_frame = f;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetVideoTrim(node_id, start, end)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.video_trim_start = *start;
                            node.user_data.video_trim_end = *end;
                        }
                    }
                    ene::NodeResponse::User(EditorResponse::SetVideoTrimHere(node_id, is_end)) => {
                        let secs = match &self.video_session {
                            Some(sess) => self.video_frame as f32 / crate::video::fps_value(&sess.fps).max(1.0) as f32,
                            None => 0.0,
                        };
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            if *is_end {
                                node.user_data.video_trim_end = secs;
                            } else {
                                node.user_data.video_trim_start = secs;
                            }
                        }
                        self.status = format!("Trim {} set to {secs:.2}s.", if *is_end { "end" } else { "start" });
                    }
                    ene::NodeResponse::User(EditorResponse::SetMask(node_id, shape, v, invert)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            let d = &mut node.user_data;
                            d.mask_shape = *shape;
                            d.mask_cx = v[0];
                            d.mask_cy = v[1];
                            d.mask_w = v[2];
                            d.mask_h = v[3];
                            d.mask_angle = v[4];
                            d.mask_feather = v[5];
                            d.shape_invert = *invert;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPaint(node_id, brush, soft, invert, active, erase)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            let d = &mut node.user_data;
                            d.paint_brush = *brush;
                            d.paint_soft = *soft;
                            d.paint_invert = *invert;
                            d.paint_active = *active;
                            d.paint_erase = *erase;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::ClearPaint(node_id)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.paint_strokes.clear();
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetScript(node_id, r, g, b)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.script_r = r.clone();
                            node.user_data.script_g = g.clone();
                            node.user_data.script_b = b.clone();
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetLive(node_id, dev, w, h, fps)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            let d = &mut node.user_data;
                            d.live_device = dev.clone();
                            d.live_w = *w;
                            d.live_h = *h;
                            d.live_fps = *fps;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPaletteEditor(node_id, cols, locks, count, bits, live)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            let d = &mut node.user_data;
                            d.pal_colors = cols.clone();
                            d.pal_locks = locks.clone();
                            d.pal_count = *count;
                            d.pal_bits = *bits;
                            d.pal_live = *live;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::PaletteAction(node_id, action)) => {
                        self.palette_action(*node_id, *action);
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::RandomiseNode(node_id)) => {
                        self.randomise_node(*node_id);
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::ToggleCollapse(node_id)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.collapsed = !node.user_data.collapsed;
                        }
                    }
                    ene::NodeResponse::User(EditorResponse::SetRandLocks(node_id, locks)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.rand_locks = locks.clone();
                        }
                    }
                    ene::NodeResponse::User(EditorResponse::SetTemporalPattern(node_id, pat)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.temporal_pattern = *pat;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetFx(node_id, v, text)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.fx = *v;
                            node.user_data.fx_text = text.clone();
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetJitter(node_id, band, amount, flicker, hold, seed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            let d = &mut node.user_data;
                            d.jitter_band = *band;
                            d.jitter_amount = *amount;
                            d.jitter_flicker = *flicker;
                            d.jitter_hold = *hold;
                            d.jitter_seed = *seed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::LoadVideoFromNode(b)) => {
                        self.pending_video_dialog = Some(*b);
                    }
                    ene::NodeResponse::User(EditorResponse::RetryLive(node_id)) => {
                        if let Some(node) = self.state.graph.nodes.get(*node_id) {
                            let key = live_key(&node.user_data);
                            self.live.remove(&key);
                        }
                        self.live_devices = crate::video::list_capture_devices();
                    }
                    ene::NodeResponse::User(EditorResponse::RefreshDevices) => {
                        self.live_devices = crate::video::list_capture_devices();
                    }
                    ene::NodeResponse::User(EditorResponse::SetController(node_id, key)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.ctrl_key = key.clone();
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::LearnController(node_id)) => {
                        self.control.ensure_started();
                        self.learning = Some(*node_id);
                        self.learn_from_gen = self.control.generation();
                        self.status = "Learning: move a MIDI knob/fader or send an OSC message...".to_owned();
                    }
                    ene::NodeResponse::User(EditorResponse::SetAudioExport(node_id, on)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.audio_for_export = *on;
                        }
                    }
                    ene::NodeResponse::User(EditorResponse::SetKnob(node_id, idx, value)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.knob_index = *idx;
                            node.user_data.knob_value = *value;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetEmboss(node_id, strength, angle)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.sharpen_amount = *strength;
                            node.user_data.stripes_angle = *angle;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetDuotoneColors(node_id, shadow, highlight)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.duotone_shadow = *shadow;
                            node.user_data.duotone_highlight = *highlight;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetColorGrid(
                        node_id,
                        interval,
                        sample_radius,
                        brightness_mix,
                        opacity,
                    )) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.color_grid_interval = *interval;
                            node.user_data.sample_chunk_radius = *sample_radius;
                            node.user_data.color_grid_brightness_mix = *brightness_mix;
                            node.user_data.blend_mix = *opacity;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetMaskInvert(node_id, invert)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.mask_invert = *invert;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetMaskIsPattern(node_id, is_pattern)) => {
                        let new_type = if *is_pattern { EditorDataType::Pattern } else { EditorDataType::Image };
                        retype_input_port(&mut self.state.graph, *node_id, "mask", new_type);
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.map_is_pattern = *is_pattern;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetChannelShift(node_id, r, g, b)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.shift_r = *r;
                            node.user_data.shift_g = *g;
                            node.user_data.shift_b = *b;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPixelSort(node_id, low, high, vertical)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.pixel_sort_low = *low;
                            node.user_data.pixel_sort_high = *high;
                            node.user_data.pixel_sort_vertical = *vertical;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetBlockDisplace(node_id, size, offset, seed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.block_size = *size;
                            node.user_data.block_max_offset = *offset;
                            node.user_data.block_seed = *seed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetNoiseOverlay(node_id, amount, seed)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.noise_amount = *amount;
                            node.user_data.noise_seed = *seed;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetActiveOutput(node_id)) => {
                        self.active_output = Some(*node_id);
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetCompositeMode(node_id, mode)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.composite_mode = *mode;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetBlur(node_id, radius)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.blur_radius = *radius;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetSharpen(node_id, amount, radius)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.sharpen_amount = *amount;
                            node.user_data.blur_radius = *radius;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetBrightnessContrast(node_id, brightness, contrast)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.brightness = *brightness;
                            node.user_data.contrast = *contrast;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetGamma(node_id, gamma_value)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.gamma_value = *gamma_value;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetHsvAdjust(node_id, hue_shift, sat_mul, val_mul)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.hue_shift = *hue_shift;
                            node.user_data.sat_mul = *sat_mul;
                            node.user_data.val_mul = *val_mul;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetVignette(node_id, strength, radius)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.vignette_strength = *strength;
                            node.user_data.vignette_radius = *radius;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetFlipRotate(node_id, mode)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.flip_rotate_mode = *mode;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetCheckerboard(
                        node_id,
                        width,
                        height,
                        cell_size,
                        color_a,
                        color_b,
                    )) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.gen_width = *width;
                            node.user_data.gen_height = *height;
                            node.user_data.gen_cell_size = *cell_size;
                            node.user_data.gen_color_a = *color_a;
                            node.user_data.gen_color_b = *color_b;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetGradient(
                        node_id,
                        width,
                        height,
                        vertical,
                        color_a,
                        color_b,
                    )) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.gen_width = *width;
                            node.user_data.gen_height = *height;
                            node.user_data.gen_vertical = *vertical;
                            node.user_data.gen_color_a = *color_a;
                            node.user_data.gen_color_b = *color_b;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetBars(
                        node_id,
                        width,
                        height,
                        angle,
                        spacing,
                        thickness,
                        softness,
                        color_a,
                        color_b,
                    )) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.gen_width = *width;
                            node.user_data.gen_height = *height;
                            node.user_data.stripes_angle = *angle;
                            node.user_data.stripes_spacing = *spacing;
                            node.user_data.stripes_thickness = *thickness;
                            node.user_data.bars_softness = *softness;
                            node.user_data.gen_color_a = *color_a;
                            node.user_data.gen_color_b = *color_b;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetStripesPattern(
                        node_id,
                        size,
                        angle,
                        phase,
                        spacing,
                        thickness,
                        hard_edge,
                    )) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.bayer_size = *size;
                            node.user_data.stripes_angle = *angle;
                            node.user_data.stripes_phase = *phase;
                            node.user_data.stripes_spacing = *spacing;
                            node.user_data.stripes_thickness = *thickness;
                            node.user_data.stripes_hard_edge = *hard_edge;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPatternExpr(node_id, size, expression)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.bayer_size = *size;
                            node.user_data.expression = expression.clone();
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPatternAdjustments(
                        node_id,
                        invert,
                        binarize,
                        threshold,
                        contrast,
                    )) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.pattern_invert = *invert;
                            node.user_data.pattern_binarize = *binarize;
                            node.user_data.pattern_threshold = *threshold;
                            node.user_data.pattern_contrast = *contrast;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetWarp(node_id, amount, scale)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.warp_amount = *amount;
                            node.user_data.distort_scale = *scale;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetScanlines(node_id, spacing, thickness, strength, vertical)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.scanline_spacing = *spacing;
                            node.user_data.scanline_thickness = *thickness;
                            node.user_data.scanline_strength = *strength;
                            node.user_data.scanline_vertical = *vertical;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetPatternPreviewSize(node_id, width, height)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.gen_width = *width;
                            node.user_data.gen_height = *height;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetImageToPatternCells(node_id, cells_w, cells_h)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.pattern_cells_w = *cells_w;
                            node.user_data.pattern_cells_h = *cells_h;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::User(EditorResponse::SetNumberValue(node_id, value)) => {
                        if let Some(node) = self.state.graph.nodes.get_mut(*node_id) {
                            node.user_data.number_value = *value;
                        }
                        should_reevaluate = true;
                    }
                    ene::NodeResponse::CreatedNode(_)
                    | ene::NodeResponse::ConnectEventEnded { .. }
                    | ene::NodeResponse::DisconnectEvent { .. }
                    | ene::NodeResponse::DeleteNodeFull { .. } => {
                        should_reevaluate = true;
                    }
                    _ => {}
                }
            }

            if should_reevaluate {
                if self.preview_on_release && ctx.input(|i| i.pointer.any_down()) {
                    self.pending_reeval = true;
                } else {
                    self.reevaluate(ctx);
                }
            }
        });

        // Undo history: commit once an edit gesture has finished (no mouse
        // button held, no text field being typed in). A slow periodic
        // check also catches edits that arrive through other paths.
        let gesture_active = ctx.input(|i| i.pointer.any_down()) || ctx.egui_wants_keyboard_input();
        if !gesture_active
            && (self.history_dirty || self.history_last_check.elapsed() > std::time::Duration::from_millis(750))
        {
            self.commit_history();
        }
    }

    /// Phase 7: runs every decoded frame of `node_id`'s loaded GIF
    /// through the *current* graph (whatever `node_id`'s downstream
    /// nodes are wired to do), collects each frame's result, and
    /// re-encodes them as a new animated GIF with the original
    /// per-frame delays preserved. Temporarily swaps `node_id`'s
    /// `image` field frame-by-frame and calls the normal `reevaluate`
    /// each time -- simple and reuses already-working evaluation logic
    /// rather than a separate code path, at the cost of also re-
    /// uploading a preview texture on every frame during export (fine
    /// for the frame counts typical GIFs have; would be worth trimming
    /// if this ever needs to handle hundreds of frames).
    fn export_animated_gif(&mut self, ctx: &egui::Context, node_id: ene::NodeId) {
        let Some(node) = self.state.graph.nodes.get(node_id) else {
            return;
        };
        let Some(frames) = node.user_data.gif_frames.clone() else {
            self.status = "This Image Input has no loaded GIF frames -- load a .gif file first.".to_owned();
            return;
        };
        let original_image = node.user_data.image.clone();
        let original_index = node.user_data.gif_frame_index;

        let Some(save_path) = rfd::FileDialog::new()
            .add_filter("Animated GIF", &["gif"])
            .set_file_name("output.gif")
            .save_file()
        else {
            return;
        };

        let mut encoded: Vec<(Buffer, u16)> = Vec::with_capacity(frames.len());
        for (i, (frame_buf, delay)) in frames.iter().enumerate() {
            if let Some(node) = self.state.graph.nodes.get_mut(node_id) {
                node.user_data.image = Some(frame_buf.clone());
                node.user_data.gif_frame_index = i;
            }
            // Full resolution for export regardless of the preview's
            // downscale setting.
            self.reevaluate_scaled(ctx, 1);
            match &self.last_result {
                Some(buf) => encoded.push((Buffer::clone(buf), *delay)),
                None => {
                    self.status = format!(
                        "Export stopped: frame {} of {} didn't evaluate to an image -- check the graph \
                         for errors (e.g. a missing wire) and try again.",
                        i + 1,
                        frames.len()
                    );
                    if let Some(node) = self.state.graph.nodes.get_mut(node_id) {
                        node.user_data.image = original_image;
                        node.user_data.gif_frame_index = original_index;
                    }
                    self.reevaluate(ctx);
                    return;
                }
            }
        }

        if let Some(node) = self.state.graph.nodes.get_mut(node_id) {
            node.user_data.image = original_image;
            node.user_data.gif_frame_index = original_index;
        }
        self.reevaluate(ctx);

        match crate::gif_io::encode_animated_gif(&save_path, &encoded) {
            Ok(()) => {
                self.status = format!("Exported {} frames to {}", encoded.len(), save_path.display());
            }
            Err(e) => self.status = format!("Failed to write animated GIF: {e}"),
        }
    }

    /// Change fingerprint of one editor node: everything that determines
    /// its engine `NodeKind` -- saved parameters (via its `ProjectNode`),
    /// input wiring, runtime sources (images, video frames, feedback
    /// trail, LUT/audio tables) and, for time-driven nodes, the timeline
    /// position. Same fingerprint => the engine keeps that node's cache.
    fn node_fingerprint(&self, editor_id: ene::NodeId, id_map: &HashMap<ene::NodeId, dgraph::NodeId>) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let node = &self.state.graph.nodes[editor_id];
        let data = &node.user_data;
        let mut pn = self.project_node_of(0, editor_id);
        // Canvas position and identity never affect evaluation.
        pn.x = 0.0;
        pn.y = 0.0;
        pn.uid = 0;
        serde_json::to_string(&pn).unwrap_or_default().hash(&mut h);
        let (ins, _) = data.template.ports();
        for &port in ins.iter().chain(data.template.modulation_ports().iter()) {
            format!("{:?}", resolve_input(&self.state.graph, node, port, id_map)).hash(&mut h);
        }
        if data.template.has_effect_mask() {
            format!("{:?}", resolve_input(&self.state.graph, node, EFFECT_MASK_PORT, id_map)).hash(&mut h);
        }
        hash_buffer_sig(data.image.as_ref(), &mut h);
        hash_buffer_sig(data.feedback_prev.as_deref(), &mut h);
        if data.template.mosh_variant().is_some() {
            hash_buffer_sig(data.mosh_held.as_ref(), &mut h);
            hash_buffer_sig(data.mosh_prev.as_ref(), &mut h);
            hash_buffer_sig(data.mosh_pair.as_ref().map(|p| &p.0), &mut h);
            self.timeline_frame().hash(&mut h);
        }
        if data.template == EditorNodeTemplate::ImageStats || data.template.fx_kind().is_some_and(|k| k.needs_prev_input()) {
            hash_buffer_sig(data.mosh_prev.as_ref(), &mut h);
        }
        if matches!(data.template, EditorNodeTemplate::AudioReactive | EditorNodeTemplate::BeatPulse) {
            self.soundtrack.as_ref().map(|(_, e)| std::sync::Arc::as_ptr(e) as usize).hash(&mut h);
        }
        if matches!(data.template, EditorNodeTemplate::GroupInputA | EditorNodeTemplate::GroupInputB) {
            let i = if data.template == EditorNodeTemplate::GroupInputA { 0 } else { 1 };
            hash_buffer_sig(self.group_input_images[i].as_ref().map(|(b, _)| b), &mut h);
        }
        if data.template == EditorNodeTemplate::TimeDisplace {
            data.slit_history.len().hash(&mut h);
            data.slit_history.first().map(|a| std::sync::Arc::as_ptr(a) as usize).hash(&mut h);
        }
        if matches!(data.template, EditorNodeTemplate::Lfo | EditorNodeTemplate::BeatPulse | EditorNodeTemplate::Vhs) {
            self.current_time.to_bits().hash(&mut h);
            self.timeline_frame().hash(&mut h);
            self.timeline_override_secs.map(f32::to_bits).hash(&mut h);
            self.video_session.as_ref().map(|v| (v.frames.len(), v.fps.clone())).hash(&mut h);
            self.anim_frames.hash(&mut h);
            self.anim_fps.to_bits().hash(&mut h);
        }
        data.gif_frame_index.hash(&mut h);
        data.lut.as_ref().map(|a| std::sync::Arc::as_ptr(a) as usize).hash(&mut h);
        data.audio_env.as_ref().map(|a| std::sync::Arc::as_ptr(a) as usize).hash(&mut h);
        match data.template {
            EditorNodeTemplate::VideoFrameIn => hash_buffer_sig(self.video_current_frame.as_ref(), &mut h),
            EditorNodeTemplate::VideoFramePicker => format!("{:?}", self.picker_frame_path(data)).hash(&mut h),
            EditorNodeTemplate::LiveInput => self.live.get(&live_key(data)).map(|c| c.generation()).hash(&mut h),
            EditorNodeTemplate::Controller => self.control.value(&data.ctrl_key).to_bits().hash(&mut h),
            EditorNodeTemplate::PixelScript => self.current_time.to_bits().hash(&mut h),
            EditorNodeTemplate::ScanJitter => self.timeline_frame().hash(&mut h),
            t if t.fx_kind().is_some_and(|k| k.animated()) => {
                self.current_time.to_bits().hash(&mut h);
                self.timeline_frame().hash(&mut h);
            }
            EditorNodeTemplate::LineContour if data.line_noise_amount != 0.0 => {
                self.current_time.to_bits().hash(&mut h);
                self.timeline_frame().hash(&mut h);
            }
            EditorNodeTemplate::PaintMask => self.primary_source_size().hash(&mut h),
            EditorNodeTemplate::VideoFrameInB => hash_buffer_sig(self.video_current_frame_b.as_ref(), &mut h),
            EditorNodeTemplate::Curve
            | EditorNodeTemplate::TemporalNoise
            | EditorNodeTemplate::Noise
            | EditorNodeTemplate::AudioReactive => {
                self.current_time.to_bits().hash(&mut h);
                self.timeline_override_secs.map(f32::to_bits).hash(&mut h);
                self.video_session.as_ref().map(|v| (v.frames.len(), v.fps.clone())).hash(&mut h);
            }
            _ => {}
        }
        h.finish()
    }

    pub fn reevaluate(&mut self, ctx: &egui::Context) {
        if self.preview_paused && !self.headless && !self.in_play_advance {
            self.pending_reeval = true;
            return;
        }
        if !self.in_play_advance && !self.play_cache.is_empty() {
            self.play_cache.clear();
        }
        self.reevaluate_scaled(ctx, self.preview_downscale);
        // Auto preview resolution: nudge `preview_downscale` toward a
        // target eval time so interaction stays responsive. One step per
        // eval, on a 1/2/4/8 ladder, with hysteresis so it doesn't
        // oscillate. The new value takes effect on the next re-eval (an
        // edit), so this doesn't loop on its own.
        if self.auto_preview && self.last_eval_ms > 0.0 {
            const LADDER: [u32; 4] = [1, 2, 4, 8];
            let idx = LADDER.iter().position(|&d| d == self.preview_downscale).unwrap_or(0);
            let new_idx = if self.last_eval_ms > 45.0 && idx + 1 < LADDER.len() {
                idx + 1 // too slow -> coarser
            } else if self.last_eval_ms < 8.0 && idx > 0 && !self.playing {
                // Going one step finer costs ~4x, so only do it when that
                // would still fit the budget (otherwise it flip-flops every
                // frame), and never mid-playback.
                idx - 1 // plenty of headroom -> finer
            } else {
                idx
            };
            self.preview_downscale = LADDER[new_idx];
        }
    }

    /// Build the engine `NodeKind` for one editor node of `graph` (the
    /// main graph, or a Group's sub-graph with `gctx` describing the
    /// group's inputs and knobs).
    fn build_kind(
        &self,
        graph: &ene::Graph<EditorNodeData, EditorDataType, EditorValueType>,
        node: &ene::Node<EditorNodeData>,
        id_map: &HashMap<ene::NodeId, dgraph::NodeId>,
        downscale: u32,
        gctx: Option<&GroupCtx>,
    ) -> dgraph::NodeKind {
        self.build_kind_with(graph, node, &node.user_data, id_map, downscale, gctx)
    }

    /// `build_kind` with explicit node data (parameter drivers pass a
    /// modified copy).
    fn build_kind_with(
        &self,
        graph: &ene::Graph<EditorNodeData, EditorDataType, EditorValueType>,
        node: &ene::Node<EditorNodeData>,
        data: &EditorNodeData,
        id_map: &HashMap<ene::NodeId, dgraph::NodeId>,
        downscale: u32,
        gctx: Option<&GroupCtx>,
    ) -> dgraph::NodeKind {
        // Preview runs on a downscaled source: shrink pixel-sized settings
        // by the same factor so the look (line spacing, dot size, glow
        // radius...) matches full resolution instead of jumping when the
        // preview resolution changes.
        let scaled_copy;
        // Proxy video: the working frames are already 1/proxy size, so
        // pixel settings shrink by that too (not while rendering, which
        // uses the original frames).
        let proxy = if self.render_job.is_none() && self.video_session.is_some() { self.video_proxy.max(1) } else { 1 };
        let pscale = downscale.max(1) * proxy;
        let data = if pscale > 1 && scales_with_resolution(data.template) {
            scaled_copy = scale_pixel_params(data, pscale);
            &scaled_copy
        } else {
            data
        };
        if data.bypassed && data.template.is_bypassable() {
                dgraph::NodeKind::Bypass {
                    input: resolve_input(graph, node, data.template.primary_input_port(), id_map),
                }
            } else {
            match data.template {
                EditorNodeTemplate::ImageInput => {
                    // Preview-speed downscale (16e): shrink the source
                    // before the graph runs, so an interactive re-eval
                    // touches far fewer pixels. `downscale == 1` (exports,
                    // one-shot applies) leaves it full resolution.
                    dgraph::NodeKind::ImageInput { image: scaled_source(data.image.as_ref(), downscale) }
                }
                EditorNodeTemplate::LineTaper
                | EditorNodeTemplate::ParticleScatter
                | EditorNodeTemplate::EdgeTraceLines
                | EditorNodeTemplate::ChromaticLineSplit
                | EditorNodeTemplate::Afterglow
                | EditorNodeTemplate::DepthFromImage
                | EditorNodeTemplate::SubjectIsolation
                | EditorNodeTemplate::GlowStreaks
                | EditorNodeTemplate::TextOverlay
                | EditorNodeTemplate::HalftoneLines
            | EditorNodeTemplate::DitherLab
            | EditorNodeTemplate::ReactionDiffusion
            | EditorNodeTemplate::CellularAutomata
            | EditorNodeTemplate::ParticleFlow
            | EditorNodeTemplate::CoherentDiffusion
            | EditorNodeTemplate::KeyMask
            | EditorNodeTemplate::LumaMask
            | EditorNodeTemplate::ChromaSubsample
            | EditorNodeTemplate::DctCrush
            | EditorNodeTemplate::WaveletCrush
            | EditorNodeTemplate::StreamDamage
            | EditorNodeTemplate::BitRot
            | EditorNodeTemplate::Interlace
            | EditorNodeTemplate::Aliasing
            | EditorNodeTemplate::CodecRoundtrip
            | EditorNodeTemplate::Stipple
            | EditorNodeTemplate::DepthFromMotion
            | EditorNodeTemplate::CustomKernel
            | EditorNodeTemplate::ThresholdMap
            | EditorNodeTemplate::Shader
            | EditorNodeTemplate::ScopeLines => {
                    let kind = data.template.fx_kind().unwrap_or(dither_core::dither::fx::FxKind::LineTaper);
                    let needs_src = kind.needs_prev_input();
                    dgraph::NodeKind::Fx {
                        input: resolve_input(graph, node, "image", id_map),
                        guide: resolve_input(graph, node, "guide", id_map),
                        extra: [None, None],
                        kind,
                        params: data.fx,
                        text: data.fx_text.clone(),
                        time: self.timeline_seconds(Some(self.anim_frames as f32 / self.anim_fps.max(1.0))),
                        prev: data.feedback_prev.clone(),
                        prev_src: if needs_src { data.mosh_prev.clone().map(std::sync::Arc::new) } else { None },
                        capture: if needs_src { Some(data.mosh_capture.clone()) } else { None },
                    }
                }
                EditorNodeTemplate::MaskMerge => dgraph::NodeKind::Fx {
                    input: resolve_input(graph, node, "inside", id_map),
                    guide: resolve_input(graph, node, "outside", id_map),
                    extra: [resolve_input(graph, node, "mask", id_map), resolve_input(graph, node, "source", id_map)],
                    kind: dither_core::dither::fx::FxKind::MaskMerge,
                    params: data.fx,
                    text: String::new(),
                    time: 0.0,
                    prev: None,
                    prev_src: None,
                    capture: None,
                },
                EditorNodeTemplate::MaskMath => dgraph::NodeKind::Fx {
                    input: resolve_input(graph, node, "a", id_map),
                    guide: resolve_input(graph, node, "b", id_map),
                    extra: [None, None],
                    kind: dither_core::dither::fx::FxKind::MaskMath,
                    params: data.fx,
                    text: String::new(),
                    time: 0.0,
                    prev: None,
                    prev_src: None,
                    capture: None,
                },
                EditorNodeTemplate::PaletteEditor => dgraph::NodeKind::PaletteEdit {
                    input: resolve_input(graph, node, "image", id_map),
                    colors: data.pal_colors.clone(),
                    locks: data.pal_locks.clone(),
                    count: data.pal_count,
                    bits: data.pal_bits,
                    live: data.pal_live,
                },
                EditorNodeTemplate::ScanJitter => dgraph::NodeKind::ScanJitter {
                    input: resolve_input(graph, node, "image", id_map),
                    band: data.jitter_band,
                    amount: data.jitter_amount,
                    flicker: data.jitter_flicker,
                    frame: self.timeline_frame() / data.jitter_hold.max(1),
                    seed: data.jitter_seed,
                },
                EditorNodeTemplate::ShapeMask => dgraph::NodeKind::ShapeMask {
                    input: resolve_input(graph, node, "size", id_map),
                    width: (data.gen_width / downscale.max(1)).max(1),
                    height: (data.gen_height / downscale.max(1)).max(1),
                    shape: data.mask_shape,
                    cx: data.mask_cx,
                    cy: data.mask_cy,
                    w: data.mask_w,
                    h: data.mask_h,
                    angle_deg: data.mask_angle,
                    feather: data.mask_feather,
                    invert: data.shape_invert,
                },
                EditorNodeTemplate::PaintMask => {
                    // Painted at the size of the 'size' input (resolved by a
                    // downstream fit) or the primary source.
                    let (w, h) = self
                        .primary_source_size()
                        .map(|(w, h)| ((w / downscale.max(1)).max(1), (h / downscale.max(1)).max(1)))
                        .unwrap_or((512, 512));
                    dgraph::NodeKind::ImageInput {
                        image: std::sync::Arc::new(dither_core::dither::crossmod::paint_mask(
                            w,
                            h,
                            &data.paint_strokes,
                            data.paint_soft,
                            data.paint_invert,
                        )),
                    }
                }
                EditorNodeTemplate::PixelScript => dgraph::NodeKind::PixelScript {
                    input: resolve_input(graph, node, "image", id_map),
                    r: data.script_r.clone(),
                    g: data.script_g.clone(),
                    b: data.script_b.clone(),
                    time: self.current_time,
                    sound: self.sound_now(),
                },
                EditorNodeTemplate::LiveInput => {
                    let frame = self.live.get(&live_key(data)).and_then(|c| c.latest());
                    dgraph::NodeKind::ImageInput { image: scaled_shared(frame, downscale) }
                }
                EditorNodeTemplate::Controller => {
                    let v = self.control.value(&data.ctrl_key).clamp(0.0, 1.0);
                    dgraph::NodeKind::Curve { points: vec![(0.0, v), (1.0, v)], time: 0.0 }
                }
                EditorNodeTemplate::VideoFramePicker => {
                    let src = self.picker_frame_path(data).and_then(|p| self.load_cached_frame(&p));
                    dgraph::NodeKind::ImageInput { image: scaled_shared(src, downscale) }
                }
                EditorNodeTemplate::VideoFrameIn => {
                    // Fed by the current video frame (scrubbed while
                    // editing, advanced per-frame during render), not a
                    // per-node image. Same preview downscale as ImageInput.
                    dgraph::NodeKind::ImageInput { image: scaled_source(self.video_current_frame.as_ref(), downscale) }
                }
                EditorNodeTemplate::VideoFrameInB => {
                    dgraph::NodeKind::ImageInput { image: scaled_source(self.video_current_frame_b.as_ref(), downscale) }
                }
                EditorNodeTemplate::VideoFrameOut => dgraph::NodeKind::ImageOutput {
                    input: resolve_input(graph, node, "image", id_map),
                },
                EditorNodeTemplate::Curve => dgraph::NodeKind::Curve {
                    points: data.curve_points.clone(),
                    time: self.current_time,
                },
                EditorNodeTemplate::ContourLines => dgraph::NodeKind::ContourLines {
                    input: resolve_input(graph, node, "image", id_map),
                    bands: data.contour_bands,
                    thickness: data.contour_thickness,
                    invert: data.contour_invert,
                },
                EditorNodeTemplate::Halftone => dgraph::NodeKind::Halftone {
                    input: resolve_input(graph, node, "image", id_map),
                    cell: data.halftone_cell,
                    angle_deg: data.halftone_angle,
                    shape: data.halftone_shape,
                    invert: data.halftone_invert,
                },
                EditorNodeTemplate::ChromaticAberration => dgraph::NodeKind::ChromaticAberration {
                    input: resolve_input(graph, node, "image", id_map),
                    amount: data.chroma_amount,
                },
                EditorNodeTemplate::Bloom => dgraph::NodeKind::Bloom {
                    input: resolve_input(graph, node, "image", id_map),
                    threshold: data.bloom_threshold,
                    radius: data.blur_radius,
                    intensity: data.bloom_intensity,
                },
                EditorNodeTemplate::ExtractChannel => dgraph::NodeKind::ExtractChannel {
                    input: resolve_input(graph, node, "image", id_map),
                    kind: data.channel_kind,
                },
                EditorNodeTemplate::CombineChannels => dgraph::NodeKind::CombineChannels {
                    a: resolve_input(graph, node, "a", id_map),
                    b: resolve_input(graph, node, "b", id_map),
                    c: resolve_input(graph, node, "c", id_map),
                    mode: data.join_mode,
                },
                EditorNodeTemplate::BuiltinPalette => dgraph::NodeKind::BuiltinPalette {
                    preset: data.palette_preset,
                },
                EditorNodeTemplate::CmykHalftone => dgraph::NodeKind::CmykHalftone {
                    input: resolve_input(graph, node, "image", id_map),
                    cell: data.cmyk_cell,
                    misreg: [data.xp[0], data.xp[1], data.xp[2]],
                },
                EditorNodeTemplate::RiemersmaDither => dgraph::NodeKind::RiemersmaDither {
                    input: resolve_input(graph, node, "image", id_map),
                },
                EditorNodeTemplate::FlowField => dgraph::NodeKind::FlowField {
                    input: resolve_input(graph, node, "image", id_map),
                    spacing: data.flow_spacing,
                    length: data.flow_length,
                    invert: data.flow_invert,
                },
                EditorNodeTemplate::AsciiDither => dgraph::NodeKind::AsciiDither {
                    input: resolve_input(graph, node, "image", id_map),
                    cell: data.ascii_cell,
                    invert: data.ascii_invert,
                    chars: data.ascii_chars.clone(),
                    colour: data.xp[0] > 0.5,
                },
                EditorNodeTemplate::GradientMap => dgraph::NodeKind::GradientMap {
                    input: resolve_input(graph, node, "image", id_map),
                    palette_input: resolve_input(graph, node, "palette", id_map),
                },
                EditorNodeTemplate::JpegGlitch => dgraph::NodeKind::JpegGlitch {
                    input: resolve_input(graph, node, "image", id_map),
                    quality: data.jpeg_quality,
                    block_shift: data.jpeg_block_shift,
                    corruption: data.jpeg_corruption,
                    seed: data.jpeg_seed,
                },
                EditorNodeTemplate::LineContour => dgraph::NodeKind::LineContour {
                    input: resolve_input(graph, node, "image", id_map),
                    modulation: resolve_input(graph, node, "modulation", id_map),
                    spacing: data.line_spacing,
                    thickness: data.line_thickness,
                    amount: data.line_amount,
                    vertical: data.line_vertical,
                    invert: data.line_invert,
                    dot_spacing: data.line_dot_spacing,
                    noise: dither_core::dither::effects::LineNoise {
                        amount: data.line_noise_amount,
                        length: data.line_noise_length,
                        speed: data.line_noise_speed,
                        spike: data.line_noise_spike,
                        time: self.timeline_seconds(Some(self.anim_frames as f32 / self.anim_fps.max(1.0))),
                        seed: data.line_noise_seed,
                    },
                },
                EditorNodeTemplate::Grayscale => dgraph::NodeKind::Grayscale {
                    input: resolve_input(graph, node, "image", id_map),
                },
                EditorNodeTemplate::BayerPattern => dgraph::NodeKind::BayerPattern {
                    size: data.bayer_size,
                    invert: data.pattern_invert,
                    binarize: data.pattern_binarize,
                    threshold: data.pattern_threshold,
                    contrast: data.pattern_contrast,
                },
                EditorNodeTemplate::OrderedDither => dgraph::NodeKind::OrderedDither {
                    input: resolve_input(graph, node, "image", id_map),
                    pattern: resolve_input(graph, node, "pattern", id_map),
                },
                EditorNodeTemplate::ErrorDiffusion => dgraph::NodeKind::ErrorDiffusion {
                    input: resolve_input(graph, node, "image", id_map),
                    kernel: data.kernel_choice.kernel(),
                    serpentine: data.error_serpentine,
                    space: data.xp[0].round() as u8,
                },
                EditorNodeTemplate::RandomThreshold => dgraph::NodeKind::RandomThreshold {
                    input: resolve_input(graph, node, "image", id_map),
                },
                EditorNodeTemplate::ModulatedDiffuse => dgraph::NodeKind::ModulatedDiffuse {
                    input: resolve_input(graph, node, "image", id_map),
                    line_scale: data.line_scale,
                    warp_scale: data.warp_scale,
                    mod_line: resolve_input(graph, node, "mod_line", id_map),
                    mod_warp: resolve_input(graph, node, "mod_warp", id_map),
                },
                EditorNodeTemplate::Invert => dgraph::NodeKind::Invert {
                    input: resolve_input(graph, node, "image", id_map),
                },
                EditorNodeTemplate::Downscale => dgraph::NodeKind::Downscale {
                    input: resolve_input(graph, node, "image", id_map),
                    factor: data.downscale_factor,
                    mod_factor: resolve_input(graph, node, "mod_factor", id_map),
                },
                EditorNodeTemplate::UpscaleNearest => dgraph::NodeKind::UpscaleNearest {
                    input: resolve_input(graph, node, "image", id_map),
                    factor: data.upscale_factor,
                    mod_factor: resolve_input(graph, node, "mod_factor", id_map),
                },
                EditorNodeTemplate::Blend => dgraph::NodeKind::Blend {
                    a: resolve_input(graph, node, "a", id_map),
                    b: resolve_input(graph, node, "b", id_map),
                    mix_input: resolve_input(graph, node, "mix_input", id_map),
                    mix: data.blend_mix,
                },
                EditorNodeTemplate::Quantize => dgraph::NodeKind::Quantize {
                    input: resolve_input(graph, node, "image", id_map),
                    levels: data.quantize_levels,
                    kernel: data.kernel_choice.kernel(),
                    mod_levels: resolve_input(graph, node, "mod_levels", id_map),
                },
                EditorNodeTemplate::ColorDither => dgraph::NodeKind::ColorDither {
                    input: resolve_input(graph, node, "image", id_map),
                    levels: data.quantize_levels,
                    kernel: data.kernel_choice.kernel(),
                },
                EditorNodeTemplate::ClusteredDotPattern => dgraph::NodeKind::ClusteredDotPattern {
                    size: data.bayer_size,
                    invert: data.pattern_invert,
                    binarize: data.pattern_binarize,
                    threshold: data.pattern_threshold,
                    contrast: data.pattern_contrast,
                },
                EditorNodeTemplate::MathExpr => dgraph::NodeKind::MathExpr {
                    input: resolve_input(graph, node, "image", id_map),
                    expression: data.expression.clone(),
                },
                EditorNodeTemplate::SolidColor => dgraph::NodeKind::SolidColor { color: data.solid_color },
                EditorNodeTemplate::SampleColor => dgraph::NodeKind::SampleColor {
                    input: resolve_input(graph, node, "image", id_map),
                    point: if data.sample_use_point {
                        Some((data.sample_x, data.sample_y))
                    } else {
                        None
                    },
                    chunk_radius: data.sample_chunk_radius,
                },
                EditorNodeTemplate::Duotone => dgraph::NodeKind::Duotone {
                    input: resolve_input(graph, node, "image", id_map),
                    shadow_input: resolve_input(graph, node, "shadow", id_map),
                    highlight_input: resolve_input(graph, node, "highlight", id_map),
                    shadow_default: data.duotone_shadow,
                    highlight_default: data.duotone_highlight,
                },
                EditorNodeTemplate::ColorGrid => dgraph::NodeKind::ColorGrid {
                    input: resolve_input(graph, node, "image", id_map),
                    interval: data.color_grid_interval,
                    sample_radius: data.sample_chunk_radius,
                    brightness_mix: data.color_grid_brightness_mix,
                    opacity: data.blend_mix,
                    mod_mix: resolve_input(graph, node, "mod_mix", id_map),
                    mod_opacity: resolve_input(graph, node, "mod_opacity", id_map),
                },
                EditorNodeTemplate::Mask => dgraph::NodeKind::Mask {
                    a: resolve_input(graph, node, "a", id_map),
                    b: resolve_input(graph, node, "b", id_map),
                    mask: resolve_input(graph, node, "mask", id_map),
                    invert: data.mask_invert,
                },
                EditorNodeTemplate::ChannelShift => dgraph::NodeKind::ChannelShift {
                    input: resolve_input(graph, node, "image", id_map),
                    shift_r: data.shift_r,
                    shift_g: data.shift_g,
                    shift_b: data.shift_b,
                },
                EditorNodeTemplate::PixelSort => dgraph::NodeKind::PixelSort {
                    input: resolve_input(graph, node, "image", id_map),
                    threshold_low: data.pixel_sort_low,
                    threshold_high: data.pixel_sort_high,
                    vertical: data.pixel_sort_vertical,
                },
                EditorNodeTemplate::BlockDisplace => dgraph::NodeKind::BlockDisplace {
                    input: resolve_input(graph, node, "image", id_map),
                    block_size: data.block_size,
                    max_offset: data.block_max_offset,
                    seed: data.block_seed,
                    mod_offset: resolve_input(graph, node, "mod_offset", id_map),
                },
                EditorNodeTemplate::NoiseOverlay => dgraph::NodeKind::NoiseOverlay {
                    input: resolve_input(graph, node, "image", id_map),
                    amount: data.noise_amount,
                    seed: data.noise_seed,
                    modulation: resolve_input(graph, node, "modulation", id_map),
                },
                EditorNodeTemplate::ImageOutput => dgraph::NodeKind::ImageOutput {
                    input: resolve_input(graph, node, "image", id_map),
                },
                EditorNodeTemplate::Split => dgraph::NodeKind::Split {
                    input: resolve_input(graph, node, "image", id_map),
                },
                EditorNodeTemplate::Composite => dgraph::NodeKind::Composite {
                    a: resolve_input(graph, node, "a", id_map),
                    b: resolve_input(graph, node, "b", id_map),
                    mode: data.composite_mode,
                },
                EditorNodeTemplate::Blur => dgraph::NodeKind::Blur {
                    input: resolve_input(graph, node, "image", id_map),
                    radius: data.blur_radius,
                    mod_radius: resolve_input(graph, node, "mod_radius", id_map),
                },
                EditorNodeTemplate::Sharpen => dgraph::NodeKind::Sharpen {
                    input: resolve_input(graph, node, "image", id_map),
                    amount: data.sharpen_amount,
                    radius: data.blur_radius,
                    mod_amount: resolve_input(graph, node, "mod_amount", id_map),
                },
                EditorNodeTemplate::EdgeDetect => dgraph::NodeKind::EdgeDetect {
                    input: resolve_input(graph, node, "image", id_map),
                },
                EditorNodeTemplate::BrightnessContrast => dgraph::NodeKind::BrightnessContrast {
                    input: resolve_input(graph, node, "image", id_map),
                    brightness: data.brightness,
                    contrast: data.contrast,
                    mod_brightness: resolve_input(graph, node, "mod_brightness", id_map),
                    mod_contrast: resolve_input(graph, node, "mod_contrast", id_map),
                },
                EditorNodeTemplate::Gamma => dgraph::NodeKind::Gamma {
                    input: resolve_input(graph, node, "image", id_map),
                    gamma: data.gamma_value,
                    modulation: resolve_input(graph, node, "modulation", id_map),
                },
                EditorNodeTemplate::HsvAdjust => dgraph::NodeKind::HsvAdjust {
                    input: resolve_input(graph, node, "image", id_map),
                    hue_shift: data.hue_shift,
                    sat_mul: data.sat_mul,
                    val_mul: data.val_mul,
                    mod_hue: resolve_input(graph, node, "mod_hue", id_map),
                    mod_sat: resolve_input(graph, node, "mod_sat", id_map),
                    mod_val: resolve_input(graph, node, "mod_val", id_map),
                },
                EditorNodeTemplate::Vignette => dgraph::NodeKind::Vignette {
                    input: resolve_input(graph, node, "image", id_map),
                    strength_input: resolve_input(graph, node, "strength_input", id_map),
                    strength: data.vignette_strength,
                    radius: data.vignette_radius,
                },
                EditorNodeTemplate::FlipRotate => dgraph::NodeKind::FlipRotate {
                    input: resolve_input(graph, node, "image", id_map),
                    mode: data.flip_rotate_mode,
                },
                EditorNodeTemplate::Checkerboard => dgraph::NodeKind::Checkerboard {
                    width: data.gen_width,
                    height: data.gen_height,
                    cell_size: data.gen_cell_size,
                    color_a: data.gen_color_a,
                    color_b: data.gen_color_b,
                },
                EditorNodeTemplate::Gradient => dgraph::NodeKind::Gradient {
                    width: data.gen_width,
                    height: data.gen_height,
                    vertical: data.gen_vertical,
                    color_a: data.gen_color_a,
                    color_b: data.gen_color_b,
                },
                EditorNodeTemplate::Bars => dgraph::NodeKind::Bars {
                    width: data.gen_width,
                    height: data.gen_height,
                    angle_deg: data.stripes_angle,
                    spacing: data.stripes_spacing,
                    thickness: data.stripes_thickness,
                    softness: data.bars_softness,
                    color_a: data.gen_color_a,
                    color_b: data.gen_color_b,
                },
                EditorNodeTemplate::StripesPattern => dgraph::NodeKind::StripesPattern {
                    size: data.bayer_size,
                    angle_deg: data.stripes_angle,
                    phase: data.stripes_phase,
                    spacing: data.stripes_spacing,
                    thickness: data.stripes_thickness,
                    hard_edge: data.stripes_hard_edge,
                    invert: data.pattern_invert,
                    binarize: data.pattern_binarize,
                    threshold: data.pattern_threshold,
                    contrast: data.pattern_contrast,
                },
                EditorNodeTemplate::PatternExpr => dgraph::NodeKind::PatternExpr {
                    size: data.bayer_size,
                    expression: data.expression.clone(),
                    invert: data.pattern_invert,
                    binarize: data.pattern_binarize,
                    threshold: data.pattern_threshold,
                    contrast: data.pattern_contrast,
                },
                EditorNodeTemplate::PatternWarp => dgraph::NodeKind::PatternWarp {
                    input: resolve_input(graph, node, "pattern", id_map),
                    amount: data.warp_amount,
                    scale: data.distort_scale,
                },
                EditorNodeTemplate::DomainWarp => dgraph::NodeKind::DomainWarp {
                    input: resolve_input(graph, node, "image", id_map),
                    amount: data.warp_amount,
                    scale: data.distort_scale,
                    mod_amount: resolve_input(graph, node, "mod_amount", id_map),
                },
                EditorNodeTemplate::Scanlines => dgraph::NodeKind::Scanlines {
                    input: resolve_input(graph, node, "image", id_map),
                    spacing: data.scanline_spacing,
                    thickness: data.scanline_thickness,
                    strength: data.scanline_strength,
                    vertical: data.scanline_vertical,
                    mod_strength: resolve_input(graph, node, "mod_strength", id_map),
                },
                EditorNodeTemplate::DisplaceImage => dgraph::NodeKind::DisplaceImage {
                    input: resolve_input(graph, node, "image", id_map),
                    map: resolve_input(graph, node, "map", id_map),
                    x_strength: data.displace_x_strength,
                    y_strength: data.displace_y_strength,
                    mod_strength: resolve_input(graph, node, "mod_strength", id_map),
                },
                EditorNodeTemplate::DisplacePattern => dgraph::NodeKind::DisplacePattern {
                    input: resolve_input(graph, node, "pattern", id_map),
                    map: resolve_input(graph, node, "map", id_map),
                    amount: data.displace_amount,
                },
                EditorNodeTemplate::Convert => dgraph::NodeKind::Convert {
                    input: resolve_input(graph, node, "input", id_map),
                    to: match data.convert_to {
                        EditorDataType::Image => dgraph::ConvertKind::Image,
                        EditorDataType::Pattern => dgraph::ConvertKind::Pattern,
                        EditorDataType::Color => dgraph::ConvertKind::Color,
                        EditorDataType::Scalar => dgraph::ConvertKind::Scalar,
                        EditorDataType::Palette => dgraph::ConvertKind::Palette,
                        EditorDataType::Modulation => dgraph::ConvertKind::Modulation,
                        EditorDataType::Mask => dgraph::ConvertKind::Image,
                    },
                    cells_w: data.pattern_cells_w,
                    cells_h: data.pattern_cells_h,
                    render_width: data.gen_width,
                    render_height: data.gen_height,
                    palette_size: data.palette_size,
                },
                EditorNodeTemplate::PaletteExtract => dgraph::NodeKind::PaletteExtract {
                    input: resolve_input(graph, node, "image", id_map),
                    colors: data.palette_size,
                    clip: if data.xp[0] > 0.5 { self.clip_montage() } else { None },
                },
                EditorNodeTemplate::PaletteFromRegion => dgraph::NodeKind::PaletteFromRegion {
                    input: resolve_input(graph, node, "image", id_map),
                    x: data.sample_x,
                    y: data.sample_y,
                    radius: data.sample_chunk_radius,
                    colors: data.palette_size,
                },
                EditorNodeTemplate::PaletteQuantize => dgraph::NodeKind::PaletteQuantize {
                    input: resolve_input(graph, node, "image", id_map),
                    palette_input: resolve_input(graph, node, "palette", id_map),
                },
                EditorNodeTemplate::PaletteDither => dgraph::NodeKind::PaletteDither {
                    input: resolve_input(graph, node, "image", id_map),
                    palette_input: resolve_input(graph, node, "palette", id_map),
                    matrix_size: data.bayer_size,
                },
                EditorNodeTemplate::BlueNoisePattern => dgraph::NodeKind::BlueNoisePattern {
                    size: data.bayer_size,
                    seed: data.block_seed,
                    invert: data.pattern_invert,
                    binarize: data.pattern_binarize,
                    threshold: data.pattern_threshold,
                    contrast: data.pattern_contrast,
                },
                EditorNodeTemplate::HueRotate => dgraph::NodeKind::HueRotate {
                    input: resolve_input(graph, node, "image", id_map),
                    degrees: data.hue_shift,
                    modulation: resolve_input(graph, node, "modulation", id_map),
                },
                EditorNodeTemplate::ColorBalance => dgraph::NodeKind::ColorBalance {
                    input: resolve_input(graph, node, "image", id_map),
                    shadows: data.cb_shadows,
                    midtones: data.cb_midtones,
                    highlights: data.cb_highlights,
                    mod_shadows: resolve_input(graph, node, "mod_shadows", id_map),
                    mod_midtones: resolve_input(graph, node, "mod_midtones", id_map),
                    mod_highlights: resolve_input(graph, node, "mod_highlights", id_map),
                },
                EditorNodeTemplate::Mosaic => dgraph::NodeKind::Mosaic {
                    input: resolve_input(graph, node, "image", id_map),
                    cell_size: data.gen_cell_size,
                    mod_cell: resolve_input(graph, node, "mod_cell", id_map),
                },
                EditorNodeTemplate::Kuwahara => dgraph::NodeKind::Kuwahara {
                    input: resolve_input(graph, node, "image", id_map),
                    radius: data.blur_radius,
                    mod_radius: resolve_input(graph, node, "mod_radius", id_map),
                    sectors8: data.xp[0] > 0.5,
                },
                EditorNodeTemplate::PinchBulge => dgraph::NodeKind::PinchBulge {
                    input: resolve_input(graph, node, "image", id_map),
                    modulation: resolve_input(graph, node, "modulation", id_map),
                    strength: data.warp_amount,
                    radius: data.vignette_radius,
                    center_x: data.sample_x,
                    center_y: data.sample_y,
                },
                EditorNodeTemplate::Ripple => dgraph::NodeKind::Ripple {
                    input: resolve_input(graph, node, "image", id_map),
                    modulation: resolve_input(graph, node, "modulation", id_map),
                    amplitude: data.warp_amount,
                    wavelength: data.distort_scale * 100.0,
                    center_x: data.sample_x,
                    center_y: data.sample_y,
                },
                EditorNodeTemplate::Sensor => dgraph::NodeKind::Sensor {
                    input: resolve_input(graph, node, "image", id_map),
                    kind: data.sensor_kind,
                    area: data.sensor_area,
                },
                EditorNodeTemplate::SensorAdjust => dgraph::NodeKind::SensorAdjust {
                    input: resolve_input(graph, node, "modulation", id_map),
                    gain: data.sensor_gain,
                    gamma: data.sensor_gamma,
                    smooth_radius: data.blur_radius,
                    invert: data.sensor_invert,
                },
                EditorNodeTemplate::PerspectiveSkew => dgraph::NodeKind::PerspectiveSkew {
                    input: resolve_input(graph, node, "image", id_map),
                    skew: data.perspective_skew,
                    mod_skew: resolve_input(graph, node, "mod_skew", id_map),
                },
                EditorNodeTemplate::SliceGlitch => dgraph::NodeKind::SliceGlitch {
                    input: resolve_input(graph, node, "image", id_map),
                    slice_height: data.block_size,
                    max_offset: data.block_max_offset,
                    seed: data.block_seed,
                    mod_offset: resolve_input(graph, node, "mod_offset", id_map),
                },
                EditorNodeTemplate::BitCrush => dgraph::NodeKind::BitCrush {
                    input: resolve_input(graph, node, "image", id_map),
                    bits: data.bit_crush_bits,
                    mod_bits: resolve_input(graph, node, "mod_bits", id_map),
                },
                EditorNodeTemplate::VoronoiCells => dgraph::NodeKind::VoronoiCells {
                    input: resolve_input(graph, node, "image", id_map),
                    cell_count: data.pattern_cells_w,
                    seed: data.block_seed,
                    mod_cells: resolve_input(graph, node, "mod_cells", id_map),
                    outline: data.xp[0],
                    adaptive: data.xp[1],
                },
                EditorNodeTemplate::Crop => dgraph::NodeKind::Crop {
                    input: resolve_input(graph, node, "image", id_map),
                    x0: data.crop_x0,
                    y0: data.crop_y0,
                    x1: data.crop_x1,
                    y1: data.crop_y1,
                },
                EditorNodeTemplate::Tile => dgraph::NodeKind::Tile {
                    input: resolve_input(graph, node, "image", id_map),
                    repeat_x: data.pattern_cells_w,
                    repeat_y: data.pattern_cells_h,
                    mod_repeat: resolve_input(graph, node, "mod_repeat", id_map),
                },
                EditorNodeTemplate::Levels => dgraph::NodeKind::Levels {
                    input: resolve_input(graph, node, "image", id_map),
                    black_point: data.brightness,
                    white_point: data.contrast,
                    gamma: data.gamma_value,
                    mod_black: resolve_input(graph, node, "mod_black", id_map),
                    mod_white: resolve_input(graph, node, "mod_white", id_map),
                    mod_gamma: resolve_input(graph, node, "mod_gamma", id_map),
                },
                EditorNodeTemplate::ThresholdHard => dgraph::NodeKind::ThresholdHard {
                    input: resolve_input(graph, node, "image", id_map),
                    threshold: data.threshold_value,
                    modulation: resolve_input(graph, node, "modulation", id_map),
                },
                EditorNodeTemplate::Monitor => dgraph::NodeKind::Monitor {
                    input: resolve_input(graph, node, "modulation", id_map),
                },
                EditorNodeTemplate::Field => dgraph::NodeKind::Field {
                    width: data.gen_width,
                    height: data.gen_height,
                    kind: data.field_kind,
                    cx: data.field_cx,
                    cy: data.field_cy,
                    angle_deg: data.field_angle,
                    phase: data.field_phase,
                    scale: data.field_scale,
                },
                EditorNodeTemplate::ModMath => dgraph::NodeKind::ModMath {
                    a: resolve_input(graph, node, "a", id_map),
                    b: resolve_input(graph, node, "b", id_map),
                    op: data.mod_op,
                    a_const: data.mod_a_const,
                    b_const: data.mod_b_const,
                    mix: data.mod_mix,
                },
                EditorNodeTemplate::Datamosh
            | EditorNodeTemplate::DatamoshTransition
            | EditorNodeTemplate::MotionSmear
            | EditorNodeTemplate::DatamoshBloom
            | EditorNodeTemplate::MotionTransfer => dgraph::NodeKind::Datamosh {
                    input: resolve_input(graph, node, "image", id_map),
                    motion: resolve_input(graph, node, "motion", id_map),
                    keyframe: resolve_input(graph, node, "keyframe", id_map),
                    variant: data.template.mosh_variant().unwrap_or(dither_core::dither::crossmod::MoshVariant::Classic),
                    block: data.mosh_block,
                    search: data.mosh_search,
                    amplify: data.mosh_amplify,
                    residual: data.mosh_residual,
                    heal: data.mosh_heal,
                    start_frame: data.mosh_start,
                    refresh_every: data.mosh_refresh,
                    trigger: resolve_input(graph, node, "trigger", id_map),
                    frame: self.timeline_frame(),
                    prev_src: data.mosh_prev.clone(),
                    held: data.mosh_held.clone(),
                    bloom_pair: data.mosh_pair.clone(),
                    capture: data.mosh_capture.clone(),
                    dense: data.xp[0] > 0.5,
                },
                // Group: placeholder; `reevaluate_scaled` points it at the
                // sub-graph's Group Output node.
                EditorNodeTemplate::Group => dgraph::NodeKind::Bypass { input: None },
                EditorNodeTemplate::GroupInputA | EditorNodeTemplate::GroupInputB => {
                    let a = data.template == EditorNodeTemplate::GroupInputA;
                    match gctx {
                        Some(g) => dgraph::NodeKind::Bypass { input: if a { g.in_a } else { g.in_b } },
                        // Editing inside a group: the input captured on entry.
                        None => match &self.group_input_images[if a { 0 } else { 1 }] {
                            Some((img, factor)) => {
                                let img = if *factor == downscale {
                                    img.clone()
                                } else {
                                    let w = (img.width * factor / downscale.max(1)).max(1);
                                    let h = (img.height * factor / downscale.max(1)).max(1);
                                    dither_core::resize::upscale_nearest(img, w, h)
                                };
                                dgraph::NodeKind::ImageInput { image: std::sync::Arc::new(img) }
                            }
                            None => dgraph::NodeKind::Bypass { input: None },
                        },
                    }
                }
                EditorNodeTemplate::GroupOutput => dgraph::NodeKind::Bypass {
                    input: resolve_input(graph, node, "image", id_map),
                },
                EditorNodeTemplate::GroupKnob => {
                    let k = (data.knob_index as usize).min(3);
                    let v = gctx
                        .map(|g| g.knobs[k])
                        .or_else(|| self.group_stack.last().map(|f| f.knobs[k]))
                        .unwrap_or(data.knob_value);
                    dgraph::NodeKind::Curve { points: vec![(0.0, v), (1.0, v)], time: 0.0 }
                }
                EditorNodeTemplate::Lfo => dgraph::NodeKind::Lfo {
                    shape: data.lfo_shape,
                    rate_hz: data.lfo_rate,
                    phase: data.lfo_phase,
                    duty: data.lfo_duty,
                    min: data.lfo_min,
                    max: data.lfo_max,
                    seed: data.lfo_seed,
                    seconds: self.timeline_seconds(Some(self.anim_frames as f32 / self.anim_fps.max(1.0))),
                },
                EditorNodeTemplate::BeatPulse => dgraph::NodeKind::BeatPulse {
                    env: data.audio_env.clone().or_else(|| self.soundtrack.as_ref().map(|(_, e)| e.clone())),
                    band: data.audio_band,
                    sensitivity: data.beat_sensitivity,
                    min_gap: data.beat_min_gap,
                    use_bpm: data.beat_use_bpm,
                    bpm: data.beat_bpm,
                    attack: data.beat_attack,
                    decay: data.beat_decay,
                    seconds: self.timeline_seconds(
                        data.audio_env
                            .as_ref()
                            .or(self.soundtrack.as_ref().map(|(_, e)| e))
                            .map(|e| e.duration)
                            .or(Some(self.anim_frames as f32 / self.anim_fps.max(1.0))),
                    ),
                },
                EditorNodeTemplate::ImageStats => dgraph::NodeKind::ImageStats {
                    input: resolve_input(graph, node, "image", id_map),
                    kind: data.stats_kind,
                    gain: data.stats_gain,
                    invert: data.stats_invert,
                    prev: data.mosh_prev.clone(),
                    capture: data.mosh_capture.clone(),
                },
                EditorNodeTemplate::TimeDisplace => dgraph::NodeKind::TimeDisplace {
                    input: resolve_input(graph, node, "image", id_map),
                    map: resolve_input(graph, node, "map", id_map),
                    history: data.slit_history.clone(),
                    mode: data.slit_mode,
                    depth: data.slit_depth,
                    block: data.slit_block,
                    smooth: data.slit_smooth,
                    capture: data.mosh_capture.clone(),
                },
                EditorNodeTemplate::Vhs => dgraph::NodeKind::Vhs {
                    input: resolve_input(graph, node, "image", id_map),
                    bleed: data.vhs_bleed,
                    tracking: data.vhs_tracking,
                    noise: data.vhs_noise,
                    wobble: data.vhs_wobble,
                    fade: data.vhs_fade,
                    frame: self.timeline_frame(),
                    seed: data.vhs_seed,
                },
                EditorNodeTemplate::ModMix => dgraph::NodeKind::ModMix {
                    a: resolve_input(graph, node, "a", id_map),
                    b: resolve_input(graph, node, "b", id_map),
                    mask: resolve_input(graph, node, "mask", id_map),
                    modulation: resolve_input(graph, node, "modulation", id_map),
                    mode: data.modmix_mode,
                    amount: data.modmix_amount,
                    invert: data.modmix_invert,
                },
                EditorNodeTemplate::SignalMod => dgraph::NodeKind::SignalMod {
                    a: resolve_input(graph, node, "a", id_map),
                    b: resolve_input(graph, node, "b", id_map),
                    modulation: resolve_input(graph, node, "modulation", id_map),
                    op: data.sig_op,
                    depth: data.sig_depth,
                    freq: data.sig_freq,
                    angle_deg: data.sig_angle,
                },
                EditorNodeTemplate::Transfer => dgraph::NodeKind::Transfer {
                    a: resolve_input(graph, node, "a", id_map),
                    b: resolve_input(graph, node, "b", id_map),
                    mode: data.xfer_mode,
                    amount: data.xfer_amount,
                    radius: data.xfer_radius,
                },
                EditorNodeTemplate::Emboss => dgraph::NodeKind::Emboss {
                    input: resolve_input(graph, node, "image", id_map),
                    strength: data.sharpen_amount,
                    angle_deg: data.stripes_angle,
                    mod_strength: resolve_input(graph, node, "mod_strength", id_map),
                },
                EditorNodeTemplate::PatternPreview => dgraph::NodeKind::PatternPreview {
                    input: resolve_input(graph, node, "pattern", id_map),
                    width: data.gen_width,
                    height: data.gen_height,
                },
                EditorNodeTemplate::ImageToPattern => dgraph::NodeKind::ImageToPattern {
                    input: resolve_input(graph, node, "image", id_map),
                    cells_w: data.pattern_cells_w,
                    cells_h: data.pattern_cells_h,
                    equalize: data.pattern_equalize,
                },
                EditorNodeTemplate::Number => dgraph::NodeKind::Number { value: data.number_value },
                EditorNodeTemplate::ColorToScalar => dgraph::NodeKind::ColorToScalar {
                    input: resolve_input(graph, node, "color", id_map),
                },
                EditorNodeTemplate::RerouteImage | EditorNodeTemplate::RerouteMask | EditorNodeTemplate::RerouteModulation => dgraph::NodeKind::Bypass { input: resolve_input(graph, node, "in", id_map) },
                EditorNodeTemplate::ScalarToColor => dgraph::NodeKind::ScalarToColor {
                    input: resolve_input(graph, node, "value", id_map),
                },
                EditorNodeTemplate::Switch => dgraph::NodeKind::Switch {
                    a: resolve_input(graph, node, "a", id_map),
                    b: resolve_input(graph, node, "b", id_map),
                    use_b: data.switch_use_b,
                },
                EditorNodeTemplate::ToneCurve => dgraph::NodeKind::ToneCurve {
                    input: resolve_input(graph, node, "image", id_map),
                    points: data.tone_curve_points.clone(),
                    channel: data.tone_channel,
                },
                EditorNodeTemplate::PolarCoords => dgraph::NodeKind::PolarCoords {
                    input: resolve_input(graph, node, "image", id_map),
                    to_polar: data.polar_to_polar,
                    cx: data.warp_cx,
                    cy: data.warp_cy,
                },
                EditorNodeTemplate::Kaleidoscope => dgraph::NodeKind::Kaleidoscope {
                    input: resolve_input(graph, node, "image", id_map),
                    segments: data.kaleido_segments,
                    angle_deg: data.kaleido_angle,
                    cx: data.warp_cx,
                    cy: data.warp_cy,
                },
                EditorNodeTemplate::Twirl => dgraph::NodeKind::Twirl {
                    input: resolve_input(graph, node, "image", id_map),
                    modulation: resolve_input(graph, node, "modulation", id_map),
                    strength_deg: data.twirl_strength,
                    radius: data.twirl_radius,
                    cx: data.warp_cx,
                    cy: data.warp_cy,
                },
                EditorNodeTemplate::TemporalNoise => dgraph::NodeKind::TemporalNoise {
                    width: data.gen_width,
                    height: data.gen_height,
                    scale: data.temporal_scale,
                    seed: data.temporal_seed,
                    speed: data.temporal_speed,
                    time: self.current_time,
                    pattern: data.temporal_pattern,
                },
                EditorNodeTemplate::Feedback => dgraph::NodeKind::Feedback {
                    input: resolve_input(graph, node, "image", id_map),
                    prev: data.feedback_prev.clone(),
                    decay: data.feedback_decay,
                    mode: data.feedback_mode,
                },
                EditorNodeTemplate::Noise => dgraph::NodeKind::Noise {
                    width: data.gen_width,
                    height: data.gen_height,
                    kind: data.noise_kind,
                    scale: data.noise_scale,
                    octaves: data.noise_octaves,
                    seed: data.noise_gen_seed,
                    speed: data.noise_speed,
                    time: self.current_time,
                },
                EditorNodeTemplate::ColorRamp => dgraph::NodeKind::ColorRamp {
                    input: resolve_input(graph, node, "image", id_map),
                    stops: data.ramp_stops.clone(),
                },
                EditorNodeTemplate::AudioReactive => dgraph::NodeKind::AudioReactive {
                    env: data.audio_env.clone().or_else(|| self.soundtrack.as_ref().map(|(_, e)| e.clone())),
                    band: data.audio_band,
                    seconds: self.timeline_seconds(
                        data.audio_env
                            .as_ref()
                            .or(self.soundtrack.as_ref().map(|(_, e)| e))
                            .map(|e| e.duration),
                    ),
                    gain: data.audio_gain,
                    smooth: data.audio_smooth,
                    floor: data.audio_floor,
                },
                EditorNodeTemplate::ApplyLut => dgraph::NodeKind::ApplyLut {
                    input: resolve_input(graph, node, "image", id_map),
                    lut: data.lut.clone(),
                    mix: data.lut_mix,
                },
            }
            }
    }

    /// The real evaluator, at an integer source-downscale `factor` (`1` =
    /// full resolution). The interactive preview passes
    /// `self.preview_downscale` via `reevaluate`; exports and one-shot
    /// applies (preset apply, project load, GIF frame export) pass `1` so
    /// what gets saved is always full quality regardless of the live
    /// preview's speed setting.
    fn reevaluate_scaled(&mut self, ctx: &egui::Context, downscale: u32) {
        let Some(active) = self.active_output else {
            self.result_texture = None;
            self.last_result = None;
            return;
        };

        // Persistent engine: reuse last evaluation's engine (and every
        // node's cached result) unless the graph's *structure* or a global
        // setting changed, in which case rebuild from scratch.
        self.refresh_group_subs();
        let group_sigs: HashMap<GroupPath, u64> = self.group_subs.iter().map(|(g, (sig, _))| (g.clone(), *sig)).collect();
        let editor_ids: Vec<ene::NodeId> = self.state.graph.nodes.iter().map(|(id, _)| id).collect();
        let reusable = self.engine_cache.as_ref().is_some_and(|c| {
            c.downscale == downscale
                && c.group_sigs == group_sigs
                && c.linear == self.linear_dither
                && c.id_map.len() == editor_ids.len()
                && editor_ids.iter().all(|id| c.id_map.contains_key(id))
        });
        if !reusable {
            let mut engine = dgraph::Graph::new();
            let mut id_map: HashMap<ene::NodeId, dgraph::NodeId> = HashMap::new();
            // Pass 1: allocate an engine node (placeholder kind) for every
            // editor node, so every InputRef built in pass 2 resolves to a
            // valid id regardless of node creation order.
            for &editor_id in &editor_ids {
                id_map.insert(editor_id, engine.add_node(dgraph::NodeKind::ImageOutput { input: None }));
            }
            let mut group_maps: HashMap<GroupPath, HashMap<ene::NodeId, dgraph::NodeId>> = HashMap::new();
            for (gid, (_, sub)) in self.group_subs.iter() {
                let m = sub
                    .graph
                    .nodes
                    .iter()
                    .map(|(sid, _)| (sid, engine.add_node(dgraph::NodeKind::ImageOutput { input: None })))
                    .collect();
                group_maps.insert(gid.clone(), m);
            }
            self.engine_cache = Some(EngineCache {
                engine,
                id_map,
                lin_map: HashMap::new(),
                fingerprints: HashMap::new(),
                downscale,
                linear: self.linear_dither,
                group_maps,
                group_sigs: group_sigs.clone(),
                group_fps: HashMap::new(),
                driver_vals: HashMap::new(),
                mask_map: HashMap::new(),
            });
        }
        let Some(EngineCache {
            mut engine,
            id_map,
            mut lin_map,
            mut fingerprints,
            downscale: cache_downscale,
            linear: cache_linear,
            group_maps,
            group_sigs: cache_group_sigs,
            mut group_fps,
            mut driver_vals,
            mut mask_map,
        }) = self.engine_cache.take()
        else {
            return;
        };

        // Pass 2: fill in each node's real kind, resolving wires via
        // the editor graph's connection map.
        for (editor_id, node) in self.state.graph.nodes.iter() {
            let data = &node.user_data;
            let fingerprint = self.node_fingerprint(editor_id, &id_map);
            if fingerprints.get(&editor_id) == Some(&fingerprint) {
                continue; // unchanged: keep the engine's cached result
            }

            // A bypassed node is replaced by a passthrough of its primary
            // input, so downstream nodes see the input image unchanged --
            // without the user having to unwire anything.
            let kind = self.build_kind(&self.state.graph, node, &id_map, downscale, None);
            // A Group node forwards its sub-graph's Group Output.
            let kind = if data.template == EditorNodeTemplate::Group && !data.bypassed {
                let out = self.group_output_engine_id(&[editor_id], &group_maps);
                dgraph::NodeKind::Bypass { input: out.map(dgraph::InputRef::new) }
            } else {
                kind
            };

            // Linear-light dithering: splice an sRGB->linear conversion in
            // front of each black/white dither (see `linear_dither`).
            let mut kind = kind;
            if self.linear_dither {
                if let Some(slot) = kind.binary_dither_input_mut() {
                    if let Some(orig) = *slot {
                        // One persistent splice node per dither node (reused
                        // across evaluations, never piling up).
                        let lin = match lin_map.get(&editor_id) {
                            Some(&lin) => {
                                engine.set_kind(lin, dgraph::NodeKind::Linearize { input: Some(orig) });
                                lin
                            }
                            None => {
                                let lin = engine.add_node(dgraph::NodeKind::Linearize { input: Some(orig) });
                                lin_map.insert(editor_id, lin);
                                lin
                            }
                        };
                        *slot = Some(dgraph::InputRef::new(lin));
                    }
                }
            }

            let our_id = id_map[&editor_id];
            let kind = wrap_effect_mask(&self.state.graph, node, &id_map, kind, our_id, &mut engine, &mut mask_map, downscale);
            engine.set_kind(our_id, kind);
            fingerprints.insert(editor_id, fingerprint);
            driver_vals.remove(&editor_id);
        }

        // Group sub-graphs: (re)build their nodes' kinds when the group's
        // inputs, knobs or the timeline changed.
        let paths: Vec<GroupPath> = self.group_subs.keys().cloned().collect();
        for path in paths {
            let Some((gsig, sub)) = self.group_subs.get(&path) else { continue };
            let Some(sub_map) = group_maps.get(&path) else { continue };
            let Some((&gid, parent)) = path.split_last() else { continue };
            let (pgraph, pmap): (&EGraph, &HashMap<ene::NodeId, dgraph::NodeId>) = if parent.is_empty() {
                (&self.state.graph, &id_map)
            } else {
                match (self.group_subs.get(parent), group_maps.get(parent)) {
                    (Some((_, ps)), Some(pm)) => (&ps.graph, pm),
                    _ => continue,
                }
            };
            let Some(gnode) = pgraph.nodes.get(gid) else { continue };
            let gctx = GroupCtx {
                in_a: resolve_input(pgraph, gnode, "in_a", pmap),
                in_b: resolve_input(pgraph, gnode, "in_b", pmap),
                knobs: gnode.user_data.group_knobs,
            };
            let fp = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                gsig.hash(&mut h);
                format!("{:?}{:?}", gctx.in_a, gctx.in_b).hash(&mut h);
                for k in gctx.knobs {
                    k.to_bits().hash(&mut h);
                }
                self.current_time.to_bits().hash(&mut h);
                self.timeline_frame().hash(&mut h);
                self.timeline_override_secs.map(f32::to_bits).hash(&mut h);
                self.group_state_gen.hash(&mut h);
                hash_buffer_sig(self.video_current_frame.as_ref(), &mut h);
                hash_buffer_sig(self.video_current_frame_b.as_ref(), &mut h);
                h.finish()
            };
            if group_fps.get(&path) == Some(&fp) {
                continue;
            }
            for (sid, snode) in sub.graph.nodes.iter() {
                let Some(&eid) = sub_map.get(&sid) else { continue };
                let mut kind = self.build_kind(&sub.graph, snode, sub_map, downscale, Some(&gctx));
                if snode.user_data.template == EditorNodeTemplate::Group && !snode.user_data.bypassed {
                    let mut child = path.clone();
                    child.push(sid);
                    kind = dgraph::NodeKind::Bypass {
                        input: self.group_output_engine_id(&child, &group_maps).map(dgraph::InputRef::new),
                    };
                }
                let kind = wrap_effect_mask(&sub.graph, snode, sub_map, kind, eid, &mut engine, &mut mask_map, downscale);
                engine.set_kind(eid, kind);
            }
            group_fps.insert(path, fp);
        }

        // Parameter drivers: evaluate each source, write the mapped value
        // into a copy of the node's settings and rebuild just that node
        // (skipped when the values didn't change).
        let uid_to_editor: HashMap<u64, ene::NodeId> =
            self.state.graph.nodes.iter().map(|(id, n)| (n.user_data.uid, id)).collect();
        let driver_gpu: Option<&dyn dgraph::GpuAccelerator> = if self.gpu_enabled {
            self.gpu.as_ref().map(|g| g as &dyn dgraph::GpuAccelerator)
        } else {
            None
        };
        for (editor_id, node) in self.state.graph.nodes.iter() {
            let data = &node.user_data;
            if data.drivers.is_empty() || data.bypassed {
                continue;
            }
            let mut values: Vec<(usize, f32)> = Vec::new();
            for (k, drv) in data.drivers.iter().enumerate() {
                if !drv.keys.is_empty() {
                    values.push((k, interp_keys(&drv.keys, self.current_time, drv.ease)));
                    continue;
                }
                if !drv.expr.trim().is_empty() {
                    let Ok(e) = dither_core::dither::expr::CompiledExpr::compile(&drv.expr) else { continue };
                    let t = self.timeline_position();
                    let secs = self.timeline_seconds(Some(self.anim_frames as f32 / self.anim_fps.max(1.0)));
                    let frame = self.timeline_frame() as f32;
                    let [lv, bs, md, tr, bt] = self.sound_now();
                    let v = e.eval_rgb(&[0.0, secs, frame, 0.0, 0.0, 0.0, t, lv, bs, md, tr, bt], 0.0);
                    let v = v.clamp(0.0, 1.0).powf(drv.curve.max(0.01));
                    values.push((k, drv.min + (drv.max - drv.min) * v));
                    continue;
                }
                let Some(src) = uid_to_editor.get(&drv.source_uid) else { continue };
                if *src == editor_id {
                    continue;
                }
                let Some(&eid) = id_map.get(src) else { continue };
                let v = match engine.evaluate_with_gpu(eid, driver_gpu) {
                    Ok(dgraph::Value::Modulation(m)) if !m.data.is_empty() => m.data.iter().sum::<f32>() / m.data.len() as f32,
                    Ok(dgraph::Value::Scalar(x)) => x,
                    _ => continue,
                };
                values.push((k, drv.min + (drv.max - drv.min) * v.clamp(0.0, 1.0).powf(drv.curve.max(0.01))));
            }
            let sig: Vec<u32> = values.iter().map(|(_, v)| v.to_bits()).collect();
            if driver_vals.get(&editor_id) == Some(&sig) {
                continue;
            }
            let mut d2 = data.clone();
            for (k, v) in &values {
                set_driver_field(&mut d2, &data.drivers[*k].field, *v);
            }
            let mut kind = self.build_kind_with(&self.state.graph, node, &d2, &id_map, downscale, None);
            if self.linear_dither {
                if let Some(slot) = kind.binary_dither_input_mut() {
                    if let (Some(orig), Some(&lin)) = (*slot, lin_map.get(&editor_id)) {
                        engine.set_kind(lin, dgraph::NodeKind::Linearize { input: Some(orig) });
                        *slot = Some(dgraph::InputRef::new(lin));
                    }
                }
            }
            let our_id = id_map[&editor_id];
            let kind = wrap_effect_mask(&self.state.graph, node, &id_map, kind, our_id, &mut engine, &mut mask_map, downscale);
            engine.set_kind(our_id, kind);
            driver_vals.insert(editor_id, sig);
        }

        let Some(&our_active_id) = id_map.get(&active) else {
            self.status = "Active output node no longer exists.".to_owned();
            self.result_texture = None;
            self.last_result = None;
            self.engine_cache = Some(EngineCache {
                engine,
                id_map,
                lin_map,
                fingerprints,
                downscale: cache_downscale,
                linear: cache_linear,
                group_maps,
                group_sigs: cache_group_sigs,
                group_fps,
                driver_vals,
                mask_map,
            });
            return;
        };

        let gpu_ref = driver_gpu;
        let eval_start = std::time::Instant::now();
        let eval_result = engine.evaluate_with_gpu(our_active_id, gpu_ref);
        self.last_eval_ms = eval_start.elapsed().as_secs_f32() * 1000.0;
        match eval_result {
            Ok(dgraph::Value::Image(buffer)) => {
                // Background renders never show this screen: skip the
                // preview texture (a full-size copy + upload per frame).
                if !self.headless {
                    let wiped = self.compare_composite(&mut engine, &id_map, &buffer, gpu_ref, active);
                    let tex_buf = crate::app::clamp_texture_buffer(wiped.as_ref().unwrap_or(&*buffer));
                    let image = egui::ColorImage::from_rgba_unmultiplied(
                        [tex_buf.width as usize, tex_buf.height as usize],
                        &tex_buf.pixels,
                    );
                    drop(tex_buf);
                    self.result_texture =
                        Some(ctx.load_texture("node_editor_preview", image, egui::TextureOptions::LINEAR));
                }
                self.last_result = Some(buffer);
                self.result_generation = self.result_generation.wrapping_add(1);
                self.status = "Preview updated.".to_owned();
            }
            Ok(other) => {
                self.status = format!("Active output produced a {}, not an Image.", other.type_name());
                self.result_texture = None;
                self.last_result = None;
            }
            Err(e) => {
                self.status = format!("Graph evaluation error: {e:?}");
                self.result_texture = None;
                self.last_result = None;
            }
        }

        // Node thumbnails + output info (not during playback / headless).
        if !self.headless && !self.in_play_advance {
            self.node_info.clear();
            if !self.node_thumbs_on {
                self.node_thumb_tex.clear();
                self.node_thumb_src.clear();
            }
            let ids: Vec<(ene::NodeId, dgraph::NodeId)> = id_map.iter().map(|(a, b)| (*a, *b)).collect();
            for (eid, gid) in ids {
                match engine.cached(gid) {
                    Some(dgraph::Value::Image(b)) => {
                        self.node_info.insert(eid, format!("out: {} x {}", b.width, b.height));
                        let ptr = std::sync::Arc::as_ptr(b) as usize;
                        if self.node_thumbs_on && self.node_thumb_src.get(&eid) != Some(&ptr) {
                            let f = (b.width.max(b.height) / 120).max(1);
                            let small = if f > 1 { dither_core::resize::downscale_box(b, f) } else { Buffer::clone(b) };
                            let img = egui::ColorImage::from_rgba_unmultiplied([small.width as usize, small.height as usize], &small.pixels);
                            match self.node_thumb_tex.get_mut(&eid) {
                                Some(tex) => tex.set(img, egui::TextureOptions::NEAREST),
                                None => {
                                    let tex = ctx.load_texture(format!("node_thumb_{eid:?}"), img, egui::TextureOptions::NEAREST);
                                    self.node_thumb_tex.insert(eid, tex);
                                }
                            }
                            self.node_thumb_src.insert(eid, ptr);
                        }
                    }
                    Some(dgraph::Value::Modulation(m)) if !m.data.is_empty() => {
                        let mean = m.data.iter().sum::<f32>() / m.data.len() as f32;
                        self.node_info.insert(eid, format!("value {mean:.2}"));
                    }
                    Some(dgraph::Value::Palette(pal)) => {
                        self.node_info.insert(eid, format!("{} colours", pal.len()));
                    }
                    Some(dgraph::Value::Scalar(x)) => {
                        self.node_info.insert(eid, format!("value {x:.2}"));
                    }
                    _ => {}
                }
            }
            let graph = &self.state.graph;
            self.node_thumb_tex.retain(|k, _| graph.nodes.get(*k).is_some());
            self.node_thumb_src.retain(|k, _| graph.nodes.get(*k).is_some());
        }

        // Feedback capture: on timeline-advancing evals only, store each
        // Feedback node's just-computed output as next frame's `prev`, so
        // trails accumulate frame-by-frame. `engine.cached` has the value
        // for any node upstream of the active output.
        if self.advance_feedback {
            capture_stateful(&mut self.state.graph, &id_map, &engine);
            let mut any_group = false;
            for (path, (_, sub)) in self.group_subs.iter_mut() {
                if let Some(m) = group_maps.get(path) {
                    capture_stateful(&mut sub.graph, m, &engine);
                    any_group = true;
                }
            }
            if any_group {
                self.group_state_gen = self.group_state_gen.wrapping_add(1);
            }
            self.advance_feedback = false;
        }

        // Refresh every Monitor node's min/max readout from whatever
        // the engine last cached for it -- `Graph::cached` returns
        // `None` for anything not on the active output's evaluation
        // path (never computed) or currently dirty, which reads as
        // "(not evaluated)" in `bottom_ui` rather than stale numbers.
        for (editor_id, node) in self.state.graph.nodes.iter_mut() {
            if node.user_data.template != EditorNodeTemplate::Monitor {
                continue;
            }
            let Some(&our_id) = id_map.get(&editor_id) else {
                continue;
            };
            node.user_data.monitor_range = match engine.cached(our_id) {
                Some(dgraph::Value::Modulation(m)) if !m.data.is_empty() => {
                    let mut min = f32::INFINITY;
                    let mut max = f32::NEG_INFINITY;
                    for &v in &m.data {
                        min = min.min(v);
                        max = max.max(v);
                    }
                    Some((min, max))
                }
                _ => None,
            };
        }

        self.engine_cache = Some(EngineCache {
            engine,
            id_map,
            lin_map,
            fingerprints,
            downscale: cache_downscale,
            linear: cache_linear,
            group_maps,
            group_sigs: cache_group_sigs,
            group_fps,
            driver_vals,
            mask_map,
        });
    }
}

impl Default for NodeEditorScreen {
    fn default() -> Self {
        Self::new()
    }
}

fn set_kernel(
    graph: &mut ene::Graph<EditorNodeData, EditorDataType, EditorValueType>,
    node_id: ene::NodeId,
    kernel: KernelChoice,
) {
    if let Some(node) = graph.nodes.get_mut(node_id) {
        node.user_data.kernel_choice = kernel;
    }
}

/// Rebuilds a single named *input* port on `node_id` to a new
/// `DataType`, no-op if it's already that type. This is what makes the
/// Convert node's From dropdown and Displace Image/Pattern's Map-type
/// dropdown possible: `egui_node_editor` 0.10.0 has no dedicated
/// "retype a port" method (confirmed from `graph_impls.rs`'s source --
/// there's `add_input_param`/`remove_input_param` and nothing else that
/// touches a port's `typ`), so this does it the only way the library
/// supports: remove the old port, add a new one with the same name.
/// `remove_input_param` already drops any now-incompatible existing
/// connection as part of removing the port (confirmed from the same
/// source: it retains `self.connections` filtered to exclude the
/// removed `InputId`), so switching types safely disconnects a
/// mismatched wire rather than leaving a dangling/invalid connection.
///
/// Caveat worth knowing if this is ever reused elsewhere:
/// `add_input_param` always *appends* to the node's port list, so
/// retyping a port that isn't already the last input on its node would
/// visually move it to the bottom. Every port this is used on (Convert's
/// only input, Displace's last input) is already last, so it doesn't
/// show up in practice.
/// Shared `bottom_ui` block for every pattern-generator node (Bayer,
/// Clustered-Dot, Stripes, Pattern Expression, Blue Noise): invert /
/// binarize-at-threshold / contrast, appended after each node's own
/// controls so they all get the same "make it more customizable"
/// knobs from one place instead of five separate copies drifting out
/// of sync.
fn pattern_adjustments_ui(
    data: &EditorNodeData,
    ui: &mut egui::Ui,
    node_id: ene::NodeId,
    responses: &mut Vec<ene::NodeResponse<EditorResponse, EditorNodeData>>,
) {
    let mut invert = data.pattern_invert;
    let mut binarize = data.pattern_binarize;
    let mut threshold = data.pattern_threshold;
    let mut contrast = data.pattern_contrast;
    let mut changed = false;

    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut invert, "Invert").changed();
        changed |= ui.checkbox(&mut binarize, "Pure B/W").changed();
    });
    if binarize {
        ui.horizontal(|ui| {
            ui.label("Threshold");
            changed |= ui.add(egui::Slider::new(&mut threshold, 0.0..=1.0)).changed();
        });
    }
    ui.horizontal(|ui| {
        ui.label("Contrast");
        changed |= ui
            .add(egui::DragValue::new(&mut contrast).range(0.1..=8.0).speed(0.02))
            .changed();
    });

    if changed {
        responses.push(ene::NodeResponse::User(EditorResponse::SetPatternAdjustments(
            node_id, invert, binarize, threshold, contrast,
        )));
    }
}

fn retype_input_port(
    graph: &mut ene::Graph<EditorNodeData, EditorDataType, EditorValueType>,
    node_id: ene::NodeId,
    port_name: &str,
    new_type: EditorDataType,
) {
    if let Ok(existing) = graph.nodes[node_id].get_input(port_name) {
        if graph.get_input(existing).typ == new_type {
            return;
        }
        graph.remove_input_param(existing);
    }
    graph.add_input_param(
        node_id,
        port_name.to_owned(),
        new_type,
        new_type.default_value(),
        ene::InputParamKind::ConnectionOnly,
        true,
    );
}

/// The output-port mirror of `retype_input_port` -- see its doc comment
/// for the underlying mechanism and caveat.
fn retype_output_port(
    graph: &mut ene::Graph<EditorNodeData, EditorDataType, EditorValueType>,
    node_id: ene::NodeId,
    port_name: &str,
    new_type: EditorDataType,
) {
    if let Ok(existing) = graph.nodes[node_id].get_output(port_name) {
        if graph.get_output(existing).typ == new_type {
            return;
        }
        graph.remove_output_param(existing);
    }
    graph.add_output_param(node_id, port_name.to_owned(), new_type);
}

/// Follows one named input port from `node` back to whatever engine
/// node (if any) feeds it, via the editor graph's connection map.
/// `InputRef.output` is resolved to the upstream node's actual output
/// *index* (its position among that node's own output ports, in the
/// order they were added in `build_node`) rather than always `0` --
/// every node kind except `Sensor` still only has one output, so this
/// is `0` for everything except a wire following `Sensor`'s second
/// ("image") output port. See `dither_graph::Graph::eval_output`.
fn resolve_input(
    graph: &ene::Graph<EditorNodeData, EditorDataType, EditorValueType>,
    node: &ene::Node<EditorNodeData>,
    port_name: &str,
    id_map: &HashMap<ene::NodeId, dgraph::NodeId>,
) -> Option<dgraph::InputRef> {
    let input_id = node.get_input(port_name).ok()?;
    let output_id = *graph.connections.get(input_id)?;
    let upstream_editor_id = graph.outputs[output_id].node;
    let output_index = graph.nodes[upstream_editor_id]
        .outputs
        .iter()
        .position(|(_, oid)| *oid == output_id)
        .unwrap_or(0);
    id_map.get(&upstream_editor_id).map(|id| dgraph::InputRef { node: *id, output: output_index })
}

/// The "Modulation inputs" drawer at the bottom of each per-variable-
/// modulation node (Round 16c). Unlike Round 15's cosmetic info panel,
/// this actually shows/hides the node's Modulation input *ports*: the
/// button pushes a `ToggleModulation` response, which
/// adds/removes the real ports in `build_node`'s gated arm (via the
/// handler that calls `add_input_param`/`remove_input_param`). When
/// expanded it also lists each `(parameter, port name)` pair so it's
/// clear which dot drives which knob. Collapsing is guarded in the
/// handler: if any modulation port is wired it refuses and asks you to
/// disconnect first, so this can never silently drop a live connection.
/// Interactive keyframe-curve editor for the Curve node. `points` are
/// `(time, value)` pairs in `[0,1]`. Drag a point to reshape it;
/// double-click empty space to add one; "Reset" restores a straight
/// ramp. The first/last points keep their time pinned at 0 and 1 so the
/// curve always spans the whole video. Returns `true` if anything
/// changed. Kept intentionally simple (line-segment drawing only, no
/// version-fragile rounded-rect stroking) to stay portable across egui
/// point releases.
/// Returns `(changed, commit)`: `changed` means the points were edited
/// (redraw/store them), `commit` means the edit is final and the graph
/// should reevaluate now. During a drag, `changed` is true every frame
/// but `commit` is false until the pointer is released.
/// Load a LUT from a `.cube` file or a Hald CLUT image. Parsed tables are
/// cached by path so undo/redo/project reloads don't re-parse big files;
/// `refresh` forces a re-read (the explicit "Load LUT..." button, in case
/// the file changed on disk).
fn load_lut_file(path: &std::path::Path, refresh: bool) -> Result<std::sync::Arc<dither_core::dither::lut::Lut>, String> {
    use std::sync::{Arc, Mutex, OnceLock};
    type Cache = Mutex<HashMap<PathBuf, Arc<dither_core::dither::lut::Lut>>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if !refresh {
        if let Some(hit) = cache.lock().ok().and_then(|c| c.get(path).cloned()) {
            return Ok(hit);
        }
    }
    let is_cube = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("cube"))
        .unwrap_or(false);
    let table = if is_cube {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        dither_core::dither::lut::parse_cube(&text)?
    } else {
        let img = image::open(path).map_err(|e| e.to_string())?;
        dither_core::dither::lut::hald_to_lut(&Buffer::from_dynamic_image(&img))?
    };
    let table = Arc::new(table);
    if let Ok(mut c) = cache.lock() {
        c.insert(path.to_path_buf(), table.clone());
    }
    Ok(table)
}

/// Decode (via ffmpeg) and analyze an audio file into envelopes, cached by
/// path like LUTs so undo/redo and project reloads don't re-decode.
fn load_audio_envelope(
    path: &std::path::Path,
    refresh: bool,
) -> Result<std::sync::Arc<dither_core::dither::audio::AudioEnvelope>, String> {
    use std::sync::{Arc, Mutex, OnceLock};
    type Cache = Mutex<HashMap<PathBuf, Arc<dither_core::dither::audio::AudioEnvelope>>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if !refresh {
        if let Some(hit) = cache.lock().ok().and_then(|c| c.get(path).cloned()) {
            return Ok(hit);
        }
    }
    const SAMPLE_RATE: u32 = 22_050;
    let samples = crate::video::decode_audio_mono(path, SAMPLE_RATE)?;
    let env = Arc::new(dither_core::dither::audio::analyze(&samples, SAMPLE_RATE));
    if let Ok(mut c) = cache.lock() {
        c.insert(path.to_path_buf(), env.clone());
    }
    Ok(env)
}

/// The Color Ramp node's starting gradient: black -> hot magenta ->
/// pale cyan (a neon look that suits glowing dithers).
fn default_ramp_stops() -> Vec<(f32, [f32; 4])> {
    vec![
        (0.0, [0.0, 0.0, 0.0, 1.0]),
        (0.55, [0.85, 0.15, 0.6, 1.0]),
        (1.0, [0.6, 1.0, 1.0, 1.0]),
    ]
}

/// One-click gradient presets for the Color Ramp editor.
fn ramp_preset(name: &str) -> Vec<(f32, [f32; 4])> {
    match name {
        "Fire" => vec![
            (0.0, [0.0, 0.0, 0.0, 1.0]),
            (0.35, [0.6, 0.05, 0.0, 1.0]),
            (0.7, [1.0, 0.55, 0.0, 1.0]),
            (1.0, [1.0, 1.0, 0.75, 1.0]),
        ],
        "Ice" => vec![
            (0.0, [0.0, 0.02, 0.08, 1.0]),
            (0.5, [0.1, 0.35, 0.75, 1.0]),
            (1.0, [0.9, 0.98, 1.0, 1.0]),
        ],
        "Sepia" => vec![(0.0, [0.12, 0.07, 0.03, 1.0]), (1.0, [0.98, 0.9, 0.74, 1.0])],
        "Game Boy" => vec![
            (0.0, [0.06, 0.22, 0.06, 1.0]),
            (0.33, [0.19, 0.38, 0.19, 1.0]),
            (0.66, [0.55, 0.67, 0.06, 1.0]),
            (1.0, [0.61, 0.74, 0.06, 1.0]),
        ],
        "B&W" => vec![(0.0, [0.0, 0.0, 0.0, 1.0]), (1.0, [1.0, 1.0, 1.0, 1.0])],
        _ => default_ramp_stops(),
    }
}

/// Multi-stop gradient editor: a painted ramp bar with a draggable dot
/// per stop underneath. Click the bar to add a stop (it takes the color
/// already there), drag dots to move them, click a dot to select it and
/// recolor/reposition/remove it below. Returns `(changed, commit)` with
/// the same semantics as `curve_editor_ui`: during a drag the stops are
/// stored live but the graph only re-evaluates on release.
fn gradient_editor_ui(ui: &mut egui::Ui, salt: egui::Id, stops: &mut Vec<(f32, [f32; 4])>) -> (bool, bool) {
    use dither_core::dither::effects::{ramp_sample, sorted_stops};
    let mut changed = false;
    let mut commit = false;
    if stops.len() < 2 {
        *stops = default_ramp_stops();
        changed = true;
        commit = true;
    }

    let zf = node_zoom(ui);
    let width = 220.0_f32 * zf;
    let bar_h = 22.0_f32 * zf;
    let handle_h = 14.0_f32 * zf;
    let (rect, response) = ui.allocate_exact_size(egui::vec2(width, bar_h + handle_h), egui::Sense::click_and_drag());
    let bar = egui::Rect::from_min_size(rect.min, egui::vec2(width, bar_h));
    let painter = ui.painter_at(rect);
    let handle_pos = |p: f32| egui::pos2(bar.left() + p.clamp(0.0, 1.0) * width, bar.bottom() + handle_h * 0.5);

    // Stable ids (the widget's own id can shift between frames, which
    // reset the selected stop).
    let sel_id = salt.with("ramp_sel");
    let drag_id = salt.with("ramp_drag");
    let mut selected: usize = ui
        .memory(|m| m.data.get_temp::<usize>(sel_id))
        .unwrap_or(0)
        .min(stops.len() - 1);

    let pointer = response.interact_pointer_pos();
    if response.drag_started() || response.clicked() {
        if let Some(p) = pointer {
            let mut best: Option<usize> = None;
            let mut best_d = f32::MAX;
            for (i, (pos, _)) in stops.iter().enumerate() {
                let d = (handle_pos(*pos).x - p.x).abs();
                if d < best_d {
                    best_d = d;
                    best = Some(i);
                }
            }
            let near_handle = best_d <= 8.0 && p.y >= bar.bottom() - 2.0;
            if let (true, Some(i)) = (near_handle, best) {
                selected = i;
                if response.drag_started() {
                    ui.memory_mut(|m| m.data.insert_temp(drag_id, Some(i)));
                }
            } else if response.clicked() && bar.contains(p) {
                let t = ((p.x - bar.left()) / width).clamp(0.0, 1.0);
                let c = ramp_sample(&sorted_stops(stops), t);
                stops.push((t, c));
                selected = stops.len() - 1;
                changed = true;
                commit = true;
            }
        }
    }
    if response.dragged() {
        let grabbed: Option<usize> = ui.memory(|m| m.data.get_temp::<Option<usize>>(drag_id)).flatten();
        if let (Some(i), Some(p)) = (grabbed, pointer) {
            if i < stops.len() {
                stops[i].0 = ((p.x - bar.left()) / width).clamp(0.0, 1.0);
                changed = true;
            }
        }
    }
    if response.drag_stopped() {
        ui.memory_mut(|m| m.data.remove::<Option<usize>>(drag_id));
        changed = true;
        commit = true;
    }

    // Paint the ramp (from the up-to-date stops) and the handles.
    let sorted = sorted_stops(stops);
    let slices = 64;
    for i in 0..slices {
        let t0 = i as f32 / slices as f32;
        let t1 = (i + 1) as f32 / slices as f32;
        let c = ramp_sample(&sorted, (t0 + t1) * 0.5);
        let r = egui::Rect::from_min_max(
            egui::pos2(bar.left() + t0 * width, bar.top()),
            egui::pos2(bar.left() + t1 * width + 0.5, bar.bottom()),
        );
        painter.rect_filled(r, egui::CornerRadius::same(0), to_color32(c));
    }
    for (i, (pos, col)) in stops.iter().enumerate() {
        let stroke = if i == selected {
            egui::Stroke::new(2.0_f32, egui::Color32::WHITE)
        } else {
            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(120))
        };
        painter.circle(handle_pos(*pos), 5.0, to_color32(*col), stroke);
    }

    // Selected-stop controls.
    let mut remove = false;
    let mut rgba = to_color32(stops[selected].1);
    if color_field(ui, salt.with("stop_color"), &format!("stop {}", selected + 1), &mut rgba) {
        stops[selected].1 = from_color32(rgba);
        changed = true;
        commit = true;
    }
    ui.horizontal(|ui| {
        let mut p = stops[selected].0;
        if ui
            .add(egui::DragValue::new(&mut p).speed(0.005).range(0.0..=1.0).prefix("pos "))
            .changed()
        {
            stops[selected].0 = p;
            changed = true;
            commit = true;
        }
        if stops.len() > 2 && ui.small_button("Remove").clicked() {
            remove = true;
        }
    });
    if remove {
        stops.remove(selected);
        selected = selected.saturating_sub(1);
        changed = true;
        commit = true;
    }
    ui.horizontal_wrapped(|ui| {
        if ui.small_button("Reverse").clicked() {
            for st in stops.iter_mut() {
                st.0 = 1.0 - st.0;
            }
            changed = true;
            commit = true;
        }
        for name in ["Neon", "Fire", "Ice", "Sepia", "Game Boy", "B&W"] {
            if ui.small_button(name).clicked() {
                *stops = ramp_preset(name);
                selected = 0;
                changed = true;
                commit = true;
            }
        }
    });
    ui.label(egui::RichText::new("click bar to add · drag dots · click a dot to edit").small().weak());
    let selected = selected.min(stops.len().saturating_sub(1));
    ui.memory_mut(|m| m.data.insert_temp(sel_id, selected));

    (changed, commit)
}

fn curve_editor_ui(ui: &mut egui::Ui, points: &mut Vec<(f32, f32)>) -> (bool, bool) {
    let mut changed = false;
    if points.len() < 2 {
        *points = vec![(0.0, 0.0), (1.0, 1.0)];
        changed = true;
    }
    points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let (rect, response) = ui.allocate_exact_size(egui::vec2(220.0, 120.0) * node_zoom(ui), egui::Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    let border = egui::Color32::from_gray(70);
    painter.rect_filled(rect, egui::CornerRadius::same(2), egui::Color32::from_gray(24));
    // Border as four line segments (avoids rect_stroke's StrokeKind arg,
    // which differs across egui versions).
    let corners = [rect.left_top(), rect.right_top(), rect.right_bottom(), rect.left_bottom()];
    for i in 0..4 {
        painter.line_segment([corners[i], corners[(i + 1) % 4]], egui::Stroke::new(1.0_f32, border));
    }
    // Grid.
    for i in 1..4 {
        let f = i as f32 / 4.0;
        let x = rect.left() + f * rect.width();
        let y = rect.top() + f * rect.height();
        painter.line_segment(
            [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
            egui::Stroke::new(0.5_f32, egui::Color32::from_gray(45)),
        );
        painter.line_segment(
            [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
            egui::Stroke::new(0.5_f32, egui::Color32::from_gray(45)),
        );
    }

    let to_screen = |t: f32, v: f32| {
        egui::pos2(
            rect.left() + t.clamp(0.0, 1.0) * rect.width(),
            rect.bottom() - v.clamp(0.0, 1.0) * rect.height(),
        )
    };
    let to_norm = |p: egui::Pos2| {
        (
            ((p.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0),
            ((rect.bottom() - p.y) / rect.height().max(1.0)).clamp(0.0, 1.0),
        )
    };

    // Which point is being dragged is locked in at drag-start and kept
    // for the whole gesture (stored in egui memory keyed by this widget's
    // id). Re-picking the nearest point every frame is what made dragging
    // feel like it "let go" -- once the reevaluate lagged a frame, the
    // pointer could be closer to a different point (or beyond the 24px
    // threshold) and the grab was lost. `commit` stays false during the
    // drag so we don't run a full graph reevaluation on every sub-pixel
    // move (the real cause of the freezing); it flips true once, on
    // release, so the effect updates exactly once when you let go.
    let drag_id = response.id.with("curve_drag");
    let mut commit = false;

    if response.drag_started() {
        if let Some(pos) = response.interact_pointer_pos() {
            let mut nearest = 0usize;
            let mut best = f32::INFINITY;
            for (i, &(t, v)) in points.iter().enumerate() {
                let d = to_screen(t, v).distance(pos);
                if d < best {
                    best = d;
                    nearest = i;
                }
            }
            let grabbed = if best < 24.0 { Some(nearest) } else { None };
            ui.memory_mut(|m| m.data.insert_temp(drag_id, grabbed));
        }
    }

    if response.dragged() {
        let grabbed: Option<usize> = ui.memory(|m| m.data.get_temp::<Option<usize>>(drag_id)).flatten();
        if let (Some(idx), Some(pos)) = (grabbed, response.interact_pointer_pos()) {
            if idx < points.len() {
                let (nt, nv) = to_norm(pos);
                let last = points.len() - 1;
                let t = if idx == 0 {
                    0.0
                } else if idx == last {
                    1.0
                } else {
                    nt
                };
                points[idx] = (t, nv);
                changed = true;
            }
        }
    }

    if response.drag_stopped() {
        ui.memory_mut(|m| m.data.remove::<Option<usize>>(drag_id));
        // One final commit so the graph reevaluates once, at the end.
        changed = true;
        commit = true;
    }

    // Double-click empty space to add a point.
    if response.double_clicked() {
        if let Some(pos) = response.interact_pointer_pos() {
            let (t, v) = to_norm(pos);
            points.push((t.clamp(0.01, 0.99), v));
            changed = true;
            commit = true;
        }
    }
    if changed {
        points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    }

    // Curve line + point handles.
    let screen: Vec<egui::Pos2> = points.iter().map(|&(t, v)| to_screen(t, v)).collect();
    for w in screen.windows(2) {
        painter.line_segment([w[0], w[1]], egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(120, 200, 255)));
    }
    for sp in &screen {
        painter.circle_filled(*sp, 3.5, egui::Color32::from_rgb(255, 220, 120));
    }

    ui.horizontal(|ui| {
        if ui.small_button("Reset").clicked() {
            *points = vec![(0.0, 0.0), (1.0, 1.0)];
            changed = true;
            commit = true;
        }
        ui.label(egui::RichText::new("drag points · double-click to add").small().weak());
    });

    // Any first-frame normalization (points < 2) should commit too.
    if changed && !response.dragged() {
        commit = true;
    }

    (changed, commit)
}

fn modulation_drawer_ui(
    show: bool,
    ui: &mut egui::Ui,
    node_id: ene::NodeId,
    params: &[(&str, &str)],
    responses: &mut Vec<ene::NodeResponse<EditorResponse, EditorNodeData>>,
) {
    let header = if show {
        "v Modulation inputs (hide)"
    } else {
        "> Modulation inputs (show)"
    };
    if ui.button(header).clicked() {
        responses.push(ene::NodeResponse::User(EditorResponse::ToggleModulation(node_id, !show)));
    }
    if show {
        for (param, port) in params {
            ui.label(egui::RichText::new(format!("{param} <- {port}")).small().weak());
        }
    }
}

/// `[r, g, b, a]` in `0.0..=1.0` (the wire/param representation shared
/// with `dgraph::Value::Color`) <-> `egui::Color32` (what the color
/// picker widget needs). Kept as free functions rather than a `From`
/// impl since `Color32` is a foreign type.
/// Colour editing inside a node without a popup: egui's colour-button
/// popup doesn't work reliably on the node canvas (it closed or dropped the
/// edit). Click the swatch to open an inline picker below it; there's also
/// a hex field and a row of quick colours.
fn color_field(ui: &mut egui::Ui, salt: impl std::hash::Hash, label: &str, c: &mut egui::Color32) -> bool {
    let id = egui::Id::new(("color_field", salt));
    let hex_id = id.with("hex");
    let mut open = ui.memory(|m| m.data.get_temp::<bool>(id)).unwrap_or(false);
    let mut changed = false;
    let zf = node_zoom(ui);
    ui.horizontal(|ui| {
        let (r, resp) = ui.allocate_exact_size(egui::vec2(34.0, 18.0) * zf, egui::Sense::click());
        ui.painter().rect_filled(r, egui::CornerRadius::same(3), *c);
        let edge = if open { egui::Color32::WHITE } else { egui::Color32::from_gray(90) };
        ui.painter().rect_stroke(r, egui::CornerRadius::same(3), egui::Stroke::new(1.0_f32, edge), egui::StrokeKind::Inside);
        if resp.on_hover_text("Click to pick a colour").clicked() {
            open = !open;
        }
        if !label.is_empty() {
            ui.label(label);
        }
        let current = format!("#{:02X}{:02X}{:02X}", c.r(), c.g(), c.b());
        let mut hex = ui.memory(|m| m.data.get_temp::<String>(hex_id)).unwrap_or(current);
        let te = ui.add(egui::TextEdit::singleline(&mut hex).desired_width(64.0 * zf).font(egui::TextStyle::Monospace));
        if te.changed() {
            let h = hex.trim().trim_start_matches('#');
            if h.len() == 6 {
                if let Ok(v) = u32::from_str_radix(h, 16) {
                    *c = egui::Color32::from_rgb((v >> 16) as u8, (v >> 8) as u8, v as u8);
                    changed = true;
                }
            }
        }
        if te.has_focus() {
            ui.memory_mut(|m| m.data.insert_temp(hex_id, hex));
        } else {
            ui.memory_mut(|m| m.data.remove::<String>(hex_id));
        }
    });
    if open {
        changed |= egui::color_picker::color_picker_color32(ui, c, egui::color_picker::Alpha::Opaque);
        ui.horizontal_wrapped(|ui| {
            const QUICK: [[u8; 3]; 12] = [
                [0, 0, 0], [255, 255, 255], [128, 128, 128], [230, 57, 70], [255, 122, 47], [242, 193, 78],
                [182, 242, 58], [47, 214, 232], [61, 123, 255], [138, 92, 255], [255, 63, 164], [15, 56, 15],
            ];
            for q in QUICK {
                let col = egui::Color32::from_rgb(q[0], q[1], q[2]);
                let (r, resp) = ui.allocate_exact_size(egui::vec2(14.0, 14.0) * zf, egui::Sense::click());
                ui.painter().rect_filled(r, egui::CornerRadius::same(2), col);
                if resp.clicked() {
                    *c = col;
                    changed = true;
                }
            }
        });
    }
    ui.memory_mut(|m| m.data.insert_temp(id, open));
    changed
}

fn to_color32(c: [f32; 4]) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(
        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

const COMPOSITE_MODES: [CompositeMode; 7] = [
    CompositeMode::Add,
    CompositeMode::Multiply,
    CompositeMode::Screen,
    CompositeMode::Difference,
    CompositeMode::Max,
    CompositeMode::Min,
    CompositeMode::Average,
];

fn composite_mode_label(mode: CompositeMode) -> &'static str {
    match mode {
        CompositeMode::Add => "Add",
        CompositeMode::Multiply => "Multiply",
        CompositeMode::Screen => "Screen",
        CompositeMode::Difference => "Difference",
        CompositeMode::Max => "Max",
        CompositeMode::Min => "Min",
        CompositeMode::Average => "Average",
    }
}

const FLIP_ROTATE_MODES: [FlipRotateMode; 6] = [
    FlipRotateMode::None,
    FlipRotateMode::FlipHorizontal,
    FlipRotateMode::FlipVertical,
    FlipRotateMode::Rotate90,
    FlipRotateMode::Rotate180,
    FlipRotateMode::Rotate270,
];

fn flip_rotate_label(mode: FlipRotateMode) -> &'static str {
    match mode {
        FlipRotateMode::None => "None",
        FlipRotateMode::FlipHorizontal => "Flip Horizontal",
        FlipRotateMode::FlipVertical => "Flip Vertical",
        FlipRotateMode::Rotate90 => "Rotate 90",
        FlipRotateMode::Rotate180 => "Rotate 180",
        FlipRotateMode::Rotate270 => "Rotate 270",
    }
}

fn from_color32(c: egui::Color32) -> [f32; 4] {
    [
        c.r() as f32 / 255.0,
        c.g() as f32 / 255.0,
        c.b() as f32 / 255.0,
        c.a() as f32 / 255.0,
    ]
}

/// Same color a port's wire would have on the real canvas, inferred from
/// its name (every port in this editor follows the naming convention
/// `image`/`a`/`b` = Image, `pattern` = Pattern, `color`/`shadow`/
/// `highlight` = Color -- see every `ports()` entry above). Used by the
/// Node Library's mockup cards so a port's dot color there matches what
/// it'll actually plug into.
fn port_color(name: &str) -> egui::Color32 {
    match name {
        "pattern" => egui::Color32::from_rgb(255, 170, 90),
        "color" | "shadow" | "highlight" => egui::Color32::from_rgb(230, 110, 200),
        "value" | "mix_input" | "strength_input" => egui::Color32::from_rgb(140, 220, 120),
        "palette" => egui::Color32::from_rgb(230, 200, 60),
        _ => egui::Color32::from_rgb(110, 170, 255),
    }
}

/// Every carousel card is forced to this exact footprint (see
/// `node_mockup_card`'s doc comment for why) -- tall enough for the
/// title strip plus up to 3 port rows on each side (the most any single
/// node has, e.g. Duotone's 3 inputs), with the rest scrolling inside a
/// capped-height inner area rather than growing the card further.
const CARD_SIZE: egui::Vec2 = egui::vec2(210.0, 92.0);
const CARD_PORT_ROWS_SHOWN: usize = 3;

/// Renders `template` as a small stand-in for how it actually looks once
/// placed on the canvas: a tinted title strip plus its real input/output
/// port names next to color-matched dots (same colors `port_color`/the
/// real wires use) -- so browsing the Node Library shows roughly the
/// same shape and connections a node has before it's ever placed.
///
/// Every card is pinned to a fixed `CARD_SIZE` instead of sizing itself
/// to content. Previously this let the tallest content decide the
/// card's height, and the Image Input card (first in the list, laid out
/// before the panel's available width had settled on the very first
/// frame) ended up rendered far taller than every other card. Rather
/// than chase that specific layout-timing issue blind, giving every
/// card the same fixed footprint sidesteps the whole class of bug: no
/// card's size can depend on its content, its position in the list, or
/// which frame it's drawn on. Port lists longer than
/// `CARD_PORT_ROWS_SHOWN` are truncated with a "+N more" marker instead
/// of growing the card, and the description text (which varies a lot in
/// length) moved to a hover tooltip on the whole card rather than being
/// shown inline at all.
fn node_mockup_card(ui: &mut egui::Ui, template: EditorNodeTemplate, inputs: &[&str], outputs: &[&str]) {
    let accent = outputs
        .first()
        .or(inputs.first())
        .map(|p| port_color(p))
        .unwrap_or(egui::Color32::GRAY);
    let title_fill = egui::Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 60);

    let (rect, response) = ui.allocate_exact_size(CARD_SIZE, egui::Sense::hover());
    let mut card_ui = ui.new_child(egui::UiBuilder::new().max_rect(rect).layout(*ui.layout()));
    let card_ui = &mut card_ui;

    egui::Frame::group(card_ui.style())
        .show(card_ui, |ui| {
            ui.set_width(CARD_SIZE.x - 12.0);
            ui.set_height(CARD_SIZE.y - 12.0);

            egui::Frame::default().fill(title_fill).inner_margin(4.0).show(ui, |ui| {
                ui.strong(template.label());
            });

            ui.add_space(2.0);
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    if inputs.is_empty() {
                        ui.small("(no inputs)");
                    }
                    for &name in inputs.iter().take(CARD_PORT_ROWS_SHOWN) {
                        ui.horizontal(|ui| {
                            ui.colored_label(port_color(name), "\u{25cf}");
                            ui.small(name);
                        });
                    }
                    if inputs.len() > CARD_PORT_ROWS_SHOWN {
                        ui.small(format!("+{} more", inputs.len() - CARD_PORT_ROWS_SHOWN));
                    }
                });
                ui.separator();
                ui.vertical(|ui| {
                    if outputs.is_empty() {
                        ui.small("(no outputs)");
                    }
                    for &name in outputs.iter().take(CARD_PORT_ROWS_SHOWN) {
                        ui.horizontal(|ui| {
                            ui.small(name);
                            ui.colored_label(port_color(name), "\u{25cf}");
                        });
                    }
                    if outputs.len() > CARD_PORT_ROWS_SHOWN {
                        ui.small(format!("+{} more", outputs.len() - CARD_PORT_ROWS_SHOWN));
                    }
                });
            });
        });

    response.on_hover_text(template.description());
}

pub(crate) fn fit_within(size: egui::Vec2, bounds: egui::Vec2) -> egui::Vec2 {
    if size.x <= 0.0 || size.y <= 0.0 || bounds.x <= 0.0 || bounds.y <= 0.0 {
        return size;
    }
    let scale = (bounds.x / size.x).min(bounds.y / size.y).min(1.0);
    size * scale
}
