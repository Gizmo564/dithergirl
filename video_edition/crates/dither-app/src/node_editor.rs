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
use std::collections::HashMap;
use std::path::PathBuf;

use dither_core::dither::composite::CompositeMode;
use dither_core::dither::error_diffusion;
use dither_core::dither::filters::FlipRotateMode;
use dither_core::{Buffer, Preset};
use dither_graph as dgraph;
use egui_node_editor as ene;
use serde::{Deserialize, Serialize};

use crate::project::{ProjectConnection, ProjectFile, ProjectNode};
// `NodeTemplateTrait` provides `node_graph_label`/`user_data`/`build_node`,
// which `add_node_from_template` below calls directly on an
// `EditorNodeTemplate` value (outside of any context where the trait is
// already in scope via `ene::` qualification) -- needs an explicit import.
use egui_node_editor::NodeTemplateTrait;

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
}

impl EditorDataType {
    pub const ALL: [EditorDataType; 6] = [
        EditorDataType::Image,
        EditorDataType::Pattern,
        EditorDataType::Color,
        EditorDataType::Scalar,
        EditorDataType::Palette,
        EditorDataType::Modulation,
    ];

    fn label(&self) -> &'static str {
        match self {
            EditorDataType::Image => "Image",
            EditorDataType::Pattern => "Pattern",
            EditorDataType::Color => "Color",
            EditorDataType::Scalar => "Scalar",
            EditorDataType::Palette => "Palette",
            EditorDataType::Modulation => "Modulation",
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
        }
    }
}

pub struct EditorUserState;

impl ene::DataTypeTrait<EditorUserState> for EditorDataType {
    fn data_type_color(&self, _user_state: &mut EditorUserState) -> egui::Color32 {
        match self {
            EditorDataType::Image => egui::Color32::from_rgb(110, 170, 255),
            EditorDataType::Pattern => egui::Color32::from_rgb(255, 170, 90),
            EditorDataType::Color => egui::Color32::from_rgb(230, 110, 200),
            EditorDataType::Scalar => egui::Color32::from_rgb(140, 220, 120),
            EditorDataType::Palette => egui::Color32::from_rgb(230, 200, 60),
            EditorDataType::Modulation => egui::Color32::from_rgb(180, 130, 255),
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
}

impl KernelChoice {
    pub const ALL: [KernelChoice; 5] = [
        KernelChoice::FloydSteinberg,
        KernelChoice::Atkinson,
        KernelChoice::JarvisJudiceNinke,
        KernelChoice::Stucki,
        KernelChoice::Sierra,
    ];

    fn label(&self) -> &'static str {
        match self {
            KernelChoice::FloydSteinberg => "Floyd-Steinberg",
            KernelChoice::Atkinson => "Atkinson",
            KernelChoice::JarvisJudiceNinke => "Jarvis-Judice-Ninke",
            KernelChoice::Stucki => "Stucki",
            KernelChoice::Sierra => "Sierra",
        }
    }

    fn kernel(&self) -> error_diffusion::Kernel {
        match self {
            KernelChoice::FloydSteinberg => error_diffusion::FLOYD_STEINBERG,
            KernelChoice::Atkinson => error_diffusion::ATKINSON,
            KernelChoice::JarvisJudiceNinke => error_diffusion::JARVIS_JUDICE_NINKE,
            KernelChoice::Stucki => error_diffusion::STUCKI,
            KernelChoice::Sierra => error_diffusion::SIERRA,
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
}

impl EditorNodeTemplate {
    pub const ALL: [EditorNodeTemplate; 76] = [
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
    ];

    fn label(&self) -> &'static str {
        match self {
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
            EditorNodeTemplate::PerspectiveSkew => "Perspective Skew",
            EditorNodeTemplate::SliceGlitch => "Slice Glitch",
            EditorNodeTemplate::BitCrush => "Bit Crush",
            EditorNodeTemplate::VoronoiCells => "Voronoi Cells",
            EditorNodeTemplate::Crop => "Crop",
            EditorNodeTemplate::Tile => "Tile",
            EditorNodeTemplate::Levels => "Levels",
            EditorNodeTemplate::ThresholdHard => "Threshold (Hard)",
            EditorNodeTemplate::Emboss => "Emboss",
            EditorNodeTemplate::Convert => "Convert",
        }
    }

    /// One-line description shown in the Node Library panel, so a node's
    /// purpose is visible before it's dragged onto the canvas.
    fn description(&self) -> &'static str {
        match self {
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
            EditorNodeTemplate::PerspectiveSkew => "Single-parameter keystone perspective skew.",
            EditorNodeTemplate::SliceGlitch => "Randomly offsets horizontal bands (slice glitch look).",
            EditorNodeTemplate::BitCrush => "Bit-mask color depth reduction (harsh banding).",
            EditorNodeTemplate::VoronoiCells => "Nearest-seed Voronoi cell mosaic (stained-glass look).",
            EditorNodeTemplate::Crop => "Crops to a normalized rectangle.",
            EditorNodeTemplate::Tile => "Repeats the image into a larger tiled canvas.",
            EditorNodeTemplate::Levels => "Black-point/white-point/gamma remap.",
            EditorNodeTemplate::ThresholdHard => "Hard luminance cutoff to black/white, no dithering.",
            EditorNodeTemplate::Emboss => "Directional edge-relief filter (carved-look).",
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
            EditorNodeTemplate::ImageInput => (&[], &["image"]),
            EditorNodeTemplate::Grayscale => (&["image"], &["image"]),
            EditorNodeTemplate::BayerPattern => (&[], &["pattern"]),
            EditorNodeTemplate::OrderedDither => (&["image", "pattern"], &["image"]),
            EditorNodeTemplate::ErrorDiffusion => (&["image"], &["image"]),
            EditorNodeTemplate::RandomThreshold => (&["image"], &["image"]),
            EditorNodeTemplate::ModulatedDiffuse => (&["image", "mod_line", "mod_warp"], &["image"]),
            EditorNodeTemplate::Invert => (&["image"], &["image"]),
            EditorNodeTemplate::Downscale => (&["image"], &["image"]),
            EditorNodeTemplate::UpscaleNearest => (&["image"], &["image"]),
            EditorNodeTemplate::Blend => (&["a", "b", "mix_input"], &["image"]),
            EditorNodeTemplate::Quantize => (&["image"], &["image"]),
            EditorNodeTemplate::ClusteredDotPattern => (&[], &["pattern"]),
            EditorNodeTemplate::MathExpr => (&["image"], &["image"]),
            EditorNodeTemplate::SolidColor => (&[], &["color"]),
            EditorNodeTemplate::SampleColor => (&["image"], &["color"]),
            EditorNodeTemplate::Duotone => (&["image", "shadow", "highlight"], &["image"]),
            EditorNodeTemplate::ColorGrid => (&["image", "mod_mix", "mod_opacity"], &["image"]),
            EditorNodeTemplate::Mask => (&["a", "b", "mask"], &["image"]),
            EditorNodeTemplate::ChannelShift => (&["image"], &["image"]),
            EditorNodeTemplate::PixelSort => (&["image"], &["image"]),
            EditorNodeTemplate::BlockDisplace => (&["image"], &["image"]),
            EditorNodeTemplate::NoiseOverlay => (&["image", "modulation"], &["image"]),
            EditorNodeTemplate::ImageOutput => (&["image"], &[]),
            EditorNodeTemplate::Split => (&["image"], &["out_a", "out_b"]),
            EditorNodeTemplate::Composite => (&["a", "b"], &["image"]),
            EditorNodeTemplate::Blur => (&["image"], &["image"]),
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
            EditorNodeTemplate::DisplaceImage => (&["image", "map"], &["image"]),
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
            EditorNodeTemplate::Mosaic => (&["image"], &["image"]),
            EditorNodeTemplate::Kuwahara => (&["image"], &["image"]),
            EditorNodeTemplate::PinchBulge => (&["image", "modulation"], &["image"]),
            EditorNodeTemplate::Ripple => (&["image", "modulation"], &["image"]),
            EditorNodeTemplate::Sensor => (&["image"], &["modulation", "image"]),
            EditorNodeTemplate::SensorAdjust => (&["modulation"], &["modulation"]),
            EditorNodeTemplate::Monitor => (&["modulation"], &["modulation"]),
            EditorNodeTemplate::Field => (&[], &["modulation"]),
            EditorNodeTemplate::ModMath => (&["a", "b"], &["modulation"]),
            EditorNodeTemplate::PerspectiveSkew => (&["image"], &["image"]),
            EditorNodeTemplate::SliceGlitch => (&["image"], &["image"]),
            EditorNodeTemplate::BitCrush => (&["image", "mod_bits"], &["image"]),
            EditorNodeTemplate::VoronoiCells => (&["image"], &["image"]),
            EditorNodeTemplate::Crop => (&["image"], &["image"]),
            EditorNodeTemplate::Tile => (&["image"], &["image"]),
            EditorNodeTemplate::Levels => (&["image", "mod_black", "mod_white", "mod_gamma"], &["image"]),
            EditorNodeTemplate::ThresholdHard => (&["image", "modulation"], &["image"]),
            EditorNodeTemplate::Emboss => (&["image", "mod_strength"], &["image"]),
            // Port names stay fixed ("input"/"output") even though their
            // *types* are chosen at runtime via dropdowns -- see
            // `retype_input_port`/`retype_output_port`.
            EditorNodeTemplate::Convert => (&["input"], &["output"]),
        }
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
            T::Sensor | T::SensorAdjust | T::Monitor | T::Field | T::ModMath => C::Modulation,
            T::Blend | T::Composite | T::Mask | T::Split | T::MathExpr => C::Combine,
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
    Utility,
    Output,
}

impl NodeCategory {
    /// Display order in the Node Library panel.
    pub const ALL: [NodeCategory; 12] = [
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
            NodeCategory::Utility => "Utility",
            NodeCategory::Output => "Output",
        }
    }
}

#[derive(Clone, Debug)]
pub struct EditorNodeData {
    pub template: EditorNodeTemplate,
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
}

/// Custom events bubbled up from a node's inline UI (button clicks,
/// dropdown changes) that the editor screen needs to react to outside
/// of the node-drawing code itself -- e.g. opening a native file dialog
/// isn't something `bottom_ui` can safely do while mid-draw.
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

    fn bottom_ui(
        &self,
        ui: &mut egui::Ui,
        node_id: ene::NodeId,
        _graph: &ene::Graph<EditorNodeData, EditorDataType, EditorValueType>,
        _user_state: &mut EditorUserState,
    ) -> Vec<ene::NodeResponse<EditorResponse, EditorNodeData>> {
        let mut responses = Vec::new();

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
                        .desired_width(220.0)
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
                if ui.color_edit_button_srgba(&mut color).changed() {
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

                ui.horizontal(|ui| {
                    ui.label("Shadow");
                    changed |= ui.color_edit_button_srgba(&mut shadow).changed();
                    ui.label("Highlight");
                    changed |= ui.color_edit_button_srgba(&mut highlight).changed();
                });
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
                ui.horizontal(|ui| {
                    changed |= ui.color_edit_button_srgba(&mut color_a).changed();
                    changed |= ui.color_edit_button_srgba(&mut color_b).changed();
                });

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
                ui.horizontal(|ui| {
                    changed |= ui.color_edit_button_srgba(&mut color_a).changed();
                    changed |= ui.color_edit_button_srgba(&mut color_b).changed();
                });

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
                ui.horizontal(|ui| {
                    changed |= ui.color_edit_button_srgba(&mut color_a).changed();
                    changed |= ui.color_edit_button_srgba(&mut color_b).changed();
                });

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
                        .desired_width(220.0)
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
            EditorNodeTemplate::PinchBulge | EditorNodeTemplate::Ripple => {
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
            EditorNodeTemplate::Checkerboard | EditorNodeTemplate::Gradient | EditorNodeTemplate::Bars => {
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
    }
}

pub struct AllEditorNodeTemplates;

impl ene::NodeTemplateIter for AllEditorNodeTemplates {
    type Item = EditorNodeTemplate;

    fn all_kinds(&self) -> Vec<EditorNodeTemplate> {
        EditorNodeTemplate::ALL.to_vec()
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
    last_result: Option<Buffer>,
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
    /// work on. See the Video panel in `ui` and `render_video`.
    video_session: Option<crate::video::VideoSession>,
    video_input_path: Option<PathBuf>,
    video_frame: usize,
}

impl NodeEditorScreen {
    pub fn new() -> Self {
        Self {
            state: ene::GraphEditorState::new(1.0),
            user_state: EditorUserState,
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
            gpu: crate::gpu::GpuContext::new(),
            gpu_enabled: true,
            preview_downscale: 1,
            video_session: None,
            video_input_path: None,
            video_frame: 0,
        }
    }

    /// The active output's last successfully evaluated image, if any.
    /// Used by `DitherApp` to share this graph's evaluation as the
    /// single source of truth for both the Node Editor tab's preview
    /// and the Presets tab's preview/export (Phase 4 unification).
    pub fn last_result(&self) -> Option<&Buffer> {
        self.last_result.as_ref()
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
        if let Some((_, node)) = self
            .state
            .graph
            .nodes
            .iter_mut()
            .find(|(_, node)| node.user_data.template == EditorNodeTemplate::ImageInput)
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
        self.last_result.clone()
    }

    /// Video mode (16d): extract `path`'s frames via ffmpeg and load the
    /// first one as the graph's source, so the user can build a look on a
    /// real frame and then render the whole clip. Any previous video
    /// session's scratch files are cleaned up first. Errors surface in
    /// the status line rather than crashing.
    pub fn load_video(&mut self, ctx: &egui::Context, path: PathBuf) {
        match crate::video::load(&path) {
            Ok(session) => {
                if let Some(prev) = self.video_session.take() {
                    crate::video::cleanup(&prev.work);
                }
                let count = session.frames.len();
                let first = session.frames.first().cloned();
                self.video_session = Some(session);
                self.video_input_path = Some(path);
                self.video_frame = 0;
                if let Some(frame) = first {
                    self.load_working_frame_path(ctx, &frame);
                }
                self.status =
                    format!("Loaded video ({count} frames). Set up the graph on this frame, then click \"Render Video\".");
            }
            Err(e) => self.status = e,
        }
    }

    /// Switch which extracted frame is loaded as the working source.
    pub fn set_working_frame(&mut self, ctx: &egui::Context, idx: usize) {
        let Some(frame) = self.video_session.as_ref().and_then(|s| s.frames.get(idx).cloned()) else {
            return;
        };
        self.video_frame = idx;
        self.load_working_frame_path(ctx, &frame);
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

    /// Render the current graph over every frame of the loaded video and
    /// re-encode to `output` (audio copied from the source). Blocks until
    /// done -- fine for a first version; the status line reports the
    /// result. Returns the number of frames processed. Restores the
    /// working-frame preview afterward so the editor looks unchanged.
    pub fn render_video(&mut self, ctx: &egui::Context, output: &std::path::Path) -> Result<usize, String> {
        let (work, fps, frames) = match &self.video_session {
            Some(s) => (s.work.clone(), s.fps.clone(), s.frames.clone()),
            None => return Err("No video loaded.".to_owned()),
        };
        let input = self
            .video_input_path
            .clone()
            .ok_or_else(|| "No source video path.".to_owned())?;
        let out_dir = work.join("out");
        std::fs::create_dir_all(&out_dir).map_err(|e| format!("creating output-frames directory: {e}"))?;

        let total = frames.len();
        for (i, frame) in frames.iter().enumerate() {
            let img = image::open(frame).map_err(|e| format!("reading frame {}: {e}", i + 1))?;
            self.set_primary_source_image(Buffer::from_dynamic_image(&img));
            let result = self.render_full(ctx).ok_or_else(|| {
                format!(
                    "frame {} of {total} didn't render to an image -- check the graph for a missing wire \
                     or an active output that isn't an image.",
                    i + 1
                )
            })?;
            result
                .to_rgba_image()
                .save(out_dir.join(format!("out_{:06}.png", i + 1)))
                .map_err(|e| format!("writing processed frame: {e}"))?;
        }

        crate::video::encode(&out_dir, &fps, &input, output)?;

        // Restore the frame the user was working on.
        if let Some(frame) = frames.get(self.video_frame).cloned() {
            self.load_working_frame_path(ctx, &frame);
        }
        Ok(total)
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
        self.state = ene::GraphEditorState::new(1.0);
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
        let mut scratch_state = EditorUserState;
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
        let mut id_index: HashMap<ene::NodeId, usize> = HashMap::new();
        let mut ordered_ids: Vec<ene::NodeId> = Vec::new();
        for (editor_id, _node) in self.state.graph.nodes.iter() {
            id_index.insert(editor_id, ordered_ids.len());
            ordered_ids.push(editor_id);
        }

        let mut nodes = Vec::with_capacity(ordered_ids.len());
        let mut connections = Vec::new();

        for (idx, &editor_id) in ordered_ids.iter().enumerate() {
            let node = &self.state.graph.nodes[editor_id];
            let data = &node.user_data;
            // `node_positions` is keyed the same slotmap-ID way as
            // `graph.nodes`/`graph.outputs` elsewhere in this file (both
            // confirmed to index by owned `NodeId`, not `&NodeId`, in
            // `connect()`/`resolve_input()`), so `get` takes `editor_id`
            // by value here too.
            let pos = self
                .state
                .node_positions
                .get(editor_id)
                .copied()
                .unwrap_or(egui::pos2(0.0, 0.0));

            nodes.push(ProjectNode {
                id: idx,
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
            });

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

        let project = ProjectFile {
            version: ProjectFile::CURRENT_VERSION,
            source_image_path,
            active_output,
            nodes,
            connections,
        };

        let json = serde_json::to_string_pretty(&project)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        std::fs::write(path, json)
    }

    /// Load a `ProjectFile` from `path`, replacing the current graph.
    /// Returns the project's source image path (if any) on success, so
    /// the caller (`DitherApp`) can keep its own Presets-mode state in
    /// sync -- see `primary_source_image` for the pixel data itself.
    pub fn load_project(&mut self, ctx: &egui::Context, path: &std::path::Path) -> Result<Option<PathBuf>, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let project: ProjectFile = serde_json::from_str(&text).map_err(|e| e.to_string())?;

        if project.version != ProjectFile::CURRENT_VERSION {
            return Err(format!(
                "Unsupported project file version {} (this build supports version {})",
                project.version,
                ProjectFile::CURRENT_VERSION
            ));
        }

        self.state = ene::GraphEditorState::new(1.0);
        self.active_output = None;
        self.result_texture = None;
        self.last_result = None;

        let mut id_by_local: HashMap<usize, ene::NodeId> = HashMap::new();

        for pnode in &project.nodes {
            let node_id = self.add_node_from_template(pnode.template, egui::pos2(pnode.x, pnode.y));
            if let Some(node) = self.state.graph.nodes.get_mut(node_id) {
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

        for conn in &project.connections {
            let (Some(&from_id), Some(&to_id)) =
                (id_by_local.get(&conn.from_node), id_by_local.get(&conn.to_node))
            else {
                continue;
            };
            self.connect(from_id, &conn.from_port, to_id, &conn.to_port);
        }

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

        self.active_output = project.active_output.and_then(|idx| id_by_local.get(&idx).copied());

        self.status = format!("Loaded project from {}", path.display());
        // Full resolution on load so the shared `self.result` is export-
        // quality; interactive edits afterward use the preview downscale.
        self.reevaluate_scaled(ctx, 1);

        Ok(project.source_image_path)
    }

    pub fn ui(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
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
        egui::Panel::top("node_editor_toolbar").show_inside(ui, |ui| {
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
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
                    ui.separator();
                    if ui.button("Clean Up").clicked() {
                        self.clean_up_layout();
                    }
                    ui.separator();
                    // Phase 5: GPU acceleration toggle. Only Ordered
                    // Dither currently has a GPU path (see
                    // `dither_graph::gpu::GpuAccelerator` and
                    // `crate::gpu::GpuContext`) -- every other node
                    // always runs on the CPU regardless of this
                    // setting. Disabled/unchecked automatically if no
                    // GPU adapter was available at startup.
                    ui.add_enabled_ui(self.gpu.is_some(), |ui| {
                        ui.checkbox(&mut self.gpu_enabled, "GPU acceleration");
                    });
                });
                ui.label(
                    egui::RichText::new(
                        "Drag-to-pan: hold Ctrl (or Option/Alt) and left-drag on empty canvas -- \
                         handled directly by this app rather than the library's own middle-mouse-\
                         only pan, so it works on a trackpad. You may briefly see a selection-box \
                         outline flash while dragging (a side effect of not being able to suppress \
                         the library's own left-drag handling); nothing gets selected/moved by it. \
                         Scroll-to-zoom works normally. \"Clean Up\" auto-arranges nodes left-to-\
                         right by their connections. \"GPU acceleration\" (Phase 5, started) speeds \
                         up Ordered Dither specifically when a GPU is available -- every other node \
                         always runs on the CPU either way, and results are identical regardless of \
                         this setting.",
                    )
                    .small()
                    .weak(),
                );
            });
        });

        egui::Panel::bottom("node_editor_status").show_inside(ui, |ui| {
            ui.label(&self.status);
        });

        // The "node carousel": every node template, rendered as a small
        // mockup of what it looks like on the canvas (a colored title
        // strip + its actual input/output port names with the same dot
        // colors the real wires use), each draggable straight onto the
        // canvas -- or click "Add" as a non-drag fallback. This is meant
        // to answer "what does this node look like and connect to"
        // before you commit to placing it, the same question the old
        // plain-text list answered with words instead of a look-alike.
        let mut to_add: Option<EditorNodeTemplate> = None;
        egui::Panel::left("node_library")
            .min_size(230.0)
            .show_inside(ui, |ui| {
                ui.heading("Node Library");
                ui.label(
                    egui::RichText::new("Drag a node onto the canvas, or click Add.")
                        .small()
                        .weak(),
                );
                ui.separator();

                egui::ScrollArea::vertical().show(ui, |ui| {
                    // Grouped into collapsible category sections rather
                    // than one flat list -- see `NodeCategory`. Each
                    // section is open by default so nothing is hidden on
                    // first view; egui remembers per-header collapse state
                    // by id across frames. Sources/Dither/Combine stay
                    // near the top so the panel reads roughly as a
                    // pipeline from input to output.
                    for category in NodeCategory::ALL {
                        let members: Vec<EditorNodeTemplate> = EditorNodeTemplate::ALL
                            .into_iter()
                            .filter(|t| t.category() == category)
                            .collect();
                        if members.is_empty() {
                            continue;
                        }
                        egui::CollapsingHeader::new(
                            egui::RichText::new(category.label()).strong(),
                        )
                        .id_salt(("node_library_category", category))
                        .default_open(true)
                        .show(ui, |ui| {
                            for template in members {
                                let (inputs, outputs) = template.ports();
                                let item_id = egui::Id::new(("node_library_card", template));

                                let drag_response = ui.dnd_drag_source(item_id, template, |ui| {
                                    node_mockup_card(ui, template, inputs, outputs);
                                });

                                if ui.small_button("Add").clicked() {
                                    to_add = Some(template);
                                }

                                // `dnd_drag_source` returns the payload
                                // back out once the pointer is released
                                // anywhere -- we only care whether it was
                                // dropped over the canvas, which the drop
                                // zone around `draw_graph_editor` below
                                // checks; this just needs to exist so the
                                // drag has somewhere to report to.
                                let _ = drag_response;

                                ui.add_space(6.0);
                            }
                        });
                    }
                });
            });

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
        let mut want_load_video = false;
        let mut want_render_video = false;
        let mut new_video_frame = self.video_frame;
        egui::Panel::right("node_editor_preview")
            .min_size(260.0)
            .show_inside(ui, |ui| {
                // Video panel (16d): load a clip, scrub to a frame to
                // build the graph on, then render the whole thing.
                ui.heading("Video");
                ui.horizontal(|ui| {
                    if ui.button("Load Video...").clicked() {
                        want_load_video = true;
                    }
                    if self.video_session.is_some() && ui.button("Render Video...").clicked() {
                        want_render_video = true;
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
                    ui.label(
                        egui::RichText::new("Build the graph on this frame, then Render Video applies it to all frames.")
                            .small()
                            .weak(),
                    );
                } else {
                    ui.label(
                        egui::RichText::new("Load a video to apply this graph across every frame. Needs ffmpeg installed.")
                            .small()
                            .weak(),
                    );
                }
                ui.separator();

                ui.heading("Preview");
                // 16e: live-preview speed. Downscaling the source before
                // the graph runs makes slider drags on big images far
                // snappier; exports always run at full resolution.
                ui.horizontal(|ui| {
                    ui.label("Preview quality");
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
                if new_downscale > 1 {
                    ui.label(
                        egui::RichText::new("Preview only -- exports use full resolution.")
                            .small()
                            .weak(),
                    );
                }
                if let Some(tex) = &self.result_texture {
                    let available = ui.available_size();
                    let size = fit_within(tex.size_vec2(), available);
                    ui.image((tex.id(), size));
                } else {
                    ui.label("No active output yet.");
                }
            });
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
        if want_render_video {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("MP4", &["mp4"])
                .set_file_name("dithered.mp4")
                .save_file()
            {
                self.status = "Rendering video (this can take a while)...".to_owned();
                match self.render_video(ctx, &path) {
                    Ok(n) => self.status = format!("Rendered {n} frames to {}", path.display()),
                    Err(e) => self.status = format!("Video render failed: {e}"),
                }
            }
        }

        egui::CentralPanel::default().show_inside(ui, |ui| {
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
            let (inner, dropped_template) = ui.dnd_drop_zone::<EditorNodeTemplate, _>(egui::Frame::default(), |ui| {
                self.state
                    .draw_graph_editor(ui, AllEditorNodeTemplates, &mut self.user_state, Vec::new())
            });
            let graph_response = inner.inner;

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
                self.reevaluate(ctx);
            }
        });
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
                Some(buf) => encoded.push((buf.clone(), *delay)),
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

    /// Rebuild a headless `dgraph::Graph` from the current editor graph
    /// and evaluate the active output node. See the module doc for why
    /// this rebuilds from scratch each time rather than patching
    /// incrementally.
    fn reevaluate(&mut self, ctx: &egui::Context) {
        self.reevaluate_scaled(ctx, self.preview_downscale);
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

        let mut engine = dgraph::Graph::new();
        let mut id_map: HashMap<ene::NodeId, dgraph::NodeId> = HashMap::new();

        // Pass 1: allocate an engine node (placeholder kind) for every
        // editor node, so every InputRef we build in pass 2 can resolve
        // to a valid id regardless of node creation order.
        for (editor_id, _node) in self.state.graph.nodes.iter() {
            let our_id = engine.add_node(dgraph::NodeKind::ImageOutput { input: None });
            id_map.insert(editor_id, our_id);
        }

        // Pass 2: fill in each node's real kind, resolving wires via
        // the editor graph's connection map.
        for (editor_id, node) in self.state.graph.nodes.iter() {
            let data = &node.user_data;

            let kind = match data.template {
                EditorNodeTemplate::ImageInput => {
                    let src = data.image.clone().unwrap_or_else(|| Buffer::new(1, 1));
                    // Preview-speed downscale (16e): shrink the source
                    // before the graph runs, so an interactive re-eval
                    // touches far fewer pixels. `downscale == 1` (exports,
                    // one-shot applies) leaves it full resolution.
                    let src = if downscale > 1 {
                        dither_core::resize::downscale_box(&src, downscale)
                    } else {
                        src
                    };
                    dgraph::NodeKind::ImageInput { image: src }
                }
                EditorNodeTemplate::Grayscale => dgraph::NodeKind::Grayscale {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                },
                EditorNodeTemplate::BayerPattern => dgraph::NodeKind::BayerPattern {
                    size: data.bayer_size,
                    invert: data.pattern_invert,
                    binarize: data.pattern_binarize,
                    threshold: data.pattern_threshold,
                    contrast: data.pattern_contrast,
                },
                EditorNodeTemplate::OrderedDither => dgraph::NodeKind::OrderedDither {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    pattern: resolve_input(&self.state.graph, node, "pattern", &id_map),
                },
                EditorNodeTemplate::ErrorDiffusion => dgraph::NodeKind::ErrorDiffusion {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    kernel: data.kernel_choice.kernel(),
                },
                EditorNodeTemplate::RandomThreshold => dgraph::NodeKind::RandomThreshold {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                },
                EditorNodeTemplate::ModulatedDiffuse => dgraph::NodeKind::ModulatedDiffuse {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    line_scale: data.line_scale,
                    warp_scale: data.warp_scale,
                    mod_line: resolve_input(&self.state.graph, node, "mod_line", &id_map),
                    mod_warp: resolve_input(&self.state.graph, node, "mod_warp", &id_map),
                },
                EditorNodeTemplate::Invert => dgraph::NodeKind::Invert {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                },
                EditorNodeTemplate::Downscale => dgraph::NodeKind::Downscale {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    factor: data.downscale_factor,
                },
                EditorNodeTemplate::UpscaleNearest => dgraph::NodeKind::UpscaleNearest {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    factor: data.upscale_factor,
                },
                EditorNodeTemplate::Blend => dgraph::NodeKind::Blend {
                    a: resolve_input(&self.state.graph, node, "a", &id_map),
                    b: resolve_input(&self.state.graph, node, "b", &id_map),
                    mix_input: resolve_input(&self.state.graph, node, "mix_input", &id_map),
                    mix: data.blend_mix,
                },
                EditorNodeTemplate::Quantize => dgraph::NodeKind::Quantize {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    levels: data.quantize_levels,
                    kernel: data.kernel_choice.kernel(),
                },
                EditorNodeTemplate::ColorDither => dgraph::NodeKind::ColorDither {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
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
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    expression: data.expression.clone(),
                },
                EditorNodeTemplate::SolidColor => dgraph::NodeKind::SolidColor { color: data.solid_color },
                EditorNodeTemplate::SampleColor => dgraph::NodeKind::SampleColor {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    point: if data.sample_use_point {
                        Some((data.sample_x, data.sample_y))
                    } else {
                        None
                    },
                    chunk_radius: data.sample_chunk_radius,
                },
                EditorNodeTemplate::Duotone => dgraph::NodeKind::Duotone {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    shadow_input: resolve_input(&self.state.graph, node, "shadow", &id_map),
                    highlight_input: resolve_input(&self.state.graph, node, "highlight", &id_map),
                    shadow_default: data.duotone_shadow,
                    highlight_default: data.duotone_highlight,
                },
                EditorNodeTemplate::ColorGrid => dgraph::NodeKind::ColorGrid {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    interval: data.color_grid_interval,
                    sample_radius: data.sample_chunk_radius,
                    brightness_mix: data.color_grid_brightness_mix,
                    opacity: data.blend_mix,
                    mod_mix: resolve_input(&self.state.graph, node, "mod_mix", &id_map),
                    mod_opacity: resolve_input(&self.state.graph, node, "mod_opacity", &id_map),
                },
                EditorNodeTemplate::Mask => dgraph::NodeKind::Mask {
                    a: resolve_input(&self.state.graph, node, "a", &id_map),
                    b: resolve_input(&self.state.graph, node, "b", &id_map),
                    mask: resolve_input(&self.state.graph, node, "mask", &id_map),
                    invert: data.mask_invert,
                },
                EditorNodeTemplate::ChannelShift => dgraph::NodeKind::ChannelShift {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    shift_r: data.shift_r,
                    shift_g: data.shift_g,
                    shift_b: data.shift_b,
                },
                EditorNodeTemplate::PixelSort => dgraph::NodeKind::PixelSort {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    threshold_low: data.pixel_sort_low,
                    threshold_high: data.pixel_sort_high,
                    vertical: data.pixel_sort_vertical,
                },
                EditorNodeTemplate::BlockDisplace => dgraph::NodeKind::BlockDisplace {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    block_size: data.block_size,
                    max_offset: data.block_max_offset,
                    seed: data.block_seed,
                },
                EditorNodeTemplate::NoiseOverlay => dgraph::NodeKind::NoiseOverlay {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    amount: data.noise_amount,
                    seed: data.noise_seed,
                    modulation: resolve_input(&self.state.graph, node, "modulation", &id_map),
                },
                EditorNodeTemplate::ImageOutput => dgraph::NodeKind::ImageOutput {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                },
                EditorNodeTemplate::Split => dgraph::NodeKind::Split {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                },
                EditorNodeTemplate::Composite => dgraph::NodeKind::Composite {
                    a: resolve_input(&self.state.graph, node, "a", &id_map),
                    b: resolve_input(&self.state.graph, node, "b", &id_map),
                    mode: data.composite_mode,
                },
                EditorNodeTemplate::Blur => dgraph::NodeKind::Blur {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    radius: data.blur_radius,
                },
                EditorNodeTemplate::Sharpen => dgraph::NodeKind::Sharpen {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    amount: data.sharpen_amount,
                    radius: data.blur_radius,
                    mod_amount: resolve_input(&self.state.graph, node, "mod_amount", &id_map),
                },
                EditorNodeTemplate::EdgeDetect => dgraph::NodeKind::EdgeDetect {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                },
                EditorNodeTemplate::BrightnessContrast => dgraph::NodeKind::BrightnessContrast {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    brightness: data.brightness,
                    contrast: data.contrast,
                    mod_brightness: resolve_input(&self.state.graph, node, "mod_brightness", &id_map),
                    mod_contrast: resolve_input(&self.state.graph, node, "mod_contrast", &id_map),
                },
                EditorNodeTemplate::Gamma => dgraph::NodeKind::Gamma {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    gamma: data.gamma_value,
                    modulation: resolve_input(&self.state.graph, node, "modulation", &id_map),
                },
                EditorNodeTemplate::HsvAdjust => dgraph::NodeKind::HsvAdjust {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    hue_shift: data.hue_shift,
                    sat_mul: data.sat_mul,
                    val_mul: data.val_mul,
                    mod_hue: resolve_input(&self.state.graph, node, "mod_hue", &id_map),
                    mod_sat: resolve_input(&self.state.graph, node, "mod_sat", &id_map),
                    mod_val: resolve_input(&self.state.graph, node, "mod_val", &id_map),
                },
                EditorNodeTemplate::Vignette => dgraph::NodeKind::Vignette {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    strength_input: resolve_input(&self.state.graph, node, "strength_input", &id_map),
                    strength: data.vignette_strength,
                    radius: data.vignette_radius,
                },
                EditorNodeTemplate::FlipRotate => dgraph::NodeKind::FlipRotate {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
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
                    input: resolve_input(&self.state.graph, node, "pattern", &id_map),
                    amount: data.warp_amount,
                    scale: data.distort_scale,
                },
                EditorNodeTemplate::DomainWarp => dgraph::NodeKind::DomainWarp {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    amount: data.warp_amount,
                    scale: data.distort_scale,
                    mod_amount: resolve_input(&self.state.graph, node, "mod_amount", &id_map),
                },
                EditorNodeTemplate::Scanlines => dgraph::NodeKind::Scanlines {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    spacing: data.scanline_spacing,
                    thickness: data.scanline_thickness,
                    strength: data.scanline_strength,
                    vertical: data.scanline_vertical,
                    mod_strength: resolve_input(&self.state.graph, node, "mod_strength", &id_map),
                },
                EditorNodeTemplate::DisplaceImage => dgraph::NodeKind::DisplaceImage {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    map: resolve_input(&self.state.graph, node, "map", &id_map),
                    x_strength: data.displace_x_strength,
                    y_strength: data.displace_y_strength,
                },
                EditorNodeTemplate::DisplacePattern => dgraph::NodeKind::DisplacePattern {
                    input: resolve_input(&self.state.graph, node, "pattern", &id_map),
                    map: resolve_input(&self.state.graph, node, "map", &id_map),
                    amount: data.displace_amount,
                },
                EditorNodeTemplate::Convert => dgraph::NodeKind::Convert {
                    input: resolve_input(&self.state.graph, node, "input", &id_map),
                    to: match data.convert_to {
                        EditorDataType::Image => dgraph::ConvertKind::Image,
                        EditorDataType::Pattern => dgraph::ConvertKind::Pattern,
                        EditorDataType::Color => dgraph::ConvertKind::Color,
                        EditorDataType::Scalar => dgraph::ConvertKind::Scalar,
                        EditorDataType::Palette => dgraph::ConvertKind::Palette,
                        EditorDataType::Modulation => dgraph::ConvertKind::Modulation,
                    },
                    cells_w: data.pattern_cells_w,
                    cells_h: data.pattern_cells_h,
                    render_width: data.gen_width,
                    render_height: data.gen_height,
                    palette_size: data.palette_size,
                },
                EditorNodeTemplate::PaletteExtract => dgraph::NodeKind::PaletteExtract {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    colors: data.palette_size,
                },
                EditorNodeTemplate::PaletteFromRegion => dgraph::NodeKind::PaletteFromRegion {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    x: data.sample_x,
                    y: data.sample_y,
                    radius: data.sample_chunk_radius,
                    colors: data.palette_size,
                },
                EditorNodeTemplate::PaletteQuantize => dgraph::NodeKind::PaletteQuantize {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    palette_input: resolve_input(&self.state.graph, node, "palette", &id_map),
                },
                EditorNodeTemplate::PaletteDither => dgraph::NodeKind::PaletteDither {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    palette_input: resolve_input(&self.state.graph, node, "palette", &id_map),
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
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    degrees: data.hue_shift,
                    modulation: resolve_input(&self.state.graph, node, "modulation", &id_map),
                },
                EditorNodeTemplate::ColorBalance => dgraph::NodeKind::ColorBalance {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    shadows: data.cb_shadows,
                    midtones: data.cb_midtones,
                    highlights: data.cb_highlights,
                    mod_shadows: resolve_input(&self.state.graph, node, "mod_shadows", &id_map),
                    mod_midtones: resolve_input(&self.state.graph, node, "mod_midtones", &id_map),
                    mod_highlights: resolve_input(&self.state.graph, node, "mod_highlights", &id_map),
                },
                EditorNodeTemplate::Mosaic => dgraph::NodeKind::Mosaic {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    cell_size: data.gen_cell_size,
                },
                EditorNodeTemplate::Kuwahara => dgraph::NodeKind::Kuwahara {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    radius: data.blur_radius,
                },
                EditorNodeTemplate::PinchBulge => dgraph::NodeKind::PinchBulge {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    modulation: resolve_input(&self.state.graph, node, "modulation", &id_map),
                    strength: data.warp_amount,
                    radius: data.vignette_radius,
                    center_x: data.sample_x,
                    center_y: data.sample_y,
                },
                EditorNodeTemplate::Ripple => dgraph::NodeKind::Ripple {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    modulation: resolve_input(&self.state.graph, node, "modulation", &id_map),
                    amplitude: data.warp_amount,
                    wavelength: data.distort_scale * 100.0,
                    center_x: data.sample_x,
                    center_y: data.sample_y,
                },
                EditorNodeTemplate::Sensor => dgraph::NodeKind::Sensor {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    kind: data.sensor_kind,
                    area: data.sensor_area,
                },
                EditorNodeTemplate::SensorAdjust => dgraph::NodeKind::SensorAdjust {
                    input: resolve_input(&self.state.graph, node, "modulation", &id_map),
                    gain: data.sensor_gain,
                    gamma: data.sensor_gamma,
                    smooth_radius: data.blur_radius,
                    invert: data.sensor_invert,
                },
                EditorNodeTemplate::PerspectiveSkew => dgraph::NodeKind::PerspectiveSkew {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    skew: data.perspective_skew,
                },
                EditorNodeTemplate::SliceGlitch => dgraph::NodeKind::SliceGlitch {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    slice_height: data.block_size,
                    max_offset: data.block_max_offset,
                    seed: data.block_seed,
                },
                EditorNodeTemplate::BitCrush => dgraph::NodeKind::BitCrush {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    bits: data.bit_crush_bits,
                    mod_bits: resolve_input(&self.state.graph, node, "mod_bits", &id_map),
                },
                EditorNodeTemplate::VoronoiCells => dgraph::NodeKind::VoronoiCells {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    cell_count: data.pattern_cells_w,
                    seed: data.block_seed,
                },
                EditorNodeTemplate::Crop => dgraph::NodeKind::Crop {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    x0: data.crop_x0,
                    y0: data.crop_y0,
                    x1: data.crop_x1,
                    y1: data.crop_y1,
                },
                EditorNodeTemplate::Tile => dgraph::NodeKind::Tile {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    repeat_x: data.pattern_cells_w,
                    repeat_y: data.pattern_cells_h,
                },
                EditorNodeTemplate::Levels => dgraph::NodeKind::Levels {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    black_point: data.brightness,
                    white_point: data.contrast,
                    gamma: data.gamma_value,
                    mod_black: resolve_input(&self.state.graph, node, "mod_black", &id_map),
                    mod_white: resolve_input(&self.state.graph, node, "mod_white", &id_map),
                    mod_gamma: resolve_input(&self.state.graph, node, "mod_gamma", &id_map),
                },
                EditorNodeTemplate::ThresholdHard => dgraph::NodeKind::ThresholdHard {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    threshold: data.threshold_value,
                    modulation: resolve_input(&self.state.graph, node, "modulation", &id_map),
                },
                EditorNodeTemplate::Monitor => dgraph::NodeKind::Monitor {
                    input: resolve_input(&self.state.graph, node, "modulation", &id_map),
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
                    a: resolve_input(&self.state.graph, node, "a", &id_map),
                    b: resolve_input(&self.state.graph, node, "b", &id_map),
                    op: data.mod_op,
                    a_const: data.mod_a_const,
                    b_const: data.mod_b_const,
                    mix: data.mod_mix,
                },
                EditorNodeTemplate::Emboss => dgraph::NodeKind::Emboss {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    strength: data.sharpen_amount,
                    angle_deg: data.stripes_angle,
                    mod_strength: resolve_input(&self.state.graph, node, "mod_strength", &id_map),
                },
                EditorNodeTemplate::PatternPreview => dgraph::NodeKind::PatternPreview {
                    input: resolve_input(&self.state.graph, node, "pattern", &id_map),
                    width: data.gen_width,
                    height: data.gen_height,
                },
                EditorNodeTemplate::ImageToPattern => dgraph::NodeKind::ImageToPattern {
                    input: resolve_input(&self.state.graph, node, "image", &id_map),
                    cells_w: data.pattern_cells_w,
                    cells_h: data.pattern_cells_h,
                },
                EditorNodeTemplate::Number => dgraph::NodeKind::Number { value: data.number_value },
                EditorNodeTemplate::ColorToScalar => dgraph::NodeKind::ColorToScalar {
                    input: resolve_input(&self.state.graph, node, "color", &id_map),
                },
                EditorNodeTemplate::ScalarToColor => dgraph::NodeKind::ScalarToColor {
                    input: resolve_input(&self.state.graph, node, "value", &id_map),
                },
            };

            let our_id = id_map[&editor_id];
            engine.set_kind(our_id, kind);
        }

        let Some(&our_active_id) = id_map.get(&active) else {
            self.status = "Active output node no longer exists.".to_owned();
            self.result_texture = None;
            self.last_result = None;
            return;
        };

        let gpu_ref: Option<&dyn dgraph::GpuAccelerator> = if self.gpu_enabled {
            self.gpu.as_ref().map(|g| g as &dyn dgraph::GpuAccelerator)
        } else {
            None
        };
        match engine.evaluate_with_gpu(our_active_id, gpu_ref) {
            Ok(dgraph::Value::Image(buffer)) => {
                let image = egui::ColorImage::from_rgba_unmultiplied(
                    [buffer.width as usize, buffer.height as usize],
                    &buffer.pixels,
                );
                self.result_texture =
                    Some(ctx.load_texture("node_editor_preview", image, egui::TextureOptions::LINEAR));
                self.last_result = Some(buffer);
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

fn fit_within(size: egui::Vec2, bounds: egui::Vec2) -> egui::Vec2 {
    if size.x <= 0.0 || size.y <= 0.0 || bounds.x <= 0.0 || bounds.y <= 0.0 {
        return size;
    }
    let scale = (bounds.x / size.x).min(bounds.y / size.y).min(1.0);
    size * scale
}
