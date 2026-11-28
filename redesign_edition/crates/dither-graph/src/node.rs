use dither_core::dither::composite::CompositeMode;
use dither_core::dither::error_diffusion::{self, Kernel};
use dither_core::dither::expr::CompiledExpr;
use dither_core::dither::filters::FlipRotateMode;
use dither_core::dither::{audio, color, composite, crossmod, effects, fx, fx_extra, signals, tape, expr, filters, generators, glitch, halftone, lut, ordered, palette, patterns, quantize, random, sensors, wave};
use dither_core::{resize, Buffer};
use rayon::prelude::*;

use crate::graph::InputRef;
use std::sync::Arc;

use crate::value::{ImageRef, ModulationMap, PatternMatrix, Value};

/// The Codec Round-trip node needs ffmpeg, which lives in the app. The app
/// registers this at startup: (picture, node settings) -> recompressed.
pub type CodecFn = fn(&Buffer, &[f32; 8]) -> Result<Buffer, String>;
static CODEC_HOOK: std::sync::OnceLock<CodecFn> = std::sync::OnceLock::new();

/// Register the codec round-trip implementation (call once at startup).
pub fn set_codec_hook(f: CodecFn) {
    let _ = CODEC_HOOK.set(f);
}

#[derive(Debug)]
pub enum NodeError {
    MissingInput,
    TypeMismatch(&'static str),
    /// A Math Expression node's formula failed to parse or reference an
    /// unknown variable/function -- carries `expr::ExprError`'s message
    /// so the graph's error status can show it directly.
    Expression(String),
    /// The node's code panicked (a bug); caught so one bad node can't
    /// close the app. Carries the panic message.
    Crashed(String),
}

/// The 5 wire data types, mirrored one-for-one from the editor's own
/// `EditorDataType` -- kept as this crate's own enum (rather than
/// depending on the editor crate's type) for the same reason every
/// other node here only speaks in `dither-graph`/`dither-core` types:
/// this crate knows nothing about egui or the node editor. Used only by
/// `NodeKind::Convert`'s `to` field -- `from` doesn't need to be stored
/// here at all, since whatever `Value` variant actually arrives on the
/// wire at evaluation time already *is* the "from" type (enforced by
/// the editor's port typing, not by anything in this crate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertKind {
    Image,
    Pattern,
    Color,
    Scalar,
    Palette,
    Modulation,
}

/// A node's type and parameters. Each variant lists its own input slots
/// as `Option<InputRef>` fields (in port order) -- there's no separate
/// "port count" to keep in sync, `input_refs()` derives it straight
/// from the fields that exist on each variant.
///
/// This taxonomy covers enough of the planning doc's node categories
/// (section 3) to reproduce three of the v1 presets purely by wiring:
/// Floyd-Steinberg / Atkinson / etc. (Error Diffusion with a chosen
/// kernel), the Bayer ordered-dither presets (Bayer Pattern -> Ordered
/// Dither), and Random Threshold. Math, Color, Palette, and
/// Blending/Compositing nodes are Phase 3 work, once the visual editor
/// makes wiring more elaborate graphs practical to build.
pub enum NodeKind {
    /// Source node: wraps an already-loaded image. No inputs.
    ImageInput { image: ImageRef },

    /// Image -> Image. Replaces every pixel with its luminance
    /// (still RGB, just desaturated) using the same Rec. 601 weights
    /// as `Buffer::to_grayscale_f32`.
    Grayscale { input: Option<InputRef> },

    /// Source node: generates a Bayer threshold matrix. No image
    /// input -- `size` must be a power of two. Output: Pattern.
    /// `invert`/`binarize`/`threshold`/`contrast` are the shared
    /// pattern-adjustment knobs -- see
    /// `dither_core::dither::patterns::apply_pattern_adjustments`.
    BayerPattern {
        size: u32,
        invert: bool,
        binarize: bool,
        threshold: f32,
        contrast: f32,
    },

    /// (Image, Pattern) -> Image. Thresholds each pixel's luminance
    /// against the tiled pattern.
    OrderedDither {
        input: Option<InputRef>,
        pattern: Option<InputRef>,
    },

    /// Image -> Image. Thresholds each pixel's luminance and spreads
    /// the quantization error to neighbors per `kernel`. Use one of
    /// `dither_core::dither::error_diffusion`'s named kernel constants,
    /// or a custom one -- this is exactly the "Kernel Matrix as
    /// editable data" design from the planning doc.
    ErrorDiffusion {
        input: Option<InputRef>,
        kernel: Kernel,
        serpentine: bool,
        /// Tone space the error is spread in (0 sRGB, 1 linear, 2 L*, 3 OKLab).
        space: u8,
    },

    /// Image -> Image. Per-pixel white-noise threshold.
    RandomThreshold { input: Option<InputRef> },

    /// Image -> Image. Wavy moire scanlines, warped by local luminance.
    /// See `dither_core::dither::wave` for the algorithm and what the
    /// two parameters control.
    ModulatedDiffuse {
        input: Option<InputRef>,
        line_scale: f32,
        warp_scale: f32,
        mod_line: Option<InputRef>,
        mod_warp: Option<InputRef>,
    },

    /// Image -> Image. Inverts each RGB channel (`255 - v`); alpha is
    /// left untouched. Cheap way to flip a dither's black/white sense,
    /// or invert a photo before dithering for a different look.
    Invert { input: Option<InputRef> },

    /// Image -> Image. Shrinks by an integer `factor` using box-filter
    /// averaging (see `dither_core::resize::downscale_box`). Paired with
    /// `UpscaleNearest` around a dither node, this is what makes a dither
    /// pattern read as coarser/larger on a high-resolution image -- the
    /// dither algorithm runs on fewer, larger source samples.
    Downscale {
        input: Option<InputRef>,
        factor: u32,
        mod_factor: Option<InputRef>,
    },

    /// Image -> Image. Grows by an integer `factor` using nearest-
    /// neighbor sampling, i.e. blockily, with no smoothing (see
    /// `dither_core::resize::upscale_nearest`) -- smoothing would erase
    /// the dither pattern `Downscale` was used to coarsen.
    UpscaleNearest {
        input: Option<InputRef>,
        factor: u32,
        mod_factor: Option<InputRef>,
    },

    /// (Image, Image, [Scalar]) -> Image. Linearly cross-fades two
    /// images by `mix` (`0.0` = all `a`, `1.0` = all `b`). The first
    /// node in this graph with more than one Image input -- lets you,
    /// for example, combine two different dither styles' outputs into
    /// one image. `mix_input` is optional: wire a Number/Color-To-Scalar
    /// node in to drive the mix from elsewhere in the graph, or leave it
    /// unwired to use `mix` directly (same optional-override pattern as
    /// `Duotone`'s color inputs).
    Blend {
        a: Option<InputRef>,
        b: Option<InputRef>,
        mix_input: Option<InputRef>,
        mix: f32,
    },

    /// Image -> Image. Multi-level ("grayscale"/N-bit) error-diffusion
    /// dithering -- like `ErrorDiffusion` but quantizing to `levels`
    /// evenly-spaced tones instead of forcing pure black/white. See
    /// `dither_core::dither::quantize`.
    Quantize {
        input: Option<InputRef>,
        levels: u32,
        kernel: Kernel,
        mod_levels: Option<InputRef>,
    },

    /// Image -> Image. Real *color* error-diffusion dithering: runs
    /// `Quantize`'s algorithm independently on R, G, and B instead of
    /// converting to grayscale first, so the output keeps actual hues
    /// (every other dithering node in this graph reduces to grayscale/
    /// black-white and only re-adds color afterward via `Duotone`). See
    /// `dither_core::dither::quantize::color_dither`.
    ColorDither {
        input: Option<InputRef>,
        levels: u32,
        kernel: Kernel,
    },

    /// Source node: generates a clustered-dot halftone threshold matrix
    /// (the "growing blob" pattern real halftone screens use, distinct
    /// from Bayer's dispersed crosshatch). Output: Pattern -- feeds
    /// `OrderedDither` exactly like `BayerPattern` does. See
    /// `dither_core::dither::halftone`. Shared adjustment knobs same as
    /// `BayerPattern`.
    ClusteredDotPattern {
        size: u32,
        invert: bool,
        binarize: bool,
        threshold: f32,
        contrast: f32,
    },

    /// Image -> Image. Runs a user-typed formula over every pixel's
    /// luminance (variables `l`/`x`/`y`; see `dither_core::dither::expr`
    /// for the full grammar). `expression` is re-parsed on every
    /// evaluation rather than cached, since edits to the text field are
    /// exactly when this node needs to re-run anyway.
    MathExpr {
        input: Option<InputRef>,
        expression: String,
    },

    /// Source node: a constant color. No inputs, Color output.
    SolidColor { color: [f32; 4] },

    /// Image -> Color. Extracts either the image's average color, or a
    /// sample at normalized `(x, y)` if `point` is `Some`. `chunk_radius`
    /// widens that point sample from a single nearest pixel into a
    /// `(2*chunk_radius+1)`-square block average -- "pixel-chunk color
    /// extraction" -- `0` keeps the original single-pixel behavior.
    SampleColor {
        input: Option<InputRef>,
        point: Option<(f32, f32)>,
        chunk_radius: u32,
    },

    /// Image, [Color], [Color] -> Image. Maps a grayscale/black-white
    /// mask through two colors (shadow at luminance 0, highlight at
    /// luminance 1) -- what makes dithering in something other than
    /// black and white possible. The two color inputs are optional: if
    /// unwired, `shadow_default`/`highlight_default` are used instead,
    /// so this node works standalone or fed by a `SolidColor`/
    /// `SampleColor` node upstream.
    Duotone {
        input: Option<InputRef>,
        shadow_input: Option<InputRef>,
        highlight_input: Option<InputRef>,
        shadow_default: [f32; 4],
        highlight_default: [f32; 4],
    },

    /// Image -> Image. Samples color at a regular grid of points across
    /// the image (`interval` pixels apart, each averaged over a
    /// `sample_radius`-pixel block), then recolors the whole image area
    /// by area: each output pixel takes the color sampled from whichever
    /// grid cell it falls under, modulated by that pixel's own source
    /// brightness (`brightness_mix`), and blended back against the
    /// original image by `opacity`. See
    /// `dither_core::dither::color::color_grid`.
    ColorGrid {
        input: Option<InputRef>,
        interval: u32,
        sample_radius: u32,
        brightness_mix: f32,
        opacity: f32,
        mod_mix: Option<InputRef>,
        mod_opacity: Option<InputRef>,
    },

    /// (Image, Image, Image|Pattern) -> Image. Standard mask compositing:
    /// paints `b` through wherever `mask` is bright, keeps `a` wherever
    /// it's dark, blending smoothly in between -- `invert` flips the
    /// mask. `mask` accepts either an Image or a Pattern (same
    /// switchable-port mechanism as `DisplaceImage`/`DisplacePattern`'s
    /// "map" port), converted to grayscale internally either way. See
    /// `dither_core::dither::color::mask_blend`.
    Mask {
        a: Option<InputRef>,
        b: Option<InputRef>,
        mask: Option<InputRef>,
        invert: bool,
    },

    /// Image -> Image. "RGB split" glitch: shifts each color channel by
    /// its own pixel offset. See `dither_core::dither::glitch`.
    ChannelShift {
        input: Option<InputRef>,
        shift_r: (i32, i32),
        shift_g: (i32, i32),
        shift_b: (i32, i32),
    },

    /// Image -> Image. Pixel-sorting glitch: sorts contiguous runs of
    /// pixels whose luminance falls in `[threshold_low, threshold_high]`
    /// by brightness, along rows or columns. See
    /// `dither_core::dither::glitch::pixel_sort`.
    PixelSort {
        input: Option<InputRef>,
        threshold_low: f32,
        threshold_high: f32,
        vertical: bool,
    },

    /// Image -> Image. Datamosh-style glitch: randomly displaces
    /// `block_size` blocks by up to `max_offset` pixels. `seed` makes
    /// the displacement pattern reproducible. See
    /// `dither_core::dither::glitch::block_displace`.
    BlockDisplace {
        input: Option<InputRef>,
        block_size: u32,
        max_offset: u32,
        seed: u32,
        mod_offset: Option<InputRef>,
    },

    /// Image -> Image. Adds random per-pixel luminance noise. `modulation`
    /// is an optional Modulation input (e.g. a `Sensor` reading) that
    /// per-pixel-scales `amount`; unwired reproduces the old uniform
    /// behavior. See `dither_core::dither::glitch::noise_overlay`.
    NoiseOverlay {
        input: Option<InputRef>,
        amount: f32,
        seed: u32,
        modulation: Option<InputRef>,
    },

    /// Sink node: the graph's output. Image -> Image (identity; exists
    /// so a graph always has an unambiguous evaluation target and a
    /// place to hang future output-specific settings, e.g. resolution
    /// overrides for preview vs. export).
    ImageOutput { input: Option<InputRef> },

    /// Image -> Image, Image. Identity passthrough exposed as two
    /// output ports instead of one. Purely organizational: a single
    /// output can already drive any number of input wires directly (see
    /// `InputRef` -- it references a node, not a node+consumer-count),
    /// so this node isn't required to fan one image out to two
    /// downstream branches, only clearer to look at when a canvas gets
    /// crowded with wires crossing everywhere.
    Split { input: Option<InputRef> },

    /// (Image, Image) -> Image. Paint-program-style blend modes
    /// (Add/Multiply/Screen/Difference/Max/Min/Average) -- the "combine
    /// two paths into one" node. `Blend` (above) already covers a plain
    /// crossfade; this covers the rest. See
    /// `dither_core::dither::composite`.
    Composite {
        a: Option<InputRef>,
        b: Option<InputRef>,
        mode: CompositeMode,
    },

    /// Image -> Image. Separable box blur. See
    /// `dither_core::dither::filters::box_blur`.
    Blur {
        input: Option<InputRef>,
        radius: u32,
        mod_radius: Option<InputRef>,
    },

    /// Image -> Image. Unsharp-mask sharpen. See
    /// `dither_core::dither::filters::sharpen`.
    Sharpen {
        input: Option<InputRef>,
        amount: f32,
        radius: u32,
        mod_amount: Option<InputRef>,
    },

    /// Image -> Image. Sobel edge-magnitude detector, output as a
    /// grayscale image. See `dither_core::dither::filters::edge_detect`.
    EdgeDetect { input: Option<InputRef> },

    /// Image -> Image. Brightness (additive) and contrast
    /// (multiplicative) adjustment. `mod_brightness`/`mod_contrast` are
    /// optional Modulation inputs that each scale their own parameter
    /// per pixel. See `dither_core::dither::filters::brightness_contrast`.
    BrightnessContrast {
        input: Option<InputRef>,
        brightness: f32,
        contrast: f32,
        mod_brightness: Option<InputRef>,
        mod_contrast: Option<InputRef>,
    },

    /// Image -> Image. Gamma correction. `modulation` is an optional
    /// Modulation input that scales `gamma` per pixel. See
    /// `dither_core::dither::filters::gamma`.
    Gamma {
        input: Option<InputRef>,
        gamma: f32,
        modulation: Option<InputRef>,
    },

    /// Image -> Image. Hue/saturation/value adjustment in HSV space. See
    /// `dither_core::dither::filters::hsv_adjust`.
    HsvAdjust {
        input: Option<InputRef>,
        hue_shift: f32,
        sat_mul: f32,
        val_mul: f32,
        mod_hue: Option<InputRef>,
        mod_sat: Option<InputRef>,
        mod_val: Option<InputRef>,
    },

    /// Image -> Image. Radial darkening toward the corners. See
    /// `dither_core::dither::filters::vignette`.
    Vignette {
        input: Option<InputRef>,
        strength_input: Option<InputRef>,
        strength: f32,
        radius: f32,
    },

    /// Image -> Image. Flip and/or rotate in 90-degree steps. See
    /// `dither_core::dither::filters::flip_rotate`.
    FlipRotate {
        input: Option<InputRef>,
        mode: FlipRotateMode,
    },

    /// Source node: generates a checkerboard of alternating colors at a
    /// fixed size. See `dither_core::dither::generators::checkerboard`.
    Checkerboard {
        width: u32,
        height: u32,
        cell_size: u32,
        color_a: [f32; 4],
        color_b: [f32; 4],
    },

    /// Source node: generates solid black/white (or any two colors) bars
    /// directly at full image resolution -- the direct-image counterpart
    /// to StripesPattern, for when you want clean bars of an exact pixel
    /// spacing/thickness rather than a small tileable dither-threshold
    /// matrix (which segments/aliases when tiled or resampled at fine
    /// spacing). See `dither_core::dither::generators::bars`.
    Bars {
        width: u32,
        height: u32,
        angle_deg: f32,
        spacing: u32,
        thickness: u32,
        softness: f32,
        color_a: [f32; 4],
        color_b: [f32; 4],
    },

    /// Source node: generates a linear gradient between two colors at a
    /// fixed size. See `dither_core::dither::generators::gradient`.
    Gradient {
        width: u32,
        height: u32,
        vertical: bool,
        color_a: [f32; 4],
        color_b: [f32; 4],
    },

    /// Source node: generates a stripe/line threshold Pattern at a
    /// chosen angle -- the "lines/scanlines as a pattern" generator,
    /// feeds Ordered Dither exactly like Bayer/Clustered-Dot do. See
    /// `dither_core::dither::patterns::stripes_matrix`. `spacing`
    /// (repeat distance in cells) and `thickness` (on-band width in
    /// cells) control distance-between-lines and line thickness;
    /// `hard_edge` switches between the original smooth ramp and pure
    /// black/white bands. Also has the shared adjustment knobs (mainly
    /// useful in non-hard-edge mode, e.g. `contrast` to sharpen a soft
    /// ramp without fully committing to `hard_edge`).
    StripesPattern {
        size: u32,
        angle_deg: f32,
        phase: f32,
        spacing: u32,
        thickness: u32,
        hard_edge: bool,
        invert: bool,
        binarize: bool,
        threshold: f32,
        contrast: f32,
    },

    /// Source node: generates a threshold Pattern from a user-typed
    /// formula (same expression language as Math Expression), evaluated
    /// over each cell's normalized position -- the "custom pattern"
    /// node. See `dither_core::dither::patterns::expr_matrix`. Shared
    /// adjustment knobs same as `BayerPattern`.
    PatternExpr {
        size: u32,
        expression: String,
        invert: bool,
        binarize: bool,
        threshold: f32,
        contrast: f32,
    },

    /// Pattern -> Pattern. Deforms an existing pattern (Bayer, Stripes,
    /// a custom Pattern Expression, ...) by sampling it back from a
    /// sine-displaced coordinate -- the "deforming patterns" node,
    /// e.g. turns a rigid checkerboard-style Bayer pattern wavy. See
    /// `dither_core::dither::patterns::warp_grid`.
    PatternWarp {
        input: Option<InputRef>,
        amount: f32,
        scale: f32,
    },

    /// Image -> Image. Ripples/distorts an image by sampling it back
    /// from a sine-displaced coordinate -- the image-space equivalent of
    /// Pattern Warp, e.g. deforms a Checkerboard/Gradient generator's
    /// output, or gives a photo a heat-shimmer look. See
    /// `dither_core::dither::filters::domain_warp`.
    DomainWarp {
        input: Option<InputRef>,
        amount: f32,
        scale: f32,
        mod_amount: Option<InputRef>,
    },

    /// Image -> Image. Literal CRT-style scanlines: darkens every Nth
    /// row or column. See `dither_core::dither::filters::scanlines`.
    Scanlines {
        input: Option<InputRef>,
        spacing: u32,
        thickness: u32,
        strength: f32,
        vertical: bool,
        mod_strength: Option<InputRef>,
    },

    /// Image, Image (map) -> Image. Displaces the first image using a
    /// second image as a displacement map (Photoshop-style Displace
    /// filter): the map's red channel pushes pixels left/right, its
    /// green channel pushes them up/down, both centered on mid-gray (no
    /// push). This is distinct from Domain Warp -- Domain Warp deforms
    /// an image by a fixed sine formula, this one is driven by whatever
    /// second image/pattern you feed it, so the warp shape itself can
    /// come from a photo, a generated pattern, etc. See
    /// `dither_core::dither::filters::displace`.
    DisplaceImage {
        input: Option<InputRef>,
        map: Option<InputRef>,
        x_strength: f32,
        y_strength: f32,
        mod_strength: Option<InputRef>,
    },

    /// Pattern, Pattern (map) -> Pattern. Same idea as `DisplaceImage`
    /// but for Pattern data: the map's local *gradient* (not a
    /// per-channel split, since a Pattern only carries one scalar per
    /// cell) pushes neighboring cells apart or together, which reads as
    /// bulging/thickening/thinning near the map's edges. See
    /// `dither_core::dither::patterns::displace_grid`.
    DisplacePattern {
        input: Option<InputRef>,
        map: Option<InputRef>,
        amount: f32,
    },

    /// Pattern -> Image. Renders a Pattern's threshold grid as a tiled
    /// grayscale image at a chosen resolution -- lets you *see* what any
    /// pattern generator/transform actually produces, and is one of the
    /// "cross different input and output types" conversion nodes.
    PatternPreview {
        input: Option<InputRef>,
        width: u32,
        height: u32,
    },

    /// Image -> Pattern. Downsamples an image's luminance into a small
    /// tileable threshold grid -- "make a custom dither screen out of
    /// this photo." The other direction of the Image/Pattern crossing,
    /// feeds Ordered Dither like every other Pattern source. See
    /// `dither_core::dither::patterns::image_to_grid`.
    ImageToPattern {
        input: Option<InputRef>,
        cells_w: u32,
        cells_h: u32,
        /// Rank-normalize the cells so thresholds are evenly spread
        /// (correct tone response for any source image).
        equalize: bool,
    },

    /// Source node: a constant number. No inputs, Scalar output --
    /// wire into `Blend`'s or `Vignette`'s optional Scalar override
    /// input, or into `Scalar To Color` below.
    Number { value: f32 },

    /// Color -> Scalar. Extracts a color's luminance (Rec. 601 weights,
    /// same as `Buffer::to_grayscale_f32`) as a plain number.
    ColorToScalar { input: Option<InputRef> },

    /// Scalar -> Color. The reverse: builds a grayscale color
    /// `[v, v, v, 1.0]` from a number, e.g. to preview a Scalar value as
    /// a Duotone input.
    ScalarToColor { input: Option<InputRef> },

    /// Universal converter: `to` picks which of the 5 wire types this
    /// node's single output produces (its single input's type -- and
    /// therefore what upstream node it can even be wired to -- is
    /// chosen the same way in the editor, but isn't needed here; see
    /// `ConvertKind`'s doc comment for why). Replaces needing a
    /// dedicated node per type pair (`ImageToPattern`, `ColorToScalar`,
    /// etc. still exist too, unchanged, for anyone who'd rather have a
    /// fixed single-purpose node on the canvas). See `convert_value` for
    /// exactly what each of the 25 from/to combinations does.
    Convert {
        input: Option<InputRef>,
        to: ConvertKind,
        /// Image<->Pattern and the flat-Pattern-from-Color/Scalar
        /// conversions need a grid size.
        cells_w: u32,
        cells_h: u32,
        /// Pattern/Palette -> Image conversions need a canvas size.
        render_width: u32,
        render_height: u32,
        /// Image/Pattern -> Palette conversions need a color count.
        palette_size: u32,
    },

    // -- Round 8: the 20 approved node proposals --
    /// Image -> Palette. Median-cut color extraction -- the first node
    /// that actually produces a `Palette` value (previously defined on
    /// `Value` but unused by anything). See
    /// `dither_core::dither::palette::extract_palette`.
    PaletteExtract {
        input: Option<InputRef>,
        colors: u32,
        /// "Whole clip" mode: a montage of frames from across the video to
        /// extract from instead of the current frame.
        clip: Option<ImageRef>,
    },

    /// Image -> Palette. Same median-cut extraction as `PaletteExtract`,
    /// but only over a square region centered on normalized `(x, y)` --
    /// "pull a palette from part of an image." See
    /// `dither_core::dither::palette::extract_palette_region`.
    PaletteFromRegion {
        input: Option<InputRef>,
        x: f32,
        y: f32,
        radius: u32,
        colors: u32,
    },

    /// Image, Palette -> Image. Maps every pixel to its nearest palette
    /// color, no dithering. See
    /// `dither_core::dither::palette::palette_quantize`.
    PaletteQuantize {
        input: Option<InputRef>,
        palette_input: Option<InputRef>,
    },

    /// Image, Palette -> Image. Arbitrary-palette positional dithering
    /// in the spirit of Yliluoma's algorithm -- see
    /// `dither_core::dither::palette::yliluoma_dither` for exactly how
    /// this differs from the original.
    PaletteDither {
        input: Option<InputRef>,
        palette_input: Option<InputRef>,
        matrix_size: u32,
    },

    /// Source node: generates a blue-noise-*approximating* threshold
    /// Pattern (see the honesty note on
    /// `dither_core::dither::patterns::blue_noise_matrix` -- this is a
    /// cheap approximation, not true void-and-cluster blue noise), for
    /// less visually structured ordered dithering than Bayer. Feeds
    /// Ordered Dither exactly like every other Pattern source. Shared
    /// adjustment knobs same as `BayerPattern`.
    BlueNoisePattern {
        size: u32,
        seed: u32,
        invert: bool,
        binarize: bool,
        threshold: f32,
        contrast: f32,
    },

    /// Image -> Image. Rotates every pixel's hue by a fixed angle.
    /// `modulation` is an optional Modulation input that scales
    /// `degrees` per pixel. See `dither_core::dither::filters::hue_rotate`.
    HueRotate {
        input: Option<InputRef>,
        degrees: f32,
        modulation: Option<InputRef>,
    },

    /// Image -> Image. Shadows/midtones/highlights color grading.
    /// `mod_shadows`/`mod_midtones`/`mod_highlights` are optional
    /// Modulation inputs, each scaling their own parameter per pixel.
    /// See `dither_core::dither::filters::color_balance`.
    ColorBalance {
        input: Option<InputRef>,
        shadows: f32,
        midtones: f32,
        highlights: f32,
        mod_shadows: Option<InputRef>,
        mod_midtones: Option<InputRef>,
        mod_highlights: Option<InputRef>,
    },

    /// Image -> Image. Fills each cell with its own average color at
    /// full resolution. See `dither_core::dither::filters::mosaic`.
    Mosaic {
        input: Option<InputRef>,
        cell_size: u32,
        mod_cell: Option<InputRef>,
    },

    /// Image -> Image. Edge-preserving painterly smoothing. See
    /// `dither_core::dither::filters::kuwahara`.
    Kuwahara {
        input: Option<InputRef>,
        radius: u32,
        mod_radius: Option<InputRef>,
        /// 8 round sectors, blended (softer, painterly).
        sectors8: bool,
    },

    /// Image -> Image. Radial pinch/bulge lens warp. `modulation` is an
    /// optional Modulation input (e.g. a `Sensor`'s output) that scales
    /// `strength` per pixel -- see
    /// `dither_core::dither::filters::pinch_bulge`.
    PinchBulge {
        input: Option<InputRef>,
        modulation: Option<InputRef>,
        strength: f32,
        radius: f32,
        center_x: f32,
        center_y: f32,
    },

    /// Image -> Image. Concentric circular wave displacement.
    /// `modulation` is an optional Modulation input that scales
    /// `amplitude` per pixel, same idea as `PinchBulge`'s. See
    /// `dither_core::dither::filters::ripple`.
    Ripple {
        input: Option<InputRef>,
        modulation: Option<InputRef>,
        amplitude: f32,
        wavelength: f32,
        center_x: f32,
        center_y: f32,
    },

    /// Image -> Modulation. Reads one measurable quantity (`kind` --
    /// brightness, saturation, hue, a single R/G/B channel, or local
    /// edge contrast) per pixel (`area <= 1`) or block-averaged over
    /// `area x area` pixels, output as a raw `Modulation` field meant
    /// to feed a warp/overlay's `modulation` input (or `SensorAdjust`).
    /// Use a `Convert` node if you want to view/route the reading as an
    /// Image instead. See `dither_core::dither::sensors::sensor_read`.
    Sensor {
        input: Option<InputRef>,
        kind: sensors::SensorKind,
        area: u32,
    },

    /// Modulation -> Modulation. Reshapes a sensor reading (or any
    /// Modulation field) with gain, a gamma curve, a smoothing blur,
    /// and an invert -- the "math functions that change the value of
    /// the input sensor data". See
    /// `dither_core::dither::sensors::sensor_adjust`.
    SensorAdjust {
        input: Option<InputRef>,
        gain: f32,
        gamma: f32,
        smooth_radius: u32,
        invert: bool,
    },

    /// Modulation -> Modulation, identity. Spliced inline on a
    /// modulation line purely to observe it: the editor reads this
    /// node's last-cached value straight out of `Graph` (see
    /// `Graph::cached`) and displays its min/max in the node's own UI,
    /// rather than this node doing any computation of its own.
    Monitor { input: Option<InputRef> },

    /// (no input) -> Modulation. A location-based modulation *source*:
    /// emits a `width x height` field whose value varies with pixel
    /// position per `kind` (linear ramp / radial / angular), so a
    /// parameter can be driven differently across the frame without
    /// needing a Sensor (whose field is dictated by image content). See
    /// `dither_core::dither::sensors::field_generate`.
    Field {
        width: u32,
        height: u32,
        kind: sensors::FieldKind,
        cx: f32,
        cy: f32,
        angle_deg: f32,
        phase: f32,
        scale: f32,
    },

    /// (Modulation a, Modulation b) -> Modulation. Combines two
    /// modulation fields with a simple math op (add/sub/mul/div/min/max/
    /// average/difference), then blends the result back toward `a` by
    /// `mix`. Either input may be left unwired, in which case its
    /// `a_const`/`b_const` scalar stands in as a constant field -- so
    /// this doubles as "offset/scale a modulation by a constant" and as
    /// the bridge that lets a plain number drive a modulation line. See
    /// `dither_core::dither::sensors::mod_math`.
    ModMath {
        a: Option<InputRef>,
        b: Option<InputRef>,
        op: sensors::ModOp,
        a_const: f32,
        b_const: f32,
        mix: f32,
    },

    /// (no input) -> Modulation. A *time-based* keyframe curve: emits a
    /// uniform 1x1 Modulation whose value is the curve (`points`)
    /// evaluated at `time` (0..1 through the video). The editor injects
    /// `time` per frame during a video render (and from the working-frame
    /// scrubber while editing). Combine with spatial Field/Sensor fields
    /// via Mod Math for "animated AND spatially-varying". See
    /// `dither_core::dither::sensors::curve_eval`.
    Curve {
        points: Vec<(f32, f32)>,
        time: f32,
    },

    /// Image -> Image. Iso-luminance contour lines (topographic banding).
    /// See `dither_core::dither::effects::contour_lines`.
    ContourLines {
        input: Option<InputRef>,
        bands: u32,
        thickness: u32,
        invert: bool,
    },

    /// Image -> Image. Angled halftone dot screen. See
    /// `dither_core::dither::effects::halftone`.
    Halftone {
        input: Option<InputRef>,
        cell: u32,
        angle_deg: f32,
        shape: effects::HalftoneShape,
        invert: bool,
    },

    /// Image -> Image. Radial chromatic aberration. See
    /// `dither_core::dither::effects::chromatic_aberration`.
    ChromaticAberration { input: Option<InputRef>, amount: f32 },

    /// Image -> Image. Bloom/glow of the bright regions. See
    /// `dither_core::dither::effects::bloom`.
    Bloom {
        input: Option<InputRef>,
        threshold: f32,
        radius: u32,
        intensity: f32,
    },

    /// Image -> Image. Splits one component (R/G/B/Luma/Hue/Sat/Value)
    /// out as grayscale. See `dither_core::dither::effects::extract_channel`.
    ExtractChannel {
        input: Option<InputRef>,
        kind: effects::ChannelKind,
    },

    /// (Image, Image, Image) -> Image. Combines three grayscale sources
    /// as R/G/B or H/S/V. See
    /// `dither_core::dither::effects::combine_channels`.
    CombineChannels {
        a: Option<InputRef>,
        b: Option<InputRef>,
        c: Option<InputRef>,
        mode: effects::JoinMode,
    },

    /// (no input) -> Palette. A built-in retro palette. See
    /// `dither_core::dither::palette::builtin_palette`.
    BuiltinPalette { preset: palette::PalettePreset },

    /// Image -> Image. Four-plane CMYK halftone. See
    /// `dither_core::dither::effects::cmyk_halftone`.
    CmykHalftone {
        input: Option<InputRef>,
        cell: u32,
        /// Misregistration: plate offset (px), screen angle error (deg), seed.
        misreg: [f32; 3],
    },

    /// Image -> Image. Riemersma (Hilbert-curve) error-diffusion dither.
    /// See `dither_core::dither::error_diffusion::riemersma`.
    RiemersmaDither { input: Option<InputRef> },

    FlowField { input: Option<InputRef>, spacing: u32, length: f32, invert: bool },
    AsciiDither {
        input: Option<InputRef>,
        cell: u32,
        invert: bool,
        /// Your own characters (empty = the built-in ramp).
        chars: String,
        /// Characters take the picture's colour.
        colour: bool,
    },
    GradientMap { input: Option<InputRef>, palette_input: Option<InputRef> },
    JpegGlitch { input: Option<InputRef>, quality: f32, block_shift: u32, corruption: f32, seed: u32 },

    /// Passthrough used to "bypass" a node without unwiring it: outputs
    /// its input image unchanged. The editor swaps a node's real kind for
    /// this when its Bypass toggle is on.
    Bypass { input: Option<InputRef> },
    /// A/B switch: outputs input `a` or `b` depending on `use_b`, for
    /// flipping between two sub-chains with one click.
    Switch { a: Option<InputRef>, b: Option<InputRef>, use_b: bool },

    ToneCurve { input: Option<InputRef>, points: Vec<(f32, f32)>, channel: effects::ToneChannel },
    PolarCoords { input: Option<InputRef>, to_polar: bool, cx: f32, cy: f32 },
    Kaleidoscope { input: Option<InputRef>, segments: u32, angle_deg: f32, cx: f32, cy: f32 },
    Twirl {
        input: Option<InputRef>,
        modulation: Option<InputRef>,
        strength_deg: f32,
        radius: f32,
        cx: f32,
        cy: f32,
    },
    TemporalNoise { width: u32, height: u32, scale: u32, seed: u32, speed: f32, time: f32, pattern: u32 },
    /// Video feedback/echo: `prev` (last frame's output, injected by the
    /// editor) is faded by `decay` and mixed with the current frame.
    Feedback { input: Option<InputRef>, prev: Option<ImageRef>, decay: f32, mode: effects::FeedbackMode },

    /// Source: procedural noise image (Perlin/Ridged/Worley/Worley edges),
    /// animated by `time * speed`.
    Noise {
        width: u32,
        height: u32,
        kind: effects::NoiseKind,
        scale: u32,
        octaves: u32,
        seed: u32,
        speed: f32,
        time: f32,
    },
    /// Image -> Image. Multi-stop gradient map: luminance -> ramp color.
    ColorRamp { input: Option<InputRef>, stops: Vec<(f32, [f32; 4])> },
    /// Image -> Image. sRGB -> linear light. Inserted automatically in
    /// front of black/white dithers when linear-light dithering is on.
    Linearize { input: Option<InputRef> },
    /// Image -> Image. Apply a loaded 1D/3D color LUT (`None` = passthrough
    /// until one is loaded), blended with the original by `mix`.
    ApplyLut { input: Option<InputRef>, lut: Option<std::sync::Arc<lut::Lut>>, mix: f32 },
    /// Source: a uniform Modulation value following an audio file's
    /// loudness (`band`) at `seconds` into the timeline:
    /// `floor + (1 - floor) * clamp(envelope * gain)`. Unloaded = 1.0
    /// (neutral, so wiring it in before loading audio changes nothing).
    AudioReactive {
        env: Option<std::sync::Arc<audio::AudioEnvelope>>,
        band: audio::AudioBand,
        seconds: f32,
        gain: f32,
        smooth: f32,
        floor: f32,
    },
    LineContour {
        input: Option<InputRef>,
        modulation: Option<InputRef>,
        spacing: u32,
        thickness: u32,
        amount: f32,
        vertical: bool,
        invert: bool,
        dot_spacing: u32,
        /// Animated per-line wobble (amount 0 = off).
        noise: effects::LineNoise,
    },

    /// Image -> Image. Single-parameter keystone perspective skew. See
    /// `dither_core::dither::filters::perspective_skew`.
    PerspectiveSkew {
        input: Option<InputRef>,
        skew: f32,
        mod_skew: Option<InputRef>,
    },

    /// Image -> Image. Random per-band horizontal slice glitch. See
    /// `dither_core::dither::filters::slice_glitch`.
    SliceGlitch {
        input: Option<InputRef>,
        slice_height: u32,
        max_offset: u32,
        seed: u32,
        mod_offset: Option<InputRef>,
    },

    /// Image -> Image. Bit-mask color-depth crush. See
    /// `dither_core::dither::filters::bit_crush`.
    BitCrush {
        input: Option<InputRef>,
        bits: u32,
        mod_bits: Option<InputRef>,
    },

    /// Image -> Image. Nearest-seed Voronoi cell mosaic. See
    /// `dither_core::dither::filters::voronoi_cells`.
    VoronoiCells {
        input: Option<InputRef>,
        cell_count: u32,
        seed: u32,
        mod_cells: Option<InputRef>,
        /// Outline width (px, 0 = none) and detail-adaptive cells (0..1).
        outline: f32,
        adaptive: f32,
    },

    /// Image -> Image. Crops to a normalized rectangle. See
    /// `dither_core::dither::filters::crop`.
    Crop {
        input: Option<InputRef>,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
    },

    /// Image -> Image. Repeats the image into a larger tiled canvas. See
    /// `dither_core::dither::filters::tile`.
    Tile {
        input: Option<InputRef>,
        repeat_x: u32,
        repeat_y: u32,
        mod_repeat: Option<InputRef>,
    },

    /// Image -> Image. Black-point/white-point/gamma remap.
    /// `mod_black`/`mod_white`/`mod_gamma` are optional Modulation
    /// inputs, each scaling their own parameter per pixel. See
    /// `dither_core::dither::filters::levels`.
    Levels {
        input: Option<InputRef>,
        black_point: f32,
        white_point: f32,
        gamma: f32,
        mod_black: Option<InputRef>,
        mod_white: Option<InputRef>,
        mod_gamma: Option<InputRef>,
    },

    /// Image -> Image. Hard luminance cutoff, no dithering.
    /// `modulation` is an optional Modulation input that scales
    /// `threshold` per pixel. See
    /// `dither_core::dither::filters::threshold_hard`.
    ThresholdHard {
        input: Option<InputRef>,
        threshold: f32,
        modulation: Option<InputRef>,
    },

    /// Image -> Image. Directional edge-relief filter. See
    /// `dither_core::dither::filters::emboss`.
    Emboss {
        input: Option<InputRef>,
        strength: f32,
        angle_deg: f32,
        mod_strength: Option<InputRef>,
    },

    /// Datamosh family (one engine node, five editor nodes -- see
    /// `crossmod::MoshVariant`). Stateful like `Feedback`: `held` is the
    /// previous output and `prev_src` the previous motion-source frame,
    /// both fed back in by the editor on each timeline step. Before
    /// `start_frame` the input passes through; at `start_frame` (or when
    /// there's no valid state) it emits an I-frame (the `keyframe` input
    /// if wired, else the current frame); afterwards each frame is a
    /// motion-compensated "P-frame" of `held`. `capture` is written by
    /// `compute` so the editor can grab this frame's motion source.
    Datamosh {
        input: Option<InputRef>,
        motion: Option<InputRef>,
        keyframe: Option<InputRef>,
        variant: crossmod::MoshVariant,
        block: u32,
        search: u32,
        amplify: f32,
        residual: f32,
        heal: f32,
        start_frame: u32,
        /// Take a fresh keyframe (I-frame) every N frames after the start
        /// (0 = only once, at the start frame).
        refresh_every: u32,
        /// Optional Modulation input: a value >= 0.5 forces a fresh
        /// keyframe on that frame (wire a Beat Pulse / Controller).
        trigger: Option<InputRef>,
        frame: u32,
        prev_src: Option<Buffer>,
        held: Option<Buffer>,
        bloom_pair: Option<(Buffer, Buffer)>,
        capture: std::sync::Arc<std::sync::Mutex<MoshCapture>>,
        /// Finer motion (small blocks + smooth interpolation).
        dense: bool,
    },

    /// (a, b, mask image?, modulation?) -> Image. Blend-mode mix whose
    /// per-pixel amount is `amount * mask * modulation`.
    ModMix {
        a: Option<InputRef>,
        b: Option<InputRef>,
        mask: Option<InputRef>,
        modulation: Option<InputRef>,
        mode: crossmod::MixMode,
        amount: f32,
        invert: bool,
    },

    /// (a, b, modulation?) -> Image. Synth-style A x B modulation.
    SignalMod {
        a: Option<InputRef>,
        b: Option<InputRef>,
        modulation: Option<InputRef>,
        op: crossmod::SignalOp,
        depth: f32,
        freq: f32,
        angle_deg: f32,
    },

    /// (a, b) -> Image. Move one property of B onto A.
    Transfer {
        a: Option<InputRef>,
        b: Option<InputRef>,
        mode: crossmod::TransferMode,
        amount: f32,
        radius: u32,
    },

    /// Source: an LFO as a uniform Modulation value, `min..max`.
    Lfo {
        shape: signals::LfoShape,
        rate_hz: f32,
        phase: f32,
        duty: f32,
        min: f32,
        max: f32,
        seed: u32,
        seconds: f32,
    },

    /// Source: an attack/decay pulse on each detected audio beat (or a
    /// BPM metronome), as a uniform Modulation value.
    BeatPulse {
        env: Option<std::sync::Arc<audio::AudioEnvelope>>,
        band: audio::AudioBand,
        sensitivity: f32,
        min_gap: f32,
        use_bpm: bool,
        bpm: f32,
        attack: f32,
        decay: f32,
        seconds: f32,
    },

    /// Image -> Modulation. One statistic of the whole image (brightness,
    /// saturation, motion, ...) times `gain`. Motion compares against
    /// `prev` (the editor feeds back the previous frame via `capture`).
    ImageStats {
        input: Option<InputRef>,
        kind: signals::StatKind,
        gain: f32,
        invert: bool,
        prev: Option<Buffer>,
        capture: std::sync::Arc<std::sync::Mutex<MoshCapture>>,
    },

    /// (image, map?) -> Image. Time displacement / slit-scan over the
    /// last frames (`history[0]` = previous frame).
    TimeDisplace {
        input: Option<InputRef>,
        map: Option<InputRef>,
        history: Vec<std::sync::Arc<Buffer>>,
        mode: tape::SlitMode,
        depth: u32,
        block: u32,
        smooth: bool,
        capture: std::sync::Arc<std::sync::Mutex<MoshCapture>>,
    },

    /// (size image?) -> Image. A shape/gradient mask, white on black, the
    /// size of the optional `input` image (else `width x height`).
    ShapeMask {
        input: Option<InputRef>,
        width: u32,
        height: u32,
        shape: crossmod::MaskShape,
        cx: f32,
        cy: f32,
        w: f32,
        h: f32,
        angle_deg: f32,
        feather: f32,
        invert: bool,
    },

    /// Image -> Image. Per-pixel R/G/B expressions (see `expr::pixel_script`).
    PixelScript {
        input: Option<InputRef>,
        r: String,
        g: String,
        b: String,
        time: f32,
        /// Soundtrack now: level, bass, mid, treble, beat (all 0..1).
        sound: [f32; 5],
    },

    /// Image -> Image. Per-band sideways jitter + flicker (`tape::scan_jitter`).
    ScanJitter {
        input: Option<InputRef>,
        band: u32,
        amount: f32,
        flicker: f32,
        frame: u32,
        seed: u32,
    },

    /// (image, guide?) -> Image. One of the `fx::FxKind` effects with its
    /// generic parameter block. `prev` is the previous output (Afterglow).
    Fx {
        input: Option<InputRef>,
        guide: Option<InputRef>,
        /// Extra image inputs for kinds that need more than two (Mask
        /// Merge: mask, source). `None` for everything else.
        extra: [Option<InputRef>; 2],
        kind: fx::FxKind,
        params: [f32; 8],
        text: String,
        time: f32,
        prev: Option<ImageRef>,
        /// Previous *input* frame (Depth from Motion, Interlace combing).
        prev_src: Option<ImageRef>,
        /// Where this frame's input is stored for next time (see `prev_src`).
        capture: Option<std::sync::Arc<std::sync::Mutex<MoshCapture>>>,
    },

    /// (image?) -> Palette. An edited swatch list; with `live`, unlocked
    /// swatches follow the input picture's colours each frame.
    PaletteEdit {
        input: Option<InputRef>,
        colors: Vec<[f32; 4]>,
        locks: Vec<bool>,
        count: u32,
        bits: u32,
        live: bool,
    },

    /// Image -> Image. VHS tape emulation.
    Vhs {
        input: Option<InputRef>,
        bleed: f32,
        tracking: f32,
        noise: f32,
        wobble: f32,
        fade: f32,
        frame: u32,
        seed: u32,
    },
}

/// What a `Datamosh` node saw on its last evaluation, for the editor to
/// store as next frame's state.
#[derive(Default, Debug)]
pub struct MoshCapture {
    /// This frame's motion source (already resized to the output size).
    pub src: Option<Buffer>,
    /// Bloom only: the (prev, cur) source pair whose motion gets repeated.
    pub pair: Option<(Buffer, Buffer)>,
    /// False while before `start_frame` (state should be cleared).
    pub active: bool,
}

impl NodeKind {
    /// For black/white (binary) dither nodes, a mutable handle to their
    /// image input -- so the editor can splice a `Linearize` node in front
    /// of them for linear-light dithering. `None` for every other kind
    /// (color/palette dithers compare against sRGB palette colors, and
    /// multi-level quantizers output gray levels, so linearizing their
    /// input would shift the result rather than correct it).
    pub fn binary_dither_input_mut(&mut self) -> Option<&mut Option<InputRef>> {
        match self {
            NodeKind::ErrorDiffusion { input, .. }
            | NodeKind::OrderedDither { input, .. }
            | NodeKind::RandomThreshold { input }
            | NodeKind::RiemersmaDither { input }
            | NodeKind::ModulatedDiffuse { input, .. }
            | NodeKind::Halftone { input, .. } => Some(input),
            _ => None,
        }
    }

    /// This node's input slots, in port order. `None` means an unwired
    /// port (Phase 3's editor would show this as an empty socket).
    pub fn input_refs(&self) -> Vec<Option<InputRef>> {
        match self {
            NodeKind::ImageInput { .. } => vec![],
            NodeKind::Grayscale { input } => vec![*input],
            NodeKind::BayerPattern { .. } => vec![],
            NodeKind::OrderedDither { input, pattern } => vec![*input, *pattern],
            NodeKind::ErrorDiffusion { input, .. } => vec![*input],
            NodeKind::RandomThreshold { input } => vec![*input],
            NodeKind::ModulatedDiffuse {
                input,
                mod_line,
                mod_warp,
                ..
            } => vec![*input, *mod_line, *mod_warp],
            NodeKind::Invert { input } => vec![*input],
            NodeKind::Downscale { input, mod_factor, .. } => vec![*input, *mod_factor],
            NodeKind::UpscaleNearest { input, mod_factor, .. } => vec![*input, *mod_factor],
            NodeKind::Blend { a, b, mix_input, .. } => vec![*a, *b, *mix_input],
            NodeKind::Quantize { input, mod_levels, .. } => vec![*input, *mod_levels],
            NodeKind::ColorDither { input, .. } => vec![*input],
            NodeKind::ClusteredDotPattern { .. } => vec![],
            NodeKind::MathExpr { input, .. } => vec![*input],
            NodeKind::SolidColor { .. } => vec![],
            NodeKind::SampleColor { input, .. } => vec![*input],
            NodeKind::Duotone {
                input,
                shadow_input,
                highlight_input,
                ..
            } => vec![*input, *shadow_input, *highlight_input],
            NodeKind::ColorGrid {
                input,
                mod_mix,
                mod_opacity,
                ..
            } => vec![*input, *mod_mix, *mod_opacity],
            NodeKind::Mask { a, b, mask, .. } => vec![*a, *b, *mask],
            NodeKind::ChannelShift { input, .. } => vec![*input],
            NodeKind::PixelSort { input, .. } => vec![*input],
            NodeKind::BlockDisplace { input, mod_offset, .. } => vec![*input, *mod_offset],
            NodeKind::NoiseOverlay { input, modulation, .. } => vec![*input, *modulation],
            NodeKind::ImageOutput { input } => vec![*input],
            NodeKind::Split { input } => vec![*input],
            NodeKind::Composite { a, b, .. } => vec![*a, *b],
            NodeKind::Blur { input, mod_radius, .. } => vec![*input, *mod_radius],
            NodeKind::Sharpen { input, mod_amount, .. } => vec![*input, *mod_amount],
            NodeKind::EdgeDetect { input } => vec![*input],
            NodeKind::BrightnessContrast {
                input,
                mod_brightness,
                mod_contrast,
                ..
            } => vec![*input, *mod_brightness, *mod_contrast],
            NodeKind::Gamma { input, modulation, .. } => vec![*input, *modulation],
            NodeKind::HsvAdjust {
                input,
                mod_hue,
                mod_sat,
                mod_val,
                ..
            } => vec![*input, *mod_hue, *mod_sat, *mod_val],
            NodeKind::Vignette { input, strength_input, .. } => vec![*input, *strength_input],
            NodeKind::FlipRotate { input, .. } => vec![*input],
            NodeKind::Checkerboard { .. } => vec![],
            NodeKind::Bars { .. } => vec![],
            NodeKind::Gradient { .. } => vec![],
            NodeKind::StripesPattern { .. } => vec![],
            NodeKind::PatternExpr { .. } => vec![],
            NodeKind::PatternWarp { input, .. } => vec![*input],
            NodeKind::DomainWarp { input, mod_amount, .. } => vec![*input, *mod_amount],
            NodeKind::Scanlines { input, mod_strength, .. } => vec![*input, *mod_strength],
            NodeKind::DisplaceImage { input, map, mod_strength, .. } => vec![*input, *map, *mod_strength],
            NodeKind::DisplacePattern { input, map, .. } => vec![*input, *map],
            NodeKind::PatternPreview { input, .. } => vec![*input],
            NodeKind::ImageToPattern { input, .. } => vec![*input],
            NodeKind::Number { .. } => vec![],
            NodeKind::ColorToScalar { input } => vec![*input],
            NodeKind::ScalarToColor { input } => vec![*input],
            NodeKind::Convert { input, .. } => vec![*input],
            NodeKind::PaletteExtract { input, .. } => vec![*input],
            NodeKind::PaletteFromRegion { input, .. } => vec![*input],
            NodeKind::PaletteQuantize { input, palette_input } => vec![*input, *palette_input],
            NodeKind::PaletteDither { input, palette_input, .. } => vec![*input, *palette_input],
            NodeKind::BlueNoisePattern { .. } => vec![],
            NodeKind::HueRotate { input, modulation, .. } => vec![*input, *modulation],
            NodeKind::ColorBalance {
                input,
                mod_shadows,
                mod_midtones,
                mod_highlights,
                ..
            } => vec![*input, *mod_shadows, *mod_midtones, *mod_highlights],
            NodeKind::Mosaic { input, mod_cell, .. } => vec![*input, *mod_cell],
            NodeKind::Kuwahara { input, mod_radius, .. } => vec![*input, *mod_radius],
            NodeKind::PinchBulge { input, modulation, .. } => vec![*input, *modulation],
            NodeKind::Ripple { input, modulation, .. } => vec![*input, *modulation],
            NodeKind::Sensor { input, .. } => vec![*input],
            NodeKind::SensorAdjust { input, .. } => vec![*input],
            NodeKind::Monitor { input } => vec![*input],
            NodeKind::Field { .. } => vec![],
            NodeKind::ModMath { a, b, .. } => vec![*a, *b],
            NodeKind::Curve { .. } => vec![],
            NodeKind::ContourLines { input, .. } => vec![*input],
            NodeKind::Halftone { input, .. } => vec![*input],
            NodeKind::ChromaticAberration { input, .. } => vec![*input],
            NodeKind::Bloom { input, .. } => vec![*input],
            NodeKind::ExtractChannel { input, .. } => vec![*input],
            NodeKind::CombineChannels { a, b, c, .. } => vec![*a, *b, *c],
            NodeKind::BuiltinPalette { .. } => vec![],
            NodeKind::CmykHalftone { input, .. } => vec![*input],
            NodeKind::RiemersmaDither { input, .. } => vec![*input],
            NodeKind::FlowField { input, .. } => vec![*input],
            NodeKind::AsciiDither { input, .. } => vec![*input],
            NodeKind::GradientMap { input, palette_input } => vec![*input, *palette_input],
            NodeKind::JpegGlitch { input, .. } => vec![*input],
            NodeKind::LineContour { input, modulation, .. } => vec![*input, *modulation],
            NodeKind::Bypass { input } => vec![*input],
            NodeKind::Switch { a, b, .. } => vec![*a, *b],
            NodeKind::ToneCurve { input, .. } => vec![*input],
            NodeKind::PolarCoords { input, .. } => vec![*input],
            NodeKind::Kaleidoscope { input, .. } => vec![*input],
            NodeKind::Twirl { input, modulation, .. } => vec![*input, *modulation],
            NodeKind::TemporalNoise { .. } => vec![],
            NodeKind::Feedback { input, .. } => vec![*input],
            NodeKind::Noise { .. } => vec![],
            NodeKind::ColorRamp { input, .. } => vec![*input],
            NodeKind::Linearize { input } => vec![*input],
            NodeKind::ApplyLut { input, .. } => vec![*input],
            NodeKind::AudioReactive { .. } => vec![],
            NodeKind::PerspectiveSkew { input, mod_skew, .. } => vec![*input, *mod_skew],
            NodeKind::SliceGlitch { input, mod_offset, .. } => vec![*input, *mod_offset],
            NodeKind::BitCrush { input, mod_bits, .. } => vec![*input, *mod_bits],
            NodeKind::VoronoiCells { input, mod_cells, .. } => vec![*input, *mod_cells],
            NodeKind::Crop { input, .. } => vec![*input],
            NodeKind::Tile { input, mod_repeat, .. } => vec![*input, *mod_repeat],
            NodeKind::Levels {
                input,
                mod_black,
                mod_white,
                mod_gamma,
                ..
            } => vec![*input, *mod_black, *mod_white, *mod_gamma],
            NodeKind::ThresholdHard { input, modulation, .. } => vec![*input, *modulation],
            NodeKind::Emboss { input, mod_strength, .. } => vec![*input, *mod_strength],
            NodeKind::Datamosh { input, motion, keyframe, trigger, .. } => vec![*input, *motion, *keyframe, *trigger],
            NodeKind::ModMix { a, b, mask, modulation, .. } => vec![*a, *b, *mask, *modulation],
            NodeKind::SignalMod { a, b, modulation, .. } => vec![*a, *b, *modulation],
            NodeKind::Transfer { a, b, .. } => vec![*a, *b],
            NodeKind::Lfo { .. } | NodeKind::BeatPulse { .. } => vec![],
            NodeKind::ImageStats { input, .. } => vec![*input],
            NodeKind::TimeDisplace { input, map, .. } => vec![*input, *map],
            NodeKind::Vhs { input, .. } => vec![*input],
            NodeKind::ScanJitter { input, .. } => vec![*input],
            NodeKind::Fx { input, guide, extra, .. } => vec![*input, *guide, extra[0], extra[1]],
            NodeKind::PaletteEdit { input, .. } => vec![*input],
            NodeKind::ShapeMask { input, .. } => vec![*input],
            NodeKind::PixelScript { input, .. } => vec![*input],
        }
    }

    /// Run this node given its already-evaluated inputs (in the same
    /// order as `input_refs()`). `None` in `inputs` means that slot's
    /// wire hasn't been evaluated to a value -- but any `None` at a
    /// slot this node actually reads from is a `MissingInput` error;
    /// slots the node doesn't use for that variant just aren't touched.
    ///
    /// `gpu` is Phase 5's optional accelerator (see `crate::gpu`) --
    /// `None` from the caller, or a GPU-path failure inside a node that
    /// does try it, both mean "run the CPU implementation instead";
    /// every node's *result* is identical either way, only its speed
    /// differs. Only `OrderedDither` currently looks at `gpu` at all;
    /// every other arm ignores the parameter entirely.
    pub fn compute(&self, inputs: &[Option<Value>], gpu: Option<&dyn crate::gpu::GpuAccelerator>) -> Result<Value, NodeError> {
        match self {
            NodeKind::ImageInput { image } => Ok(Value::Image(image.clone())),

            NodeKind::Grayscale { .. } => {
                let img = expect_image(inputs, 0)?;
                let luma = img.to_grayscale_f32();
                Ok(Value::img(Buffer::from_luma_f32(img.width, img.height, &luma)))
            }

            NodeKind::BayerPattern { size, invert, binarize, threshold, contrast } => {
                let matrix = ordered::bayer_matrix(*size);
                let height = matrix.len();
                let width = matrix.first().map(Vec::len).unwrap_or(0);
                let mut data: Vec<f32> = matrix.into_iter().flatten().collect();
                patterns::apply_pattern_adjustments(&mut data, *invert, *binarize, *threshold, *contrast);
                Ok(Value::Pattern(PatternMatrix { width, height, data }))
            }

            NodeKind::OrderedDither { .. } => {
                let img = expect_image(inputs, 0)?;
                let pattern = expect_pattern(inputs, 1)?;
                let gray = img.to_grayscale_f32();
                // Try the GPU path first (Phase 5); `None` from either
                // "no accelerator was offered" or "the accelerator
                // couldn't do it right now" both fall through to the
                // exact same CPU function, so the result is identical
                // regardless of which path actually ran.
                let mask = gpu
                    .and_then(|g| g.ordered_dither(&gray, img.width, img.height, &pattern))
                    .unwrap_or_else(|| ordered_dither_with_pattern(&gray, img.width, img.height, &pattern));
                Ok(Value::img(Buffer::from_bw_mask(img.width, img.height, &mask)))
            }

            NodeKind::ErrorDiffusion { kernel, serpentine, space, .. } => {
                let img = expect_image(inputs, 0)?;
                let mut gray = img.to_grayscale_f32();
                if *space != 0 {
                    gray.par_iter_mut().for_each(|v| *v = fx_extra::tone_space(*v, *space));
                }
                let mask = error_diffusion::diffuse_ex(&gray, img.width, img.height, *kernel, *serpentine);
                Ok(Value::img(Buffer::from_bw_mask(img.width, img.height, &mask)))
            }

            NodeKind::RandomThreshold { .. } => {
                let img = expect_image(inputs, 0)?;
                let gray = img.to_grayscale_f32();
                let mask = random::random_threshold(&gray, img.width, img.height);
                Ok(Value::img(Buffer::from_bw_mask(img.width, img.height, &mask)))
            }

            NodeKind::ModulatedDiffuse {
                line_scale, warp_scale, ..
            } => {
                let img = expect_image(inputs, 0)?;
                let gray = img.to_grayscale_f32();
                let mod_line = optional_modulation(inputs, 1)?;
                let mod_warp = optional_modulation(inputs, 2)?;
                let mask = wave::modulated_diffuse(
                    &gray,
                    img.width,
                    img.height,
                    *line_scale,
                    *warp_scale,
                    mod_slice(&mod_line),
                    mod_slice(&mod_warp),
                );
                Ok(Value::img(Buffer::from_bw_mask(img.width, img.height, &mask)))
            }

            NodeKind::Invert { .. } => {
                let mut out = Arc::unwrap_or_clone(expect_image(inputs, 0)?);
                for px in out.pixels.chunks_exact_mut(4) {
                    px[0] = 255 - px[0];
                    px[1] = 255 - px[1];
                    px[2] = 255 - px[2];
                    // alpha untouched
                }
                Ok(Value::img(out))
            }

            NodeKind::Downscale { factor, .. } => {
                let img = expect_image(inputs, 0)?;
                let s = modulation_scalar(inputs, 1)?.unwrap_or(1.0);
                let f = ((*factor as f32) * s).round().max(1.0) as u32;
                Ok(Value::img(resize::downscale_box(&img, f)))
            }

            NodeKind::UpscaleNearest { factor, .. } => {
                let img = expect_image(inputs, 0)?;
                let s = modulation_scalar(inputs, 1)?.unwrap_or(1.0);
                let factor = ((*factor as f32) * s).round().max(1.0) as u32;
                let target_w = img.width.saturating_mul(factor).max(1);
                let target_h = img.height.saturating_mul(factor).max(1);
                Ok(Value::img(resize::upscale_nearest(&img, target_w, target_h)))
            }

            NodeKind::Blend { mix, .. } => {
                let a = expect_image(inputs, 0)?;
                let b = expect_image(inputs, 1)?;
                let mix = optional_scalar(inputs, 2, *mix)?.clamp(0.0, 1.0);
                let (w, h) = (a.width, a.height);
                // If sizes differ (e.g. one branch went through
                // Downscale and the other didn't), resample `b` onto
                // `a`'s size via nearest-neighbor rather than erroring --
                // `upscale_nearest` is a general resize despite the name,
                // it works shrinking a larger `b` down just as well.
                let b = if b.width != w || b.height != h {
                    Arc::new(resize::upscale_nearest(&b, w, h))
                } else {
                    b
                };

                let mut out = Buffer::new(w, h);
                {
                    out.pixels
                        .par_iter_mut()
                        .zip(a.pixels.par_iter().zip(b.pixels.par_iter()))
                        .for_each(|(o, (&x, &y))| *o = (x as f32 * (1.0 - mix) + y as f32 * mix).round() as u8);
                }
                Ok(Value::img(out))
            }

            NodeKind::Quantize { levels, kernel, .. } => {
                let img = expect_image(inputs, 0)?;
                let gray = img.to_grayscale_f32();
                let s = modulation_scalar(inputs, 1)?.unwrap_or(1.0);
                let lv = ((*levels as f32) * s).round().max(2.0) as u32;
                let out = quantize::quantize_diffuse(&gray, img.width, img.height, lv, *kernel);
                Ok(Value::img(Buffer::from_luma_f32(img.width, img.height, &out)))
            }

            NodeKind::ColorDither { levels, kernel, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(quantize::color_dither(&img, *levels, *kernel)))
            }

            NodeKind::ClusteredDotPattern { size, invert, binarize, threshold, contrast } => {
                let matrix = halftone::clustered_dot_matrix(*size);
                let height = matrix.len();
                let width = matrix.first().map(Vec::len).unwrap_or(0);
                let mut data: Vec<f32> = matrix.into_iter().flatten().collect();
                patterns::apply_pattern_adjustments(&mut data, *invert, *binarize, *threshold, *contrast);
                Ok(Value::Pattern(PatternMatrix { width, height, data }))
            }

            NodeKind::MathExpr { expression, .. } => {
                let img = expect_image(inputs, 0)?;
                let compiled = CompiledExpr::compile(expression).map_err(|e| NodeError::Expression(e.to_string()))?;
                let gray = img.to_grayscale_f32();
                let out = expr::apply_expr(&gray, img.width, img.height, &compiled);
                Ok(Value::img(Buffer::from_luma_f32(img.width, img.height, &out)))
            }

            NodeKind::SolidColor { color } => Ok(Value::Color(*color)),

            NodeKind::SampleColor { point, chunk_radius, .. } => {
                let img = expect_image(inputs, 0)?;
                let sampled = match point {
                    Some((x, y)) => color::sample_color_chunk(&img, *x, *y, *chunk_radius),
                    None => color::average_color(&img),
                };
                Ok(Value::Color(sampled))
            }

            NodeKind::Duotone {
                shadow_default,
                highlight_default,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                let shadow = match inputs.get(1).and_then(Option::as_ref) {
                    Some(Value::Color(c)) => *c,
                    Some(other) => return Err(NodeError::TypeMismatch(other.type_name())),
                    None => *shadow_default,
                };
                let highlight = match inputs.get(2).and_then(Option::as_ref) {
                    Some(Value::Color(c)) => *c,
                    Some(other) => return Err(NodeError::TypeMismatch(other.type_name())),
                    None => *highlight_default,
                };
                let gray = img.to_grayscale_f32();
                Ok(Value::img(color::duotone(&gray, img.width, img.height, shadow, highlight)))
            }

            NodeKind::ColorGrid {
                interval,
                sample_radius,
                brightness_mix,
                opacity,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                let mod_mix = optional_modulation(inputs, 1)?;
                let mod_opacity = optional_modulation(inputs, 2)?;
                Ok(Value::img(color::color_grid(
                    &img,
                    *interval,
                    *sample_radius,
                    *brightness_mix,
                    *opacity,
                    mod_slice(&mod_mix),
                    mod_slice(&mod_opacity),
                )))
            }

            NodeKind::Mask { invert, .. } => {
                let a = expect_image(inputs, 0)?;
                let b = expect_image(inputs, 1)?;
                let (w, h) = (a.width, a.height);
                // Same "resample rather than error on a size mismatch"
                // policy as `Blend`.
                let b = if b.width != w || b.height != h {
                    Arc::new(resize::upscale_nearest(&b, w, h))
                } else {
                    b
                };
                let mask_img = resolve_map_as_image(inputs, 2, w, h)?;
                Ok(Value::img(color::mask_blend(&a, &b, &mask_img, *invert)))
            }

            NodeKind::ChannelShift {
                shift_r,
                shift_g,
                shift_b,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(glitch::channel_shift(&img, *shift_r, *shift_g, *shift_b)))
            }

            NodeKind::PixelSort {
                threshold_low,
                threshold_high,
                vertical,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(glitch::pixel_sort(&img, *threshold_low, *threshold_high, *vertical)))
            }

            NodeKind::BlockDisplace {
                block_size,
                max_offset,
                seed,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                let s = modulation_scalar(inputs, 1)?.unwrap_or(1.0);
                let off = ((*max_offset as f32) * s).round().max(0.0) as u32;
                Ok(Value::img(glitch::block_displace(&img, *block_size, off, *seed)))
            }

            NodeKind::NoiseOverlay { amount, seed, .. } => {
                let img = expect_image(inputs, 0)?;
                let modulation = optional_modulation(inputs, 1)?;
                let modulation_ref = modulation.as_ref().map(|(m, w, h)| (m.as_slice(), *w, *h));
                Ok(Value::img(glitch::noise_overlay(&img, *amount, *seed, modulation_ref)))
            }

            NodeKind::ImageOutput { .. } => expect_image(inputs, 0).map(Value::Image),

            NodeKind::Split { .. } => expect_image(inputs, 0).map(Value::Image),

            NodeKind::Composite { mode, .. } => {
                let a = expect_image(inputs, 0)?;
                let b = expect_image(inputs, 1)?;
                Ok(Value::img(composite::composite(&a, &b, *mode)))
            }

            NodeKind::Blur { radius, .. } => {
                let img = expect_image(inputs, 0)?;
                // Per-time modulation: scale the radius uniformly by the
                // wired field's mean (a Curve animates it over the video).
                let s = modulation_scalar(inputs, 1)?.unwrap_or(1.0);
                let r = ((*radius as f32) * s).round().max(0.0) as u32;
                if let Some(out) = gpu.and_then(|g| g.box_blur(&img, r)) {
                    return Ok(Value::img(out));
                }
                Ok(Value::img(filters::box_blur(&img, r)))
            }

            NodeKind::Sharpen { amount, radius, .. } => {
                let img = expect_image(inputs, 0)?;
                let mod_amount = optional_modulation(inputs, 1)?;
                let blur = |b: &Buffer, r: u32| gpu.and_then(|g| g.box_blur(b, r)).unwrap_or_else(|| filters::box_blur(b, r));
                Ok(Value::img(filters::sharpen_with(&img, *amount, *radius, mod_slice(&mod_amount), &blur)))
            }

            NodeKind::EdgeDetect { .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(filters::edge_detect(&img)))
            }

            NodeKind::BrightnessContrast { brightness, contrast, .. } => {
                let img = expect_image(inputs, 0)?;
                let mod_brightness = optional_modulation(inputs, 1)?;
                let mod_contrast = optional_modulation(inputs, 2)?;
                Ok(Value::img(filters::brightness_contrast(
                    &img,
                    *brightness,
                    *contrast,
                    mod_slice(&mod_brightness),
                    mod_slice(&mod_contrast),
                )))
            }

            NodeKind::Gamma { gamma, .. } => {
                let img = expect_image(inputs, 0)?;
                let modulation = optional_modulation(inputs, 1)?;
                Ok(Value::img(filters::gamma(&img, *gamma, mod_slice(&modulation))))
            }

            NodeKind::HsvAdjust {
                hue_shift,
                sat_mul,
                val_mul,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                let mod_hue = optional_modulation(inputs, 1)?;
                let mod_sat = optional_modulation(inputs, 2)?;
                let mod_val = optional_modulation(inputs, 3)?;
                Ok(Value::img(filters::hsv_adjust(
                    &img,
                    *hue_shift,
                    *sat_mul,
                    *val_mul,
                    mod_slice(&mod_hue),
                    mod_slice(&mod_sat),
                    mod_slice(&mod_val),
                )))
            }

            NodeKind::Vignette { strength, radius, .. } => {
                let img = expect_image(inputs, 0)?;
                let strength = optional_scalar(inputs, 1, *strength)?;
                Ok(Value::img(filters::vignette(&img, strength, *radius)))
            }

            NodeKind::FlipRotate { mode, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(filters::flip_rotate(&img, *mode)))
            }

            NodeKind::Checkerboard {
                width,
                height,
                cell_size,
                color_a,
                color_b,
            } => Ok(Value::img(generators::checkerboard(
                (*width).max(1),
                (*height).max(1),
                *cell_size,
                *color_a,
                *color_b,
            ))),

            NodeKind::Bars {
                width,
                height,
                angle_deg,
                spacing,
                thickness,
                softness,
                color_a,
                color_b,
            } => Ok(Value::img(generators::bars(
                (*width).max(1),
                (*height).max(1),
                *angle_deg,
                *spacing,
                *thickness,
                *softness,
                *color_a,
                *color_b,
            ))),

            NodeKind::Gradient {
                width,
                height,
                vertical,
                color_a,
                color_b,
            } => Ok(Value::img(generators::gradient(
                (*width).max(1),
                (*height).max(1),
                *vertical,
                *color_a,
                *color_b,
            ))),

            NodeKind::StripesPattern {
                size,
                angle_deg,
                phase,
                spacing,
                thickness,
                hard_edge,
                invert,
                binarize,
                threshold,
                contrast,
            } => {
                let matrix = patterns::stripes_matrix(*size, *angle_deg, *phase, *spacing, *thickness, *hard_edge);
                let height = matrix.len();
                let width = matrix.first().map(Vec::len).unwrap_or(0);
                let mut data: Vec<f32> = matrix.into_iter().flatten().collect();
                patterns::apply_pattern_adjustments(&mut data, *invert, *binarize, *threshold, *contrast);
                Ok(Value::Pattern(PatternMatrix { width, height, data }))
            }

            NodeKind::PatternExpr { size, expression, invert, binarize, threshold, contrast } => {
                let compiled = CompiledExpr::compile(expression).map_err(|e| NodeError::Expression(e.to_string()))?;
                let matrix = patterns::expr_matrix(*size, &compiled);
                let height = matrix.len();
                let width = matrix.first().map(Vec::len).unwrap_or(0);
                let mut data: Vec<f32> = matrix.into_iter().flatten().collect();
                patterns::apply_pattern_adjustments(&mut data, *invert, *binarize, *threshold, *contrast);
                Ok(Value::Pattern(PatternMatrix { width, height, data }))
            }

            NodeKind::PatternWarp { amount, scale, .. } => {
                let pattern = expect_pattern(inputs, 0)?;
                let data = patterns::warp_grid(&pattern.data, pattern.width, pattern.height, *amount, *scale);
                Ok(Value::Pattern(PatternMatrix {
                    width: pattern.width,
                    height: pattern.height,
                    data,
                }))
            }

            NodeKind::DomainWarp { amount, scale, .. } => {
                let img = expect_image(inputs, 0)?;
                let mod_amount = optional_modulation(inputs, 1)?;
                Ok(Value::img(filters::domain_warp(&img, *amount, *scale, mod_slice(&mod_amount))))
            }

            NodeKind::Scanlines {
                spacing,
                thickness,
                strength,
                vertical,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                let mod_strength = optional_modulation(inputs, 1)?;
                Ok(Value::img(filters::scanlines(
                    &img,
                    *spacing,
                    *thickness,
                    *strength,
                    *vertical,
                    mod_slice(&mod_strength),
                )))
            }

            NodeKind::DisplaceImage {
                x_strength, y_strength, ..
            } => {
                let img = expect_image(inputs, 0)?;
                // The map port's declared type is switchable in the
                // editor (Image or Pattern -- see `retype_input_port` in
                // node_editor.rs), so whatever actually arrives here
                // could legitimately be either; accept both rather than
                // hard-requiring Image, converting a Pattern map to a
                // same-size grayscale image first.
                let map = resolve_map_as_image(inputs, 1, img.width, img.height)?;
                // mod_strength is input index 2 (after input, map) -- scales
                // both axes uniformly for per-time (Curve) modulation.
                let s = modulation_scalar(inputs, 2)?.unwrap_or(1.0);
                Ok(Value::img(filters::displace(&img, &map, *x_strength * s, *y_strength * s)))
            }

            NodeKind::DisplacePattern { amount, .. } => {
                let pattern = expect_pattern(inputs, 0)?;
                // Same flexibility as DisplaceImage's map, mirrored: an
                // Image map gets downsampled into a same-size grid.
                let map = resolve_map_as_pattern(inputs, 1, pattern.width, pattern.height)?;
                let data = patterns::displace_grid(
                    &pattern.data,
                    pattern.width,
                    pattern.height,
                    &map.data,
                    map.width,
                    map.height,
                    *amount,
                );
                Ok(Value::Pattern(PatternMatrix {
                    width: pattern.width,
                    height: pattern.height,
                    data,
                }))
            }

            NodeKind::PatternPreview { width, height, .. } => {
                let pattern = expect_pattern(inputs, 0)?;
                let (w, h) = ((*width).max(1), (*height).max(1));
                let mut luma = vec![0.0f32; (w * h) as usize];
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        luma[y * w as usize + x] = pattern.get(x, y);
                    }
                }
                Ok(Value::img(Buffer::from_luma_f32(w, h, &luma)))
            }

            NodeKind::ImageToPattern { cells_w, cells_h, equalize, .. } => {
                let img = expect_image(inputs, 0)?;
                let gray = img.to_grayscale_f32();
                let mut data = patterns::image_to_grid(&gray, img.width, img.height, *cells_w, *cells_h);
                if *equalize && data.len() > 1 {
                    let mut order: Vec<usize> = (0..data.len()).collect();
                    order.sort_by(|&a, &b| data[a].partial_cmp(&data[b]).unwrap_or(std::cmp::Ordering::Equal));
                    let n = data.len() as f32;
                    let mut ranked = vec![0.0f32; data.len()];
                    for (rank, &i) in order.iter().enumerate() {
                        ranked[i] = (rank as f32 + 0.5) / n;
                    }
                    data = ranked;
                }
                Ok(Value::Pattern(PatternMatrix {
                    width: (*cells_w).max(1) as usize,
                    height: (*cells_h).max(1) as usize,
                    data,
                }))
            }

            NodeKind::Number { value } => Ok(Value::Scalar(*value)),

            NodeKind::ColorToScalar { .. } => {
                let color = expect_color(inputs, 0)?;
                let luma = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2];
                Ok(Value::Scalar(luma))
            }

            NodeKind::ScalarToColor { .. } => {
                let v = expect_scalar(inputs, 0)?;
                Ok(Value::Color([v, v, v, 1.0]))
            }

            NodeKind::Convert {
                to,
                cells_w,
                cells_h,
                render_width,
                render_height,
                palette_size,
                ..
            } => {
                let value = inputs.get(0).and_then(Option::as_ref).ok_or(NodeError::MissingInput)?;
                convert_value(value, *to, *cells_w, *cells_h, *render_width, *render_height, *palette_size)
            }

            NodeKind::PaletteExtract { colors, clip, .. } => {
                let img = expect_image(inputs, 0)?;
                let src = clip.as_deref().unwrap_or(&img);
                Ok(Value::Palette(palette::extract_palette(src, *colors)))
            }

            NodeKind::PaletteFromRegion { x, y, radius, colors, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::Palette(palette::extract_palette_region(&img, *x, *y, *radius, *colors)))
            }

            NodeKind::PaletteQuantize { .. } => {
                let img = expect_image(inputs, 0)?;
                let pal = expect_palette(inputs, 1)?;
                Ok(Value::img(palette::palette_quantize(&img, &pal)))
            }

            NodeKind::PaletteDither { matrix_size, .. } => {
                let img = expect_image(inputs, 0)?;
                let pal = expect_palette(inputs, 1)?;
                Ok(Value::img(palette::yliluoma_dither(&img, &pal, *matrix_size)))
            }

            NodeKind::BlueNoisePattern { size, seed, invert, binarize, threshold, contrast } => {
                let matrix = patterns::blue_noise_matrix(*size, *seed);
                let height = matrix.len();
                let width = matrix.first().map(Vec::len).unwrap_or(0);
                let mut data: Vec<f32> = matrix.into_iter().flatten().collect();
                patterns::apply_pattern_adjustments(&mut data, *invert, *binarize, *threshold, *contrast);
                Ok(Value::Pattern(PatternMatrix { width, height, data }))
            }

            NodeKind::HueRotate { degrees, .. } => {
                let img = expect_image(inputs, 0)?;
                let modulation = optional_modulation(inputs, 1)?;
                Ok(Value::img(filters::hue_rotate(&img, *degrees, mod_slice(&modulation))))
            }

            NodeKind::ColorBalance {
                shadows,
                midtones,
                highlights,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                let mod_shadows = optional_modulation(inputs, 1)?;
                let mod_midtones = optional_modulation(inputs, 2)?;
                let mod_highlights = optional_modulation(inputs, 3)?;
                Ok(Value::img(filters::color_balance(
                    &img,
                    *shadows,
                    *midtones,
                    *highlights,
                    mod_slice(&mod_shadows),
                    mod_slice(&mod_midtones),
                    mod_slice(&mod_highlights),
                )))
            }

            NodeKind::Mosaic { cell_size, .. } => {
                let img = expect_image(inputs, 0)?;
                let s = modulation_scalar(inputs, 1)?.unwrap_or(1.0);
                let cell = ((*cell_size as f32) * s).round().max(1.0) as u32;
                Ok(Value::img(filters::mosaic(&img, cell)))
            }

            NodeKind::Kuwahara { radius, sectors8, .. } => {
                let img = expect_image(inputs, 0)?;
                let s = modulation_scalar(inputs, 1)?.unwrap_or(1.0);
                let r = ((*radius as f32) * s).round().max(1.0) as u32;
                if *sectors8 {
                    return Ok(Value::img(fx_extra::kuwahara8(&img, r)));
                }
                Ok(Value::img(filters::kuwahara(&img, r)))
            }

            NodeKind::PinchBulge {
                strength,
                radius,
                center_x,
                center_y,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                let modulation = optional_modulation(inputs, 1)?;
                let modulation_ref = modulation.as_ref().map(|(m, w, h)| (m.as_slice(), *w, *h));
                Ok(Value::img(filters::pinch_bulge(
                    &img,
                    *strength,
                    *radius,
                    *center_x,
                    *center_y,
                    modulation_ref,
                )))
            }

            NodeKind::Ripple {
                amplitude,
                wavelength,
                center_x,
                center_y,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                let modulation = optional_modulation(inputs, 1)?;
                let modulation_ref = modulation.as_ref().map(|(m, w, h)| (m.as_slice(), *w, *h));
                Ok(Value::img(filters::ripple(
                    &img,
                    *amplitude,
                    *wavelength,
                    *center_x,
                    *center_y,
                    modulation_ref,
                )))
            }

            NodeKind::Sensor { kind, area, .. } => {
                let img = expect_image(inputs, 0)?;
                let out = sensors::sensor_read(&img, *kind, *area);
                Ok(Value::Modulation(ModulationMap {
                    width: img.width,
                    height: img.height,
                    data: out,
                }))
            }

            NodeKind::SensorAdjust {
                gain,
                gamma,
                smooth_radius,
                invert,
                ..
            } => {
                let m = expect_modulation(inputs, 0)?;
                let out = sensors::sensor_adjust(&m.data, m.width, m.height, *gain, *gamma, *smooth_radius, *invert);
                Ok(Value::Modulation(ModulationMap {
                    width: m.width,
                    height: m.height,
                    data: out,
                }))
            }

            NodeKind::PerspectiveSkew { skew, .. } => {
                let img = expect_image(inputs, 0)?;
                let s = modulation_scalar(inputs, 1)?.unwrap_or(1.0);
                Ok(Value::img(filters::perspective_skew(&img, *skew * s)))
            }

            NodeKind::SliceGlitch {
                slice_height,
                max_offset,
                seed,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                let s = modulation_scalar(inputs, 1)?.unwrap_or(1.0);
                let off = ((*max_offset as f32) * s).round().max(0.0) as u32;
                Ok(Value::img(filters::slice_glitch(&img, *slice_height, off, *seed)))
            }

            NodeKind::BitCrush { bits, .. } => {
                let img = expect_image(inputs, 0)?;
                let mod_bits = optional_modulation(inputs, 1)?;
                Ok(Value::img(filters::bit_crush(&img, *bits, mod_slice(&mod_bits))))
            }

            NodeKind::VoronoiCells { cell_count, seed, outline, adaptive, .. } => {
                let img = expect_image(inputs, 0)?;
                let s = modulation_scalar(inputs, 1)?.unwrap_or(1.0);
                let cells = ((*cell_count as f32) * s).round().max(1.0) as u32;
                if *outline > 0.0 || *adaptive > 0.0 {
                    return Ok(Value::img(fx_extra::voronoi_ex(&img, cells, *seed, *outline, *adaptive)));
                }
                Ok(Value::img(filters::voronoi_cells(&img, cells, *seed)))
            }

            NodeKind::Crop { x0, y0, x1, y1, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(filters::crop(&img, *x0, *y0, *x1, *y1)))
            }

            NodeKind::Tile { repeat_x, repeat_y, .. } => {
                let img = expect_image(inputs, 0)?;
                let s = modulation_scalar(inputs, 1)?.unwrap_or(1.0);
                let rx = ((*repeat_x as f32) * s).round().max(1.0) as u32;
                let ry = ((*repeat_y as f32) * s).round().max(1.0) as u32;
                Ok(Value::img(filters::tile(&img, rx, ry)))
            }

            NodeKind::Levels {
                black_point,
                white_point,
                gamma,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                let mod_black = optional_modulation(inputs, 1)?;
                let mod_white = optional_modulation(inputs, 2)?;
                let mod_gamma = optional_modulation(inputs, 3)?;
                Ok(Value::img(filters::levels(
                    &img,
                    *black_point,
                    *white_point,
                    *gamma,
                    mod_slice(&mod_black),
                    mod_slice(&mod_white),
                    mod_slice(&mod_gamma),
                )))
            }

            NodeKind::ThresholdHard { threshold, .. } => {
                let img = expect_image(inputs, 0)?;
                let modulation = optional_modulation(inputs, 1)?;
                Ok(Value::img(filters::threshold_hard(&img, *threshold, mod_slice(&modulation))))
            }

            NodeKind::Monitor { .. } => expect_modulation(inputs, 0).map(Value::Modulation),

            NodeKind::Field {
                width,
                height,
                kind,
                cx,
                cy,
                angle_deg,
                phase,
                scale,
            } => {
                let data = sensors::field_generate(*width, *height, *kind, *cx, *cy, *angle_deg, *phase, *scale);
                Ok(Value::Modulation(ModulationMap {
                    width: (*width).max(1),
                    height: (*height).max(1),
                    data,
                }))
            }

            NodeKind::ModMath {
                op,
                a_const,
                b_const,
                mix,
                ..
            } => {
                let a = optional_modulation(inputs, 0)?;
                let b = optional_modulation(inputs, 1)?;
                let a_fallback = [*a_const];
                let b_fallback = [*b_const];
                let (adata, aw, ah) = match &a {
                    Some((d, w, h)) => (d.as_slice(), *w, *h),
                    None => (&a_fallback[..], 1u32, 1u32),
                };
                let (bdata, bw, bh) = match &b {
                    Some((d, w, h)) => (d.as_slice(), *w, *h),
                    None => (&b_fallback[..], 1u32, 1u32),
                };
                // Output resolution follows whichever input is a real
                // field (prefer a); two constants collapse to 1x1, which
                // resamples up to whatever consumes it.
                let (ow, oh) = if let Some((_, w, h)) = &a {
                    (*w, *h)
                } else if let Some((_, w, h)) = &b {
                    (*w, *h)
                } else {
                    (1u32, 1u32)
                };
                let data = sensors::mod_math(adata, aw, ah, bdata, bw, bh, ow, oh, *op, *mix);
                Ok(Value::Modulation(ModulationMap {
                    width: ow,
                    height: oh,
                    data,
                }))
            }

            NodeKind::Curve { points, time } => {
                let v = sensors::curve_eval(points, *time);
                Ok(Value::Modulation(ModulationMap {
                    width: 1,
                    height: 1,
                    data: vec![v],
                }))
            }

            NodeKind::ContourLines { bands, thickness, invert, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(effects::contour_lines(&img, *bands, *thickness, *invert)))
            }

            NodeKind::Halftone { cell, angle_deg, shape, invert, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(effects::halftone(&img, *cell, *angle_deg, *shape, *invert)))
            }

            NodeKind::ChromaticAberration { amount, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(effects::chromatic_aberration(&img, *amount)))
            }

            NodeKind::Bloom {
                threshold,
                radius,
                intensity,
                ..
            } => {
                let img = expect_image(inputs, 0)?;
                let blur = |b: &Buffer, r: u32| gpu.and_then(|g| g.box_blur(b, r)).unwrap_or_else(|| filters::box_blur(b, r));
                Ok(Value::img(effects::bloom_with(&img, *threshold, *radius, *intensity, &blur)))
            }

            NodeKind::ExtractChannel { kind, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(effects::extract_channel(&img, *kind)))
            }

            NodeKind::CombineChannels { mode, .. } => {
                let a = expect_image(inputs, 0)?;
                let b = expect_image(inputs, 1)?;
                let c = expect_image(inputs, 2)?;
                Ok(Value::img(effects::combine_channels(&a, &b, &c, *mode)))
            }

            NodeKind::BuiltinPalette { preset } => Ok(Value::Palette(palette::builtin_palette(*preset))),

            NodeKind::CmykHalftone { cell, misreg, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(effects::cmyk_halftone_ex(&img, *cell, misreg[0], misreg[1], misreg[2] as u32)))
            }

            NodeKind::RiemersmaDither { .. } => {
                let img = expect_image(inputs, 0)?;
                let gray = img.to_grayscale_f32();
                let mask = error_diffusion::riemersma(&gray, img.width, img.height);
                Ok(Value::img(Buffer::from_bw_mask(img.width, img.height, &mask)))
            }

            NodeKind::FlowField { spacing, length, invert, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(effects::flow_field(&img, *spacing, *length, *invert)))
            }

            NodeKind::AsciiDither { cell, invert, chars, colour, .. } => {
                let img = expect_image(inputs, 0)?;
                if !chars.trim().is_empty() || *colour {
                    let set = if chars.trim().is_empty() { " .:+o*#@" } else { chars.as_str() };
                    return Ok(Value::img(fx_extra::ascii_custom(&img, *cell, *invert, set, *colour)));
                }
                Ok(Value::img(effects::ascii_dither(&img, *cell, *invert)))
            }

            NodeKind::GradientMap { .. } => {
                let img = expect_image(inputs, 0)?;
                let pal = expect_palette(inputs, 1)?;
                Ok(Value::img(effects::gradient_map(&img, &pal)))
            }

            NodeKind::JpegGlitch { quality, block_shift, corruption, seed, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(effects::jpeg_glitch(&img, *quality, *block_shift, *corruption, *seed)))
            }

            // Passes its input through unchanged, whatever its type (a
            // bypassed effect, or a reroute dot).
            NodeKind::Bypass { .. } => inputs.first().cloned().flatten().ok_or(NodeError::MissingInput),

            NodeKind::Switch { use_b, .. } => {
                // Pick the selected input; fall back to the other if the
                // chosen one isn't wired, so a half-wired switch still
                // shows something rather than erroring.
                let idx = if *use_b { 1 } else { 0 };
                let other = if *use_b { 0 } else { 1 };
                let img = expect_image(inputs, idx).or_else(|_| expect_image(inputs, other))?;
                Ok(Value::Image(img))
            }

            NodeKind::ToneCurve { points, channel, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(effects::tone_curve(&img, points, *channel)))
            }

            NodeKind::PolarCoords { to_polar, cx, cy, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(filters::polar_coords(&img, *to_polar, *cx, *cy)))
            }

            NodeKind::Kaleidoscope { segments, angle_deg, cx, cy, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(filters::kaleidoscope(&img, *segments, *angle_deg, *cx, *cy)))
            }

            NodeKind::Twirl { strength_deg, radius, cx, cy, .. } => {
                let img = expect_image(inputs, 0)?;
                let modulation = optional_modulation(inputs, 1)?;
                Ok(Value::img(filters::twirl(&img, *strength_deg, *radius, *cx, *cy, mod_slice(&modulation))))
            }

            NodeKind::TemporalNoise { width, height, scale, seed, speed, time, pattern } => {
                Ok(Value::img(effects::temporal_noise_pattern(*width, *height, *scale, *seed, *speed, *time, *pattern)))
            }

            NodeKind::Feedback { prev, decay, mode, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(effects::feedback(&img, prev.as_deref(), *decay, *mode)))
            }

            NodeKind::Noise { width, height, kind, scale, octaves, seed, speed, time } => Ok(Value::img(
                effects::noise_image(*width, *height, *kind, *scale, *octaves, *seed, *speed, *time),
            )),

            NodeKind::ColorRamp { stops, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(effects::color_ramp(&img, stops)))
            }

            NodeKind::Linearize { .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(effects::linearize(&img)))
            }

            NodeKind::AudioReactive { env, band, seconds, gain, smooth, floor } => {
                let v = match env {
                    Some(e) => {
                        let level = (e.sample(*band, *seconds, *smooth) * gain).clamp(0.0, 1.0);
                        let fl = floor.clamp(0.0, 1.0);
                        fl + (1.0 - fl) * level
                    }
                    None => 1.0,
                };
                Ok(Value::Modulation(ModulationMap { width: 1, height: 1, data: vec![v] }))
            }

            NodeKind::ApplyLut { lut: table, mix, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(match table {
                    Some(t) => Value::img(lut::apply_lut(&img, t, *mix)),
                    None => Value::Image(img),
                })
            }

            NodeKind::LineContour { spacing, thickness, amount, vertical, invert, dot_spacing, noise, .. } => {
                let img = expect_image(inputs, 0)?;
                let modulation = optional_modulation(inputs, 1)?;
                if let Some(out) = gpu.and_then(|g| {
                    g.line_contour(&img, *spacing, *thickness, *amount, *vertical, *invert, *dot_spacing, mod_slice(&modulation), *noise)
                }) {
                    return Ok(Value::img(out));
                }
                Ok(Value::img(effects::line_contour_noisy(
                    &img, *spacing, *thickness, *amount, *vertical, *invert, *dot_spacing, mod_slice(&modulation), *noise,
                )))
            }

            NodeKind::Emboss { strength, angle_deg, .. } => {
                let img = expect_image(inputs, 0)?;
                let mod_strength = optional_modulation(inputs, 1)?;
                Ok(Value::img(filters::emboss(&img, *strength, *angle_deg, mod_slice(&mod_strength))))
            }

            NodeKind::Datamosh {
                variant,
                block,
                search,
                amplify,
                residual,
                heal,
                start_frame,
                refresh_every,
                frame,
                prev_src,
                held,
                bloom_pair,
                capture,
                dense,
                ..
            } => {
                use crossmod::MoshVariant as V;
                let img = expect_image(inputs, 0)?;
                let (w, h) = (img.width, img.height);
                // Motion source: the separate "motion" input for Transfer
                // (falls back to the input when unwired), else the input.
                let src = match (*variant, optional_image(inputs, 1)?) {
                    (V::Transfer, Some(m)) => crossmod::fit(&m, w, h),
                    _ => Buffer::clone(&img),
                };
                let active = *frame >= *start_frame;
                let valid = |b: &Option<Buffer>| b.as_ref().is_some_and(|b| b.width == w && b.height == h);
                // Fresh keyframe (I-frame) on a refresh beat or a trigger.
                let since = frame.saturating_sub(*start_frame);
                let refresh = *refresh_every > 0 && since > 0 && since % *refresh_every == 0;
                let triggered = modulation_scalar(inputs, 3)?.is_some_and(|v| v >= 0.5);
                let mosh_now = active && *frame > *start_frame && valid(held) && valid(prev_src) && !refresh && !triggered;
                let mut new_pair = None;
                let out = if !active {
                    Buffer::clone(&img)
                } else if !mosh_now {
                    // I-frame: the keyframe image (Transition / any variant
                    // with it wired), else the current frame.
                    match optional_image(inputs, 2)? {
                        Some(k) => crossmod::fit(&k, w, h),
                        None => Buffer::clone(&img),
                    }
                } else {
                    let held = held.as_ref().unwrap();
                    let prev = prev_src.as_ref().unwrap();
                    let pair_ok = bloom_pair
                        .as_ref()
                        .is_some_and(|(a, b)| a.width == w && a.height == h && b.width == w && b.height == h);
                    let (p0, p1) = if *variant == V::Bloom && pair_ok {
                        let (a, b) = bloom_pair.as_ref().unwrap();
                        (a.clone(), b.clone())
                    } else {
                        if *variant == V::Bloom {
                            new_pair = Some((prev.clone(), src.clone()));
                        }
                        (prev.clone(), src.clone())
                    };
                    let accel = |a: &[f32], b: &[f32], w: u32, h: u32, blk: u32, s: i32, st: u32| {
                        gpu.and_then(|g| g.motion_search(a, b, w, h, blk, s, st))
                    };
                    let blk = if *dense { (*block / 4).max(2) } else { *block };
                    let field = crossmod::motion_vectors_with(&p0, &p1, blk, *search, &accel);
                    let params = crossmod::MoshParams {
                        amplify: *amplify,
                        residual: *residual,
                        heal: *heal,
                        smooth: *variant == V::Smear || *dense,
                    };
                    crossmod::mosh_apply(held, &img, &field, &p0, &p1, &params)
                };
                if let Ok(mut c) = capture.lock() {
                    c.src = Some(src);
                    c.active = active;
                    c.pair = new_pair;
                }
                Ok(Value::img(out))
            }

            NodeKind::ModMix { mode, amount, invert, .. } => {
                let a = expect_image(inputs, 0)?;
                let b = expect_image(inputs, 1)?;
                let mask = optional_image(inputs, 2)?;
                let modulation = optional_modulation(inputs, 3)?;
                Ok(Value::img(crossmod::mod_mix(&a, &b, mask.as_deref(), mod_slice(&modulation), *mode, *amount, *invert)))
            }

            NodeKind::SignalMod { op, depth, freq, angle_deg, .. } => {
                let a = expect_image(inputs, 0)?;
                let b = expect_image(inputs, 1)?;
                let modulation = optional_modulation(inputs, 2)?;
                Ok(Value::img(crossmod::signal_mod(&a, &b, *op, *depth, *freq, *angle_deg, mod_slice(&modulation))))
            }

            NodeKind::Transfer { mode, amount, radius, .. } => {
                let a = expect_image(inputs, 0)?;
                let b = expect_image(inputs, 1)?;
                Ok(Value::img(crossmod::transfer(&a, &b, *mode, *amount, *radius)))
            }

            NodeKind::Lfo { shape, rate_hz, phase, duty, min, max, seed, seconds } => {
                let v = signals::lfo_value(*shape, *seconds, *rate_hz, *phase, *duty, *seed);
                let v = min + (max - min) * v;
                Ok(Value::Modulation(ModulationMap { width: 1, height: 1, data: vec![v] }))
            }

            NodeKind::BeatPulse { env, band, sensitivity, min_gap, use_bpm, bpm, attack, decay, seconds } => {
                let v = if *use_bpm {
                    let period = 60.0 / bpm.max(1.0);
                    let dt = seconds.rem_euclid(period);
                    audio::pulse_since(dt, *attack, *decay)
                } else {
                    match env {
                        Some(e) => {
                            let beats = audio::detect_beats(e, *band, *sensitivity, *min_gap);
                            audio::pulse_at(&beats, *seconds, *attack, *decay)
                        }
                        None => 0.0,
                    }
                };
                Ok(Value::Modulation(ModulationMap { width: 1, height: 1, data: vec![v.clamp(0.0, 1.0)] }))
            }

            NodeKind::ImageStats { kind, gain, invert, prev, capture, .. } => {
                let img = expect_image(inputs, 0)?;
                let mut v = (signals::image_stat(&img, *kind, prev.as_ref()) * gain).clamp(0.0, 1.0);
                if *invert {
                    v = 1.0 - v;
                }
                if *kind == signals::StatKind::Motion {
                    if let Ok(mut c) = capture.lock() {
                        c.src = Some(Arc::unwrap_or_clone(img));
                        c.active = true;
                    }
                }
                Ok(Value::Modulation(ModulationMap { width: 1, height: 1, data: vec![v] }))
            }

            NodeKind::TimeDisplace { history, mode, depth, block, smooth, capture, .. } => {
                let img = expect_image(inputs, 0)?;
                let map = optional_image(inputs, 1)?;
                let mut frames: Vec<&Buffer> = vec![&*img];
                for f in history.iter().take(depth.saturating_sub(1) as usize) {
                    if f.width == img.width && f.height == img.height {
                        frames.push(f.as_ref());
                    }
                }
                let out = tape::time_displace(&frames, map.as_deref(), *mode, *block, *smooth);
                drop(frames);
                if let Ok(mut c) = capture.lock() {
                    c.src = Some(Arc::unwrap_or_clone(img));
                    c.active = true;
                }
                Ok(Value::img(out))
            }

            NodeKind::ShapeMask { width, height, shape, cx, cy, w, h, angle_deg, feather, invert, .. } => {
                let (ow, oh) = match optional_image(inputs, 0)? {
                    Some(img) => (img.width, img.height),
                    None => ((*width).max(1), (*height).max(1)),
                };
                Ok(Value::img(crossmod::shape_mask(ow, oh, *shape, *cx, *cy, *w, *h, *angle_deg, *feather, *invert)))
            }

            NodeKind::PixelScript { r, g, b, time, sound, .. } => {
                let img = expect_image(inputs, 0)?;
                let c = |src: &str| expr::CompiledExpr::compile(src).map_err(|e| NodeError::Expression(format!("{src}: {e:?}")));
                let (er, eg, eb) = (c(r)?, c(g)?, c(b)?);
                Ok(Value::img(expr::pixel_script(&img, &er, &eg, &eb, *time, *sound)))
            }

            NodeKind::PaletteEdit { colors, locks, count, bits, live, .. } => {
                let mut out = colors.clone();
                if *live {
                    if let Some(img) = optional_image(inputs, 0)? {
                        let src = palette::extract_palette(&img, (*count).max(1));
                        out.resize(src.len().max(out.len()), [0.0, 0.0, 0.0, 1.0]);
                        for (i, c) in src.into_iter().enumerate() {
                            if !locks.get(i).copied().unwrap_or(false) {
                                out[i] = c;
                            }
                        }
                    }
                }
                let levels = ((1u32 << (*bits).clamp(1, 8)) - 1) as f32;
                for c in out.iter_mut() {
                    for v in c.iter_mut().take(3) {
                        *v = (v.clamp(0.0, 1.0) * levels).round() / levels;
                    }
                }
                if out.is_empty() {
                    out.push([0.0, 0.0, 0.0, 1.0]);
                }
                Ok(Value::Palette(out))
            }

            NodeKind::Fx { kind, params, text, time, prev, prev_src, capture, .. } => {
                let img = expect_image(inputs, 0)?;
                let guide = optional_image(inputs, 1)?;
                if let Some(c) = capture {
                    if let Ok(mut c) = c.lock() {
                        c.src = Some(Buffer::clone(&img));
                        c.active = true;
                    }
                }
                if *kind == fx::FxKind::CodecRoundtrip {
                    return match CODEC_HOOK.get() {
                        Some(f) => f(&img, params).map(Value::img).map_err(NodeError::Expression),
                        None => Ok(Value::Image(img)),
                    };
                }
                if *kind == fx::FxKind::Shader {
                    // Needs the GPU; without one the picture passes through.
                    return match gpu.and_then(|g| g.custom_shader(&img, text, params, *time)) {
                        Some(Ok(b)) => Ok(Value::img(b)),
                        Some(Err(e)) => Err(NodeError::Expression(format!("Shader: {e}"))),
                        None => Ok(Value::Image(img)),
                    };
                }
                let blur = |b: &Buffer, r: u32| gpu.and_then(|g| g.box_blur(b, r)).unwrap_or_else(|| filters::box_blur(b, r));
                if *kind == fx::FxKind::MaskMerge {
                    let mask = optional_image(inputs, 2)?;
                    let source = optional_image(inputs, 3)?;
                    return Ok(Value::img(fx::mask_merge(&img, guide.as_deref(), mask.as_deref(), source.as_deref(), params, &blur)));
                }
                Ok(Value::img(fx::run_with(*kind, &img, guide.as_deref(), params, text, *time, prev.as_deref(), prev_src.as_deref(), &blur)))
            }

            NodeKind::ScanJitter { band, amount, flicker, frame, seed, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(tape::scan_jitter(&img, *band, *amount, *flicker, *frame, *seed)))
            }

            NodeKind::Vhs { bleed, tracking, noise, wobble, fade, frame, seed, .. } => {
                let img = expect_image(inputs, 0)?;
                Ok(Value::img(tape::vhs(&img, *bleed, *tracking, *noise, *wobble, *fade, *frame, *seed)))
            }
        }
    }

    /// A handful of node kinds produce a second, differently-typed
    /// output alongside their primary one (`compute`'s result) --
    /// currently just `Sensor`, whose primary output is its
    /// `Modulation` reading (`compute`, output `0`, meant to drive a
    /// warp/overlay's `modulation` input) and whose secondary output
    /// (this method, output `1`) is simply its own source Image passed
    /// through unchanged, so a Sensor can sit inline in an Image chain
    /// -- feeding its modulation reading off to one side -- without an
    /// explicit Split node just to keep the original image flowing.
    /// Returns `None` for every other node kind -- still a single
    /// output, same as before this method existed.
    pub fn compute_secondary(&self, inputs: &[Option<Value>], _gpu: Option<&dyn crate::gpu::GpuAccelerator>) -> Option<Result<Value, NodeError>> {
        match self {
            NodeKind::Sensor { .. } => Some(expect_image(inputs, 0).map(Value::Image)),
            _ => None,
        }
    }
}

/// Ordered dithering against an arbitrary (possibly non-Bayer) pattern,
/// e.g. one produced by a future blue-noise or halftone generator node.
fn ordered_dither_with_pattern(gray: &[f32], width: u32, height: u32, pattern: &PatternMatrix) -> Vec<f32> {
    let w = width as usize;
    let mut mask = vec![0.0f32; gray.len()];
    if w == 0 {
        return mask;
    }
    // One rayon task per row.
    mask.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, m) in row.iter_mut().enumerate() {
            *m = if gray[y * w + x] < pattern.get(x, y) { 0.0 } else { 1.0 };
        }
    });
    let _ = height;
    mask
}

/// Every from/to combination `NodeKind::Convert` can produce. Same-type
/// pairs (`Image -> Image`, etc.) are a plain passthrough clone -- kept
/// as real match arms rather than special-cased away, so picking the
/// same type twice in the editor's dropdowns is a harmless no-op
/// instead of an error. Cross-type conversions reuse existing
/// dither-core building blocks wherever one already existed for the
/// same shape of conversion elsewhere in this graph (e.g. Image->Pattern
/// here is the same `patterns::image_to_grid` call `ImageToPattern`
/// uses); the handful with no existing precedent (Palette<->Pattern,
/// Color/Scalar->Pattern) use the simplest defensible approach noted
/// inline.
fn convert_value(
    value: &Value,
    to: ConvertKind,
    cells_w: u32,
    cells_h: u32,
    render_width: u32,
    render_height: u32,
    palette_size: u32,
) -> Result<Value, NodeError> {
    let rw = render_width.max(1);
    let rh = render_height.max(1);
    let pal_n = palette_size.max(1) as usize;
    let grid_size = cells_w.max(1) as usize;

    match value {
        Value::Image(img) => match to {
            ConvertKind::Image => Ok(Value::Image(img.clone())),
            ConvertKind::Pattern => {
                let gray = img.to_grayscale_f32();
                let data = patterns::image_to_grid(&gray, img.width, img.height, cells_w.max(1), cells_h.max(1));
                Ok(Value::Pattern(PatternMatrix {
                    width: cells_w.max(1) as usize,
                    height: cells_h.max(1) as usize,
                    data,
                }))
            }
            ConvertKind::Color => Ok(Value::Color(color::average_color(img))),
            ConvertKind::Scalar => {
                let c = color::average_color(img);
                Ok(Value::Scalar(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]))
            }
            ConvertKind::Palette => Ok(Value::Palette(palette::extract_palette(img, pal_n as u32))),
            ConvertKind::Modulation => Ok(Value::Modulation(ModulationMap {
                width: img.width,
                height: img.height,
                data: img.to_grayscale_f32(),
            })),
        },

        Value::Pattern(p) => match to {
            ConvertKind::Pattern => Ok(Value::Pattern(p.clone())),
            ConvertKind::Image => {
                let (w, h) = (rw as usize, rh as usize);
                let mut luma = vec![0.0f32; w * h];
                for y in 0..h {
                    for x in 0..w {
                        luma[y * w + x] = p.get(x, y);
                    }
                }
                Ok(Value::img(Buffer::from_luma_f32(rw, rh, &luma)))
            }
            ConvertKind::Scalar => {
                let avg = if p.data.is_empty() { 0.0 } else { p.data.iter().sum::<f32>() / p.data.len() as f32 };
                Ok(Value::Scalar(avg))
            }
            ConvertKind::Color => {
                let avg = if p.data.is_empty() { 0.0 } else { p.data.iter().sum::<f32>() / p.data.len() as f32 };
                Ok(Value::Color([avg, avg, avg, 1.0]))
            }
            ConvertKind::Palette => {
                // No existing precedent for Pattern -> Palette, so this
                // is the simplest defensible approach: sort the grid's
                // values, then take `pal_n` evenly-spaced percentile
                // values as grayscale swatches -- a poor man's
                // median-cut over a 1D (luminance-only) signal instead
                // of median-cut's usual 3D RGB space.
                let mut sorted = p.data.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let mut out = Vec::with_capacity(pal_n);
                for i in 0..pal_n {
                    let idx = if sorted.is_empty() { 0 } else { (i * sorted.len() / pal_n).min(sorted.len() - 1) };
                    let v = sorted.get(idx).copied().unwrap_or(0.0);
                    out.push([v, v, v, 1.0]);
                }
                Ok(Value::Palette(out))
            }
            ConvertKind::Modulation => {
                let (w, h) = (grid_size as u32, grid_size as u32);
                let mut data = vec![0.0f32; grid_size * grid_size];
                for y in 0..grid_size {
                    for x in 0..grid_size {
                        data[y * grid_size + x] = p.get(x, y);
                    }
                }
                Ok(Value::Modulation(ModulationMap { width: w.max(1), height: h.max(1), data }))
            }
        },

        Value::Color(c) => match to {
            ConvertKind::Color => Ok(Value::Color(*c)),
            ConvertKind::Scalar => Ok(Value::Scalar(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])),
            ConvertKind::Image => Ok(Value::img(generators::solid_fill(rw, rh, *c))),
            ConvertKind::Palette => Ok(Value::Palette(vec![*c])),
            ConvertKind::Pattern => {
                // No existing precedent for Color -> Pattern either: a
                // flat grid at the color's luminance, same shape as
                // Scalar -> Pattern below.
                let luma = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                Ok(Value::Pattern(PatternMatrix {
                    width: grid_size,
                    height: grid_size,
                    data: vec![luma; grid_size * grid_size],
                }))
            }
            ConvertKind::Modulation => {
                let luma = (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]).clamp(0.0, 1.0);
                Ok(Value::Modulation(ModulationMap { width: 1, height: 1, data: vec![luma] }))
            }
        },

        Value::Scalar(v) => match to {
            ConvertKind::Scalar => Ok(Value::Scalar(*v)),
            ConvertKind::Color => Ok(Value::Color([*v, *v, *v, 1.0])),
            ConvertKind::Image => Ok(Value::img(generators::solid_fill(rw, rh, [*v, *v, *v, 1.0]))),
            ConvertKind::Palette => Ok(Value::Palette(vec![[*v, *v, *v, 1.0]])),
            ConvertKind::Pattern => Ok(Value::Pattern(PatternMatrix {
                width: grid_size,
                height: grid_size,
                data: vec![v.clamp(0.0, 1.0); grid_size * grid_size],
            })),
            ConvertKind::Modulation => Ok(Value::Modulation(ModulationMap {
                width: 1,
                height: 1,
                data: vec![v.clamp(0.0, 1.0)],
            })),
        },

        Value::Palette(pal) => match to {
            ConvertKind::Palette => Ok(Value::Palette(pal.clone())),
            ConvertKind::Image => Ok(Value::img(palette::palette_stripes(rw, rh, pal))),
            ConvertKind::Color => {
                if pal.is_empty() {
                    return Ok(Value::Color([0.0, 0.0, 0.0, 1.0]));
                }
                let mut sum = [0.0f32; 4];
                for c in pal {
                    for i in 0..4 {
                        sum[i] += c[i];
                    }
                }
                let n = pal.len() as f32;
                Ok(Value::Color([sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n]))
            }
            ConvertKind::Scalar => {
                if pal.is_empty() {
                    return Ok(Value::Scalar(0.0));
                }
                let avg: f32 =
                    pal.iter().map(|c| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]).sum::<f32>() / pal.len() as f32;
                Ok(Value::Scalar(avg))
            }
            ConvertKind::Pattern => {
                // No existing precedent for Palette -> Pattern: a
                // `grid_size x grid_size` grid, cycling through the
                // palette's colors' luminances in row-major order (so
                // it's at least a legible, tileable representation of
                // the palette rather than a single flat value).
                let mut data = vec![0.0f32; grid_size * grid_size];
                if !pal.is_empty() {
                    for (i, slot) in data.iter_mut().enumerate() {
                        let c = pal[i % pal.len()];
                        *slot = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                    }
                }
                Ok(Value::Pattern(PatternMatrix { width: grid_size, height: grid_size, data }))
            }
            ConvertKind::Modulation => {
                // Same cycling approach as Palette -> Pattern above, at
                // a fixed 1D `grid_size`-long strip rather than a 2D
                // grid, since a Modulation field has no inherent aspect
                // ratio expectation.
                let n = grid_size.max(1);
                let mut data = vec![0.0f32; n];
                if !pal.is_empty() {
                    for (i, slot) in data.iter_mut().enumerate() {
                        let c = pal[i % pal.len()];
                        *slot = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                    }
                }
                Ok(Value::Modulation(ModulationMap { width: n as u32, height: 1, data }))
            }
        },

        Value::Modulation(m) => match to {
            ConvertKind::Modulation => Ok(Value::Modulation(m.clone())),
            ConvertKind::Image => Ok(Value::img(Buffer::from_luma_f32(m.width.max(1), m.height.max(1), &m.data))),
            ConvertKind::Scalar => {
                let avg = if m.data.is_empty() { 0.0 } else { m.data.iter().sum::<f32>() / m.data.len() as f32 };
                Ok(Value::Scalar(avg))
            }
            ConvertKind::Color => {
                let avg = if m.data.is_empty() { 0.0 } else { m.data.iter().sum::<f32>() / m.data.len() as f32 };
                Ok(Value::Color([avg, avg, avg, 1.0]))
            }
            ConvertKind::Pattern => Ok(Value::Pattern(PatternMatrix {
                width: m.width.max(1) as usize,
                height: m.height.max(1) as usize,
                data: m.data.clone(),
            })),
            ConvertKind::Palette => {
                // Same percentile-sampling approach as Pattern ->
                // Palette above -- a Modulation field is exactly the
                // same "grid of numbers" shape as a Pattern.
                let mut sorted = m.data.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let mut out = Vec::with_capacity(pal_n);
                for i in 0..pal_n {
                    let idx = if sorted.is_empty() { 0 } else { (i * sorted.len() / pal_n).min(sorted.len() - 1) };
                    let v = sorted.get(idx).copied().unwrap_or(0.0);
                    out.push([v, v, v, 1.0]);
                }
                Ok(Value::Palette(out))
            }
        },
    }
}

/// An optional Image input: `None` when unwired, error on a wrong type.
fn optional_image(inputs: &[Option<Value>], idx: usize) -> Result<Option<ImageRef>, NodeError> {
    match inputs.get(idx).and_then(Option::as_ref) {
        Some(Value::Image(b)) => Ok(Some(b.clone())),
        Some(other) => Err(NodeError::TypeMismatch(other.type_name())),
        None => Ok(None),
    }
}

/// Cheap: images travel as `Arc<Buffer>`, so this is a refcount bump,
/// not a pixel copy. Nodes that need to mutate use `Arc::unwrap_or_clone`.
fn expect_image(inputs: &[Option<Value>], idx: usize) -> Result<ImageRef, NodeError> {
    match inputs.get(idx).and_then(Option::as_ref) {
        Some(Value::Image(b)) => Ok(b.clone()),
        Some(other) => Err(NodeError::TypeMismatch(other.type_name())),
        None => Err(NodeError::MissingInput),
    }
}

/// Reads an optional Modulation input (e.g. `PinchBulge`/`Ripple`/
/// `NoiseOverlay`'s `modulation` port) as a raw `[0, 1]` value field
/// plus its own width/height for resampling -- `None` if the port
/// simply isn't wired (the normal, backward-compatible case), a hard
/// error if it's wired to the wrong type, same as every other typed
/// port in this graph. Modulation ports are typed `Modulation`, not
/// `Image` -- feed them a `Sensor` (optionally reshaped by
/// `SensorAdjust`), or a `Convert` node if you need to derive one from
/// something else.
fn optional_modulation(inputs: &[Option<Value>], idx: usize) -> Result<Option<(Vec<f32>, u32, u32)>, NodeError> {
    match inputs.get(idx).and_then(Option::as_ref) {
        Some(Value::Modulation(m)) => Ok(Some((m.data.clone(), m.width, m.height))),
        Some(other) => Err(NodeError::TypeMismatch(other.type_name())),
        None => Ok(None),
    }
}

/// Narrows an already-resolved `optional_modulation` result down to the
/// borrowed-slice shape every `filters`/`glitch` modulation parameter
/// expects, saving every call site the same `.as_ref().map(...)`.
fn mod_slice(opt: &Option<(Vec<f32>, u32, u32)>) -> Option<(&[f32], u32, u32)> {
    opt.as_ref().map(|(m, w, h)| (m.as_slice(), *w, *h))
}

/// Reduce a wired Modulation input to a single scalar (its mean) -- the
/// "per-time" / "per-frame" modulation used for *geometric* parameters
/// that have no sensible per-pixel meaning (a blur radius, a skew amount,
/// a mosaic cell size). Whatever the field is, its average is used to
/// scale the parameter *uniformly* for the whole frame, so a `Curve`
/// (which outputs one value that changes per frame) animates the
/// parameter over the video. `None` if the port isn't wired (leave the
/// parameter as-is), error on a wrong-typed wire. A constant `Curve`
/// value of `1.0` reproduces the un-modulated parameter exactly.
fn modulation_scalar(inputs: &[Option<Value>], idx: usize) -> Result<Option<f32>, NodeError> {
    match optional_modulation(inputs, idx)? {
        Some((data, _, _)) => {
            if data.is_empty() {
                Ok(Some(1.0))
            } else {
                Ok(Some(data.iter().sum::<f32>() / data.len() as f32))
            }
        }
        None => Ok(None),
    }
}

fn expect_modulation(inputs: &[Option<Value>], idx: usize) -> Result<ModulationMap, NodeError> {
    match inputs.get(idx).and_then(Option::as_ref) {
        Some(Value::Modulation(m)) => Ok(m.clone()),
        Some(other) => Err(NodeError::TypeMismatch(other.type_name())),
        None => Err(NodeError::MissingInput),
    }
}

fn expect_pattern(inputs: &[Option<Value>], idx: usize) -> Result<PatternMatrix, NodeError> {
    match inputs.get(idx).and_then(Option::as_ref) {
        Some(Value::Pattern(p)) => Ok(p.clone()),
        Some(other) => Err(NodeError::TypeMismatch(other.type_name())),
        None => Err(NodeError::MissingInput),
    }
}

fn expect_color(inputs: &[Option<Value>], idx: usize) -> Result<[f32; 4], NodeError> {
    match inputs.get(idx).and_then(Option::as_ref) {
        Some(Value::Color(c)) => Ok(*c),
        Some(other) => Err(NodeError::TypeMismatch(other.type_name())),
        None => Err(NodeError::MissingInput),
    }
}

/// Reads the "map" input for `DisplaceImage` as an Image, accepting a
/// Pattern too (converted to a same-size grayscale image) -- since the
/// map port's declared type is switchable in the editor (see
/// `retype_input_port` in node_editor.rs), whatever actually arrives
/// here could legitimately be either.
fn resolve_map_as_image(inputs: &[Option<Value>], idx: usize, width: u32, height: u32) -> Result<ImageRef, NodeError> {
    match inputs.get(idx).and_then(Option::as_ref) {
        Some(Value::Image(b)) => Ok(b.clone()),
        Some(Value::Pattern(p)) => {
            let (w, h) = (width.max(1) as usize, height.max(1) as usize);
            let mut luma = vec![0.0f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    luma[y * w + x] = p.get(x, y);
                }
            }
            Ok(Arc::new(Buffer::from_luma_f32(width.max(1), height.max(1), &luma)))
        }
        Some(other) => Err(NodeError::TypeMismatch(other.type_name())),
        None => Err(NodeError::MissingInput),
    }
}

/// The `DisplacePattern` mirror of `resolve_map_as_image`: accepts a
/// Pattern directly, or an Image downsampled into a same-size grid.
fn resolve_map_as_pattern(
    inputs: &[Option<Value>],
    idx: usize,
    width: usize,
    height: usize,
) -> Result<PatternMatrix, NodeError> {
    match inputs.get(idx).and_then(Option::as_ref) {
        Some(Value::Pattern(p)) => Ok(p.clone()),
        Some(Value::Image(b)) => {
            let gray = b.to_grayscale_f32();
            let data = patterns::image_to_grid(&gray, b.width, b.height, width.max(1) as u32, height.max(1) as u32);
            Ok(PatternMatrix { width: width.max(1), height: height.max(1), data })
        }
        Some(other) => Err(NodeError::TypeMismatch(other.type_name())),
        None => Err(NodeError::MissingInput),
    }
}

fn expect_palette(inputs: &[Option<Value>], idx: usize) -> Result<Vec<[f32; 4]>, NodeError> {
    match inputs.get(idx).and_then(Option::as_ref) {
        Some(Value::Palette(p)) => Ok(p.clone()),
        Some(other) => Err(NodeError::TypeMismatch(other.type_name())),
        None => Err(NodeError::MissingInput),
    }
}

fn expect_scalar(inputs: &[Option<Value>], idx: usize) -> Result<f32, NodeError> {
    match inputs.get(idx).and_then(Option::as_ref) {
        Some(Value::Scalar(v)) => Ok(*v),
        Some(other) => Err(NodeError::TypeMismatch(other.type_name())),
        None => Err(NodeError::MissingInput),
    }
}

/// Reads a Scalar-typed input if it's wired, falling back to `default`
/// if the port is unwired -- the same optional-override shape
/// `NodeKind::Duotone` already uses for its Color inputs, extended to
/// Scalar (e.g. `Blend`'s mix, `Vignette`'s strength). A wired port with
/// the wrong type is still a hard error, same as every other typed port
/// in this graph.
fn optional_scalar(inputs: &[Option<Value>], idx: usize, default: f32) -> Result<f32, NodeError> {
    match inputs.get(idx).and_then(Option::as_ref) {
        Some(Value::Scalar(v)) => Ok(*v),
        Some(other) => Err(NodeError::TypeMismatch(other.type_name())),
        None => Ok(default),
    }
}
