//! "Fx" nodes: a family of image effects that share one engine node and a
//! generic parameter block (up to 8 numbers + an optional text). Each kind
//! describes its own parameters in `params`, so the editor builds the UI,
//! saving and animation for all of them from one table.

use crate::buffer::Buffer;
use crate::dither::effects::{line_contour_noisy, LineNoise};
use crate::dither::filters::{box_blur, par_build};
use crate::dither::signals::hash01;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FxKind {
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
    ReactionDiffusion,
    CellularAutomata,
    ParticleFlow,
    CoherentDiffusion,
    ScopeLines,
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
    /// Internal: the "Apply to" option (keeps one colour component).
    Recombine,
}

/// One numeric setting of an Fx kind.
pub struct ParamSpec {
    pub name: &'static str,
    pub min: f32,
    pub max: f32,
    pub default: f32,
    /// Whole numbers only (shown as a drag value).
    pub int: bool,
    pub help: &'static str,
}

const fn ps(name: &'static str, min: f32, max: f32, default: f32, int: bool, help: &'static str) -> ParamSpec {
    ParamSpec { name, min, max, default, int, help }
}

/// Threshold-map dithering algorithms of the Dither Lab node.
pub const LAB_ALGOS: [&str; 30] = [
    "Threshold 50%",
    "White noise",
    "Interleaved gradient noise",
    "R2 quasi-random (blue-ish)",
    "Arithmetic add",
    "Arithmetic xor",
    "Bayer 2x2",
    "Bayer 4x4",
    "Bayer 8x8",
    "Bayer 16x16",
    "Dispersed 3x3",
    "Halftone dots 45",
    "Halftone dots 0",
    "Euclidean dot",
    "Diamond dot",
    "Cross dot",
    "Hex dots",
    "Rings",
    "Spiral",
    "Lines horizontal",
    "Lines vertical",
    "Lines diagonal",
    "Crosshatch",
    "Wave lines",
    "Checker",
    "Bricks",
    "Triangles",
    "Random cells",
    "Value-noise grain",
    "Clustered 4x4",
];

const LAB: [ParamSpec; 8] = [
    ps("algorithm", 0.0, 29.0, 7.0, true, "Which threshold pattern (see the list)."),
    ps("levels", 2.0, 16.0, 2.0, true, "Tones per channel (2 = pure on/off)."),
    ps("pattern size", 1.0, 32.0, 1.0, true, "Scale of the pattern / pixel size."),
    ps("colour", 0.0, 1.0, 0.0, true, "0 = black & white, 1 = dither each colour channel."),
    ps("contrast", 0.2, 3.0, 1.0, false, ""),
    ps("brightness", -0.5, 0.5, 0.0, false, ""),
    ps("angle", -90.0, 90.0, 0.0, false, "Rotates line / dot patterns."),
    ps("seed", 0.0, 999.0, 1.0, true, "Random patterns only."),
];

const RD: [ParamSpec; 7] = [
    ps("initial steps", 0.0, 2000.0, 300.0, true, "Growth steps when (re)starting from the picture."),
    ps("steps per frame", 0.0, 200.0, 20.0, true, "Extra growth each frame while playing."),
    ps("feed", 0.01, 0.1, 0.037, false, "Gray-Scott feed rate (pattern type)."),
    ps("kill", 0.04, 0.075, 0.06, false, "Gray-Scott kill rate (pattern type)."),
    ps("cell size", 1.0, 8.0, 2.0, true, "Simulation resolution divisor (bigger = faster, chunkier)."),
    ps("seed threshold", 0.0, 1.0, 0.5, false, "Picture brightness that seeds growth."),
    ps("invert", 0.0, 1.0, 0.0, true, ""),
];
const CA: [ParamSpec; 6] = [
    ps("rule", 0.0, 3.0, 0.0, true, "0 Life, 1 HighLife, 2 Seeds, 3 Day & Night."),
    ps("seed threshold", 0.0, 1.0, 0.5, false, "Picture brightness that counts as alive."),
    ps("cell size", 1.0, 16.0, 3.0, true, "Size of each cell (px)."),
    ps("initial steps", 0.0, 200.0, 0.0, true, "Generations run when (re)starting from the picture."),
    ps("steps per frame", 0.0, 20.0, 1.0, true, "Generations per frame while playing."),
    ps("reseed", 0.0, 1.0, 0.0, false, "Blend the picture back in each frame (keeps it recognisable)."),
];
const PFLOW: [ParamSpec; 7] = [
    ps("spacing", 3.0, 64.0, 8.0, true, "Distance between particles (px)."),
    ps("speed", 0.0, 400.0, 60.0, false, "px per second along the flow."),
    ps("trail", 0.0, 0.99, 0.85, false, "How long trails last."),
    ps("size", 0.3, 6.0, 1.2, false, "Particle radius (px)."),
    ps("along edges", 0.0, 1.0, 1.0, true, "1 = flow along contours, 0 = flow toward brightness."),
    ps("use source colour", 0.0, 1.0, 1.0, true, ""),
    ps("seed", 0.0, 999.0, 1.0, true, ""),
];
const COHERENT: [ParamSpec; 4] = [
    ps("memory", -1.0, 1.0, 0.5, false, "Positive = dots stick between frames (calm). Negative = dots crawl and boil."),
    ps("levels", 2.0, 8.0, 2.0, true, "Tones (2 = black & white)."),
    ps("contrast", 0.2, 3.0, 1.0, false, ""),
    ps("tone space", 0.0, 3.0, 0.0, true, "Space the error is spread in: 0 sRGB, 1 linear light, 2 CIE L*, 3 OKLab."),
];
const SCOPE: [ParamSpec; 7] = [
    ps("rows", 2.0, 200.0, 40.0, true, "Number of traces."),
    ps("amplitude", 0.0, 300.0, 24.0, false, "Trace height (px). Animate it from Audio Reactive / Beat Pulse."),
    ps("thickness", 0.5, 8.0, 1.2, false, "Line thickness (px)."),
    ps("frequency", 0.0, 60.0, 8.0, false, "Waves across the frame."),
    ps("speed", 0.0, 20.0, 2.0, false, "Wave movement."),
    ps("picture drive", 0.0, 1.0, 0.8, false, "0 = pure sine traces, 1 = traces follow the picture's brightness."),
    ps("only where bright", 0.0, 1.0, 0.0, false, "Hide traces over dark areas."),
];

const TAPER: [ParamSpec; 5] = [
    ps("fade start", 0.0, 1.0, 0.05, false, "Guide brightness where lines start to appear."),
    ps("fade end", 0.0, 1.0, 0.5, false, "Guide brightness where lines are at full strength."),
    ps("break into dots", 0.0, 1.0, 0.6, false, "0 = lines just dim; 1 = lines break up into sparse dots as they fade."),
    ps("dot size", 1.0, 32.0, 3.0, true, "Size of the dots lines break into (px)."),
    ps("min level", 0.0, 1.0, 0.0, false, "Never fade below this."),
];
const PARTICLES: [ParamSpec; 8] = [
    ps("spacing", 3.0, 64.0, 10.0, true, "Average distance between particles (px)."),
    ps("density", 0.0, 3.0, 1.0, false, "How many particles bright areas spawn."),
    ps("size", 0.3, 8.0, 1.4, false, "Particle radius (px)."),
    ps("twinkle", 0.0, 1.0, 0.6, false, "How much particles flicker."),
    ps("twinkle speed", 0.0, 12.0, 3.0, false, "Flickers per second."),
    ps("drift", -200.0, 200.0, -20.0, false, "Vertical drift in px per second (negative = up)."),
    ps("use source colour", 0.0, 1.0, 0.0, true, "1 = particles take the picture's colour; 0 = white."),
    ps("seed", 0.0, 999.0, 1.0, true, "Different random layout."),
];
const EDGE_TRACE: [ParamSpec; 6] = [
    ps("edge threshold", 0.0, 1.0, 0.12, false, "How strong an edge must be to be traced."),
    ps("reach", 2.0, 200.0, 40.0, true, "How far (px) the rings spread out from the edges."),
    ps("rings", 1.0, 40.0, 8.0, true, "Number of rings across the reach."),
    ps("thickness", 0.02, 0.6, 0.18, false, "Ring thickness (fraction of the gap)."),
    ps("dot gap", 0.0, 16.0, 0.0, true, "Break rings into dots (0 = solid)."),
    ps("fade out", 0.0, 1.0, 0.6, false, "Outer rings get dimmer."),
];
const CHROMA_LINES: [ParamSpec; 6] = [
    ps("spacing", 2.0, 128.0, 12.0, true, "Gap between lines (px)."),
    ps("thickness", 1.0, 32.0, 2.0, true, "Line thickness (px)."),
    ps("deform", 0.0, 300.0, 40.0, false, "How much brightness bends the lines."),
    ps("split", 0.0, 40.0, 3.0, false, "Offset between the red, green and blue lines (px)."),
    ps("dot gap", 0.0, 32.0, 0.0, true, "Break lines into dots (0 = solid)."),
    ps("vertical", 0.0, 1.0, 0.0, true, "1 = vertical lines."),
];
const AFTERGLOW: [ParamSpec; 3] = [
    ps("decay", 0.0, 0.99, 0.85, false, "How long the glow lingers (higher = longer)."),
    ps("threshold", 0.0, 1.0, 0.3, false, "Only parts brighter than this leave a trail."),
    ps("trail brightness", 0.0, 1.5, 1.0, false, "Brightness of the trail."),
];
const DEPTH: [ParamSpec; 4] = [
    ps("smoothness", 1.0, 120.0, 20.0, true, "Blur radius of the large-scale shape (px)."),
    ps("detail", 0.0, 1.0, 0.3, false, "Mix back fine detail."),
    ps("contrast", 0.2, 4.0, 1.5, false, "Depth contrast."),
    ps("invert", 0.0, 1.0, 0.0, true, "1 = dark is near."),
];
const ISOLATE: [ParamSpec; 5] = [
    ps("threshold", 0.0, 1.0, 0.35, false, "Brightness + detail score that counts as subject."),
    ps("softness", 0.0, 0.5, 0.1, false, "Soft edge of the cut-out."),
    ps("edge weight", 0.0, 3.0, 0.6, false, "How much fine detail/texture counts toward the subject."),
    ps("grow", 0.0, 60.0, 8.0, true, "Smooth and expand the cut-out (px)."),
    ps("output mask", 0.0, 1.0, 0.0, true, "0 = subject on black, 1 = the mask itself."),
];
const STREAKS: [ParamSpec; 7] = [
    ps("threshold", 0.0, 1.0, 0.7, false, "Brightness that starts a streak."),
    ps("length", 2.0, 600.0, 80.0, true, "Streak length (px)."),
    ps("intensity", 0.0, 5.0, 1.2, false, "Streak brightness."),
    ps("vertical", 0.0, 1.0, 0.0, true, "1 = vertical streaks."),
    ps("tint red", 0.0, 1.0, 0.6, false, ""),
    ps("tint green", 0.0, 1.0, 0.85, false, ""),
    ps("tint blue", 0.0, 1.0, 1.0, false, ""),
];
const TEXT: [ParamSpec; 8] = [
    ps("x", 0.0, 1.0, 0.05, false, "Left edge (fraction of width)."),
    ps("y", 0.0, 1.0, 0.85, false, "Top edge (fraction of height)."),
    ps("pixel size", 1.0, 24.0, 3.0, true, "Size of each font pixel."),
    ps("red", 0.0, 1.0, 1.0, false, ""),
    ps("green", 0.0, 1.0, 0.75, false, ""),
    ps("blue", 0.0, 1.0, 0.3, false, ""),
    ps("type speed", 0.0, 60.0, 0.0, false, "Characters per second (0 = show all at once)."),
    ps("cursor", 0.0, 1.0, 1.0, true, "1 = blinking block cursor."),
];
const HALFTONE_LINES: [ParamSpec; 6] = [
    ps("spacing", 2.0, 64.0, 8.0, false, "Gap between lines (px)."),
    ps("angle", -90.0, 90.0, 0.0, false, "Line angle (degrees)."),
    ps("wave", 0.0, 40.0, 0.0, false, "Wave amplitude (px)."),
    ps("wave length", 4.0, 400.0, 80.0, false, "Wave length (px)."),
    ps("invert", 0.0, 1.0, 0.0, true, "1 = light lines on black."),
    ps("min width", 0.0, 0.5, 0.0, false, "Thinnest line, even in highlights."),
];

const MERGE: [ParamSpec; 8] = [
    ps("feather", 0.0, 80.0, 3.0, false, "Soften the mask edge (px)."),
    ps("choke", -40.0, 40.0, 0.0, false, "Shrink (-) or grow (+) the subject area (px)."),
    ps("invert", 0.0, 1.0, 0.0, true, "1 = swap subject and background."),
    ps("view", 0.0, 3.0, 0.0, true, "0 result, 1 mask, 2 subject only, 3 background only."),
    ps("auto threshold", 0.0, 1.0, 0.35, false, "With no mask wired: brightness + detail that counts as subject."),
    ps("auto detail", 0.0, 3.0, 0.6, false, "With no mask wired: how much texture counts as subject."),
    ps("background level", 0.0, 1.0, 1.0, false, "Dim the background layer (0 = black)."),
    ps("amount", 0.0, 1.0, 1.0, false, "Overall strength of the masked layer."),
];
const KEY: [ParamSpec; 7] = [
    ps("key on", 0.0, 5.0, 0.0, true, "0 brightness, 1 hue, 2 saturation, 3 red, 4 green, 5 blue."),
    ps("low", 0.0, 1.0, 0.5, false, "Lowest value kept (for hue: minimum saturation)."),
    ps("high", 0.0, 1.0, 1.0, false, "Highest value kept."),
    ps("softness", 0.0, 0.5, 0.05, false, "Soft edge of the key."),
    ps("hue", 0.0, 360.0, 0.0, false, "Hue to key (key on = 1)."),
    ps("hue width", 1.0, 180.0, 30.0, false, "How far from that hue still counts (degrees)."),
    ps("invert", 0.0, 1.0, 0.0, true, "1 = everything except the key."),
];
const CHROMA: [ParamSpec; 4] = [
    ps("subsampling", 0.0, 3.0, 1.0, true, "0 = 4:2:2, 1 = 4:2:0, 2 = 4:1:1, 3 = 4:1:0 (heaviest)."),
    ps("smooth", 0.0, 1.0, 0.0, true, "0 = blocky colour, 1 = smoothed colour."),
    ps("colour shift", -16.0, 16.0, 0.0, false, "Misalign the colour against the picture (px)."),
    ps("strength", 0.0, 1.0, 1.0, false, ""),
];
const DCT: [ParamSpec; 4] = [
    ps("quality", 1.0, 100.0, 15.0, false, "JPEG-style quality (lower = blockier)."),
    ps("colour quality", 0.0, 100.0, 0.0, false, "Separate quality for colour (0 = same as quality)."),
    ps("drop detail", 0.0, 1.0, 0.0, false, "Throw away the finest detail in every 8x8 block."),
    ps("4:2:0 colour", 0.0, 1.0, 1.0, true, "1 = halve colour resolution first, like real JPEGs."),
];
const WAVELET: [ParamSpec; 3] = [
    ps("levels", 1.0, 6.0, 4.0, true, "How many scales get crushed (more = bigger smears)."),
    ps("strength", 0.0, 1.0, 0.4, false, ""),
    ps("colour loss", 0.0, 1.0, 0.5, false, "Crush colour harder than brightness."),
];
const STREAM: [ParamSpec; 6] = [
    ps("block", 4.0, 64.0, 16.0, true, "Macroblock size (px)."),
    ps("damage", 0.0, 1.0, 0.35, false, "How many blocks break by the end of each interval."),
    ps("keyframe every", 0.1, 10.0, 2.0, false, "Seconds between clean frames."),
    ps("grey blocks", 0.0, 1.0, 0.2, false, "Share of broken blocks that turn grey instead of freezing."),
    ps("smear", 0.0, 64.0, 6.0, false, "How far frozen blocks slide (px)."),
    ps("seed", 0.0, 999.0, 1.0, true, ""),
];
const BIT_ROT: [ParamSpec; 4] = [
    ps("jpeg quality", 5.0, 95.0, 60.0, true, ""),
    ps("bit flips", 0.0, 200.0, 12.0, true, "Random bits flipped in the compressed bytes."),
    ps("seed", 0.0, 999.0, 1.0, true, ""),
    ps("every frame", 0.0, 1.0, 0.0, true, "1 = new damage on every frame."),
];
const INTERLACE: [ParamSpec; 4] = [
    ps("mode", 0.0, 3.0, 0.0, true, "0 combing (fields from different frames), 1 dropped field, 2 swapped fields, 3 field shift."),
    ps("field", 0.0, 1.0, 1.0, true, "Which lines are affected (odd / even)."),
    ps("shift", -32.0, 32.0, 4.0, false, "Sideways offset of the affected field (px)."),
    ps("strength", 0.0, 1.0, 1.0, false, ""),
];
const ALIAS: [ParamSpec; 4] = [
    ps("factor", 1.0, 32.0, 4.0, false, "Sampling grid size (px)."),
    ps("angle", -45.0, 45.0, 3.0, false, "Rotate the grid; small angles make big moire bands."),
    ps("phase x", 0.0, 1.0, 0.0, false, ""),
    ps("phase y", 0.0, 1.0, 0.0, false, ""),
];
const CODEC: [ParamSpec; 4] = [
    ps("codec", 0.0, 5.0, 0.0, true, "0 H.264, 1 HEVC, 2 MPEG-2, 3 MPEG-4 Part 2, 4 MJPEG, 5 VP8."),
    ps("damage", 0.0, 1.0, 0.7, false, "How hard to compress (1 = worst quality the codec allows)."),
    ps("downscale", 1.0, 4.0, 1.0, true, "Encode at 1/N size (bigger blocks)."),
    ps("4:2:0 colour", 0.0, 1.0, 1.0, true, ""),
];
const STIPPLE: [ParamSpec; 6] = [
    ps("spacing", 1.5, 24.0, 4.0, false, "Average distance between dots (px)."),
    ps("dot size", 0.3, 8.0, 1.0, false, "Dot radius (px)."),
    ps("contrast", 0.2, 4.0, 1.4, false, ""),
    ps("seed", 0.0, 999.0, 1.0, true, ""),
    ps("invert", 0.0, 1.0, 0.0, true, "1 = light dots on black."),
    ps("colour", 0.0, 1.0, 0.0, true, "1 = dots take the picture's colour."),
];
const DEPTH_MOTION: [ParamSpec; 4] = [
    ps("memory", 0.0, 0.99, 0.85, false, "How long movement keeps an area 'near'."),
    ps("blur", 0.0, 40.0, 6.0, false, "Smooth the result (px)."),
    ps("gain", 0.5, 30.0, 8.0, false, ""),
    ps("invert", 0.0, 1.0, 0.0, true, "1 = still areas are white instead."),
];
const KERNEL: [ParamSpec; 5] = [
    ps("mode", 0.0, 1.0, 0.0, true, "0 = error diffusion (weights after *), 1 = convolution (blur/sharpen grid)."),
    ps("levels", 2.0, 16.0, 2.0, true, "Error diffusion: tones per channel."),
    ps("serpentine", 0.0, 1.0, 1.0, true, "Error diffusion: alternate direction each row."),
    ps("colour", 0.0, 1.0, 0.0, true, "Error diffusion: dither each colour channel."),
    ps("strength", 0.0, 2.0, 1.0, false, "Error amount / convolution mix."),
];
const THRESHOLD_MAP: [ParamSpec; 3] = [
    ps("levels", 2.0, 16.0, 2.0, true, ""),
    ps("scale", 1.0, 16.0, 1.0, true, "Pixels per tile cell."),
    ps("colour", 0.0, 1.0, 0.0, true, ""),
];
const SHADER: [ParamSpec; 8] = [
    ps("p0", 0.0, 1.0, 0.5, false, "Read in your code as P(0u)."),
    ps("p1", 0.0, 1.0, 0.5, false, "P(1u)"),
    ps("p2", 0.0, 1.0, 0.5, false, "P(2u)"),
    ps("p3", 0.0, 1.0, 0.5, false, "P(3u)"),
    ps("p4", 0.0, 1.0, 0.0, false, "P(4u)"),
    ps("p5", 0.0, 1.0, 0.0, false, "P(5u)"),
    ps("p6", 0.0, 1.0, 0.0, false, "P(6u)"),
    ps("p7", 0.0, 1.0, 0.0, false, "P(7u)"),
];
const RECOMBINE: [ParamSpec; 1] = [ps("apply to", 0.0, 4.0, 0.0, true, "")];

/// Starting code for the Shader node.
pub const DEFAULT_SHADER: &str = "// c = this pixel (0..1), x y = position.\n\
// pixel(x, y), W(), H(), T() (seconds) and P(0u)..P(7u) are available.\n\
fn effect(c: vec4<f32>, x: i32, y: i32) -> vec4<f32> {\n\
    let wave = sin(f32(y) * (0.02 + P(0u) * 0.2) + T() * 4.0) * 0.5 + 0.5;\n\
    return vec4<f32>(c.rgb * mix(1.0, wave, P(1u)), c.a);\n\
}\n";

const LUMA_MASK: [ParamSpec; 6] = [
    ps("channel", 0.0, 4.0, 0.0, true, "0 brightness, 1 red, 2 green, 3 blue, 4 alpha."),
    ps("black point", 0.0, 1.0, 0.0, false, "Darker than this = no effect."),
    ps("white point", 0.0, 1.0, 1.0, false, "Brighter than this = full effect."),
    ps("gamma", 0.2, 5.0, 1.0, false, "Bend the in-between greys (<1 favours the effect, >1 holds it back)."),
    ps("soften", 0.0, 40.0, 0.0, false, "Blur the mask (px)."),
    ps("invert", 0.0, 1.0, 0.0, true, "1 = dark areas get the effect instead."),
];
const MASK_MATH: [ParamSpec; 6] = [
    ps("operation", 0.0, 5.0, 0.0, true, "0 add (union), 1 intersect, 2 subtract B, 3 difference, 4 multiply, 5 A only."),
    ps("grow", -40.0, 40.0, 0.0, false, "Grow (+) or shrink (-) the result (px)."),
    ps("feather", 0.0, 80.0, 0.0, false, "Soften the edge (px)."),
    ps("invert", 0.0, 1.0, 0.0, true, "1 = invert the result."),
    ps("black point", 0.0, 1.0, 0.0, false, "Values below this become black (tighten)."),
    ps("white point", 0.0, 1.0, 1.0, false, "Values above this become white."),
];

impl FxKind {
    pub fn params(&self) -> &'static [ParamSpec] {
        match self {
            FxKind::LineTaper => &TAPER,
            FxKind::ParticleScatter => &PARTICLES,
            FxKind::EdgeTraceLines => &EDGE_TRACE,
            FxKind::ChromaticLineSplit => &CHROMA_LINES,
            FxKind::Afterglow => &AFTERGLOW,
            FxKind::DepthFromImage => &DEPTH,
            FxKind::SubjectIsolation => &ISOLATE,
            FxKind::GlowStreaks => &STREAKS,
            FxKind::TextOverlay => &TEXT,
            FxKind::HalftoneLines => &HALFTONE_LINES,
            FxKind::DitherLab => &LAB,
            FxKind::ReactionDiffusion => &RD,
            FxKind::CellularAutomata => &CA,
            FxKind::ParticleFlow => &PFLOW,
            FxKind::CoherentDiffusion => &COHERENT,
            FxKind::ScopeLines => &SCOPE,
            FxKind::MaskMerge => &MERGE,
            FxKind::KeyMask => &KEY,
            FxKind::MaskMath => &MASK_MATH,
            FxKind::LumaMask => &LUMA_MASK,
            FxKind::ChromaSubsample => &CHROMA,
            FxKind::DctCrush => &DCT,
            FxKind::WaveletCrush => &WAVELET,
            FxKind::StreamDamage => &STREAM,
            FxKind::BitRot => &BIT_ROT,
            FxKind::Interlace => &INTERLACE,
            FxKind::Aliasing => &ALIAS,
            FxKind::CodecRoundtrip => &CODEC,
            FxKind::Stipple => &STIPPLE,
            FxKind::DepthFromMotion => &DEPTH_MOTION,
            FxKind::CustomKernel => &KERNEL,
            FxKind::ThresholdMap => &THRESHOLD_MAP,
            FxKind::Shader => &SHADER,
            FxKind::Recombine => &RECOMBINE,
        }
    }

    pub fn defaults(&self) -> [f32; 8] {
        let mut d = [0.0f32; 8];
        for (i, p) in self.params().iter().enumerate() {
            d[i] = p.default;
        }
        d
    }

    /// Whether the output changes over time on its own.
    pub fn animated(&self) -> bool {
        matches!(
            self,
            FxKind::ParticleScatter
                | FxKind::TextOverlay
                | FxKind::Afterglow
                | FxKind::ReactionDiffusion
                | FxKind::CellularAutomata
                | FxKind::ParticleFlow
                | FxKind::CoherentDiffusion
                | FxKind::ScopeLines
                | FxKind::StreamDamage
                | FxKind::BitRot
                | FxKind::Interlace
                | FxKind::DepthFromMotion
                | FxKind::Shader
        )
    }

    /// Kinds with a text box (code, kernel, threshold grid, overlay text).
    pub fn uses_text(&self) -> bool {
        matches!(self, FxKind::TextOverlay | FxKind::CustomKernel | FxKind::ThresholdMap | FxKind::Shader)
    }

    /// Starting text for a new node of this kind ("" = keep the default).
    pub fn default_text(&self) -> &'static str {
        match self {
            FxKind::CustomKernel => crate::dither::fx_extra::DEFAULT_KERNEL,
            FxKind::ThresholdMap => crate::dither::fx_extra::DEFAULT_THRESHOLD_MAP,
            FxKind::Shader => DEFAULT_SHADER,
            _ => "",
        }
    }

    /// Kinds that need the previous *input* frame (not just their own
    /// previous output).
    pub fn needs_prev_input(&self) -> bool {
        matches!(self, FxKind::DepthFromMotion | FxKind::Interlace)
    }

    /// Kinds that read their own previous output.
    pub fn needs_prev_output(&self) -> bool {
        matches!(
            self,
            FxKind::Afterglow
                | FxKind::ReactionDiffusion
                | FxKind::CellularAutomata
                | FxKind::ParticleFlow
                | FxKind::CoherentDiffusion
                | FxKind::StreamDamage
                | FxKind::BitRot
                | FxKind::DepthFromMotion
        )
    }
}

fn luma_px(p: &[u8]) -> f32 {
    (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0
}

fn luma_plane(buf: &Buffer) -> Vec<f32> {
    buf.pixels.par_chunks(4).map(luma_px).collect()
}

fn gray_buffer(w: u32, h: u32, v: &[f32]) -> Buffer {
    let mut b = Buffer::new(w, h);
    b.pixels.par_chunks_mut(4).zip(v.par_iter()).for_each(|(p, &x)| {
        let c = (x.clamp(0.0, 1.0) * 255.0).round() as u8;
        p.copy_from_slice(&[c, c, c, 255]);
    });
    b
}

/// Blur a 0..1 plane with the shared box blur (two passes ~ gaussian-ish).
fn blur_plane(w: u32, h: u32, v: &[f32], r: u32, passes: u32, blur: &dyn Fn(&Buffer, u32) -> Buffer) -> Vec<f32> {
    if r == 0 {
        return v.to_vec();
    }
    let mut b = gray_buffer(w, h, v);
    for _ in 0..passes.max(1) {
        b = blur(&b, r);
    }
    b.pixels.par_chunks(4).map(|p| p[0] as f32 / 255.0).collect()
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn px_at(buf: &Buffer, x: i64, y: i64) -> [f32; 4] {
    let x = x.clamp(0, buf.width as i64 - 1) as usize;
    let y = y.clamp(0, buf.height as i64 - 1) as usize;
    let o = (y * buf.width as usize + x) * 4;
    let p = &buf.pixels[o..o + 4];
    [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0, p[3] as f32 / 255.0]
}

/// Run an Fx node. `guide` is the optional second image, `text` the text
/// setting, `time` seconds, `prev` the previous output (Afterglow).
#[allow(clippy::too_many_arguments)]
pub fn run(kind: FxKind, img: &Buffer, guide: Option<&Buffer>, p: &[f32; 8], text: &str, time: f32, prev: Option<&Buffer>) -> Buffer {
    run_with(kind, img, guide, p, text, time, prev, None, &box_blur)
}

/// `run` with a caller-supplied box blur (GPU path).
#[allow(clippy::too_many_arguments)]
pub fn run_with(
    kind: FxKind,
    img: &Buffer,
    guide: Option<&Buffer>,
    p: &[f32; 8],
    text: &str,
    time: f32,
    prev: Option<&Buffer>,
    prev_src: Option<&Buffer>,
    blur: &dyn Fn(&Buffer, u32) -> Buffer,
) -> Buffer {
    use crate::dither::fx_extra as x;

    let (w, h) = (img.width, img.height);
    // Several effects sample neighbours (x-1, x+1...); a 1-3 px image
    // (an unloaded source placeholder) has none, so pass it through.
    if w < 4 || h < 4 {
        return img.clone();
    }
    match kind {
        FxKind::LineTaper => line_taper(img, guide, p),
        FxKind::ParticleScatter => particles(img, p, time),
        FxKind::EdgeTraceLines => edge_trace(img, p, blur),
        FxKind::ChromaticLineSplit => chroma_lines(img, p),
        FxKind::Afterglow => afterglow(img, prev, p),
        FxKind::DepthFromImage => depth(img, p, blur),
        FxKind::SubjectIsolation => isolate(img, p, blur),
        FxKind::GlowStreaks => streaks(img, p),
        FxKind::TextOverlay => text_overlay(img, p, text, time),
        FxKind::HalftoneLines => halftone_lines(img, p),
        FxKind::DitherLab => dither_lab(img, p),
        FxKind::ReactionDiffusion => reaction_diffusion(img, prev, p),
        FxKind::CellularAutomata => cellular(img, prev, p),
        FxKind::ParticleFlow => particle_flow(img, prev, p, time),
        FxKind::CoherentDiffusion => coherent(img, prev, p),
        FxKind::ScopeLines => scope_lines(img, p, time),
        FxKind::MaskMerge => mask_merge(img, guide, None, None, p, blur),
        FxKind::KeyMask => key_mask(img, p),
        FxKind::MaskMath => mask_math(img, guide, p, blur),
        FxKind::LumaMask => luma_mask(img, p, blur),
        FxKind::ChromaSubsample => x::chroma_subsample(img, p),
        FxKind::DctCrush => x::dct_crush(img, p),
        FxKind::WaveletCrush => x::wavelet_crush(img, p),
        FxKind::StreamDamage => x::stream_damage(img, prev, p, time),
        FxKind::BitRot => x::bit_rot(img, prev, p, time),
        FxKind::Interlace => x::interlace(img, prev_src, p),
        FxKind::Aliasing => x::aliasing(img, p),
        FxKind::Stipple => x::stipple(img, p),
        FxKind::DepthFromMotion => x::depth_from_motion(img, prev_src, prev, p, blur),
        FxKind::CustomKernel => x::custom_kernel(img, text, p),
        FxKind::ThresholdMap => x::threshold_map(img, text, p),
        FxKind::Recombine => match guide {
            Some(g) => x::recombine(img, g, p[0].round() as u8),
            None => img.clone(),
        },
        // These need the app (ffmpeg / GPU); dither-graph handles them and
        // only falls back here, passing the picture through unchanged.
        FxKind::CodecRoundtrip | FxKind::Shader => img.clone(),
    }
}

/// The classic luma matte: a mask straight from how light or dark each
/// point of an image is (white = full effect, black = none).
fn luma_mask(img: &Buffer, p: &[f32; 8], blur: &dyn Fn(&Buffer, u32) -> Buffer) -> Buffer {
    let (w, h) = (img.width, img.height);
    let ch = p[0].round() as i32;
    let (bp, wp) = (p[1].min(p[2] - 1e-3), p[2].max(p[1] + 1e-3));
    let gamma = p[3].clamp(0.2, 5.0);
    let mut m: Vec<f32> = img
        .pixels
        .par_chunks(4)
        .map(|px| {
            let v = match ch {
                1 => px[0] as f32 / 255.0,
                2 => px[1] as f32 / 255.0,
                3 => px[2] as f32 / 255.0,
                4 => px[3] as f32 / 255.0,
                _ => luma_px(px),
            };
            ((v - bp) / (wp - bp)).clamp(0.0, 1.0).powf(gamma)
        })
        .collect();
    let r = p[4].max(0.0).round() as u32;
    if r > 0 {
        m = blur_plane(w, h, &m, r, 2, blur);
    }
    if p[5] > 0.5 {
        m.par_iter_mut().for_each(|v| *v = 1.0 - *v);
    }
    gray_buffer(w, h, &m)
}

/// Grow/shrink a 0..1 mask by about `grow` px (blur then re-threshold),
/// then feather it.
fn shape_plane(w: u32, h: u32, mut m: Vec<f32>, grow: f32, feather: f32, blur: &dyn Fn(&Buffer, u32) -> Buffer) -> Vec<f32> {
    let c = grow.abs().round() as u32;
    if c > 0 {
        let b = blur_plane(w, h, &m, c, 1, blur);
        m = if grow > 0.0 {
            b.into_par_iter().map(|v| (v * 2.0).min(1.0)).collect()
        } else {
            b.into_par_iter().map(|v| (v * 2.0 - 1.0).max(0.0)).collect()
        };
    }
    let f = feather.max(0.0).round() as u32;
    if f > 0 {
        m = blur_plane(w, h, &m, f, 2, blur);
    }
    m
}

/// Luma / colour key: a mask of the pixels inside a brightness, hue,
/// saturation or channel range.
fn key_mask(img: &Buffer, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width, img.height);
    let (mode, lo, hi, soft, hue, width, invert) =
        (p[0].round() as i32, p[1], p[2], p[3].max(1e-3), p[4], p[5].max(1.0), p[6] > 0.5);
    let band = |v: f32| smoothstep(lo - soft, lo + soft, v) * (1.0 - smoothstep(hi - soft, hi + soft, v));
    let m: Vec<f32> = img
        .pixels
        .par_chunks(4)
        .map(|px| {
            let (r, g, b) = (px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let sat = if mx > 1e-5 { (mx - mn) / mx } else { 0.0 };
            let k = match mode {
                1 => {
                    let d = mx - mn;
                    let hd = if d < 1e-5 {
                        0.0
                    } else if mx == r {
                        60.0 * ((g - b) / d).rem_euclid(6.0)
                    } else if mx == g {
                        60.0 * ((b - r) / d + 2.0)
                    } else {
                        60.0 * ((r - g) / d + 4.0)
                    };
                    let dist = ((hd - hue).rem_euclid(360.0)).min((hue - hd).rem_euclid(360.0));
                    let near = 1.0 - smoothstep(width * (1.0 - soft), width * (1.0 + soft), dist);
                    near * smoothstep(lo - soft, lo + soft, sat)
                }
                2 => band(sat),
                3 => band(r),
                4 => band(g),
                5 => band(b),
                _ => band(0.299 * r + 0.587 * g + 0.114 * b),
            };
            if invert {
                1.0 - k
            } else {
                k
            }
        })
        .collect();
    gray_buffer(w, h, &m)
}

/// Combine and refine masks: A (input) with optional B (guide).
fn mask_math(a: &Buffer, b: Option<&Buffer>, p: &[f32; 8], blur: &dyn Fn(&Buffer, u32) -> Buffer) -> Buffer {
    let (w, h) = (a.width, a.height);
    let ma = luma_plane(a);
    let mb = b.map(|b| if b.width == w && b.height == h { luma_plane(b) } else { luma_plane(&crate::dither::crossmod::fit(b, w, h)) });
    let op = p[0].round() as i32;
    let (bp, wp) = (p[4].min(p[5] - 1e-3), p[5].max(p[4] + 1e-3));
    let m: Vec<f32> = ma
        .par_iter()
        .enumerate()
        .map(|(i, &x)| {
            let y = mb.as_ref().map(|v| v[i]).unwrap_or(0.0);
            let v = match op {
                1 => if mb.is_some() { x.min(y) } else { x },
                2 => (x - y).max(0.0),
                3 => (x - y).abs(),
                4 => if mb.is_some() { x * y } else { x },
                5 => x,
                _ => x.max(y),
            };
            ((v - bp) / (wp - bp)).clamp(0.0, 1.0)
        })
        .collect();
    let mut m = shape_plane(w, h, m, p[1], p[2], blur);
    if p[3] > 0.5 {
        m.par_iter_mut().for_each(|v| *v = 1.0 - *v);
    }
    gray_buffer(w, h, &m)
}

/// Per-mask effects: put the `subject` chain where the mask is white and
/// the `background` chain where it's black. With no mask wired, one is
/// made from `source` (else the subject image) with the Subject Isolation
/// score. Feather / choke shape the edge; `view` shows the pieces.
pub fn mask_merge(
    subject: &Buffer,
    background: Option<&Buffer>,
    mask: Option<&Buffer>,
    source: Option<&Buffer>,
    p: &[f32; 8],
    blur: &dyn Fn(&Buffer, u32) -> Buffer,
) -> Buffer {
    use crate::dither::crossmod::fit;
    let (w, h) = (subject.width, subject.height);
    if w == 0 || h == 0 {
        return subject.clone();
    }
    let (feather, choke, invert, view, thr, detail, bg_level) =
        (p[0].max(0.0), p[1], p[2] > 0.5, p[3].round() as i32, p[4], p[5], p[6].clamp(0.0, 1.0));
    let mut m: Vec<f32> = match mask {
        Some(mk) if mk.width == w && mk.height == h => luma_plane(mk),
        Some(mk) => luma_plane(&fit(mk, w, h)),
        None => {
            let src = match source {
                Some(s) if s.width == w && s.height == h => std::borrow::Cow::Borrowed(s),
                Some(s) => std::borrow::Cow::Owned(fit(s, w, h)),
                None => std::borrow::Cow::Borrowed(subject),
            };
            let mut ip = [0.0f32; 8];
            ip[..5].copy_from_slice(&[thr, 0.1, detail, 6.0, 1.0]);
            luma_plane(&isolate(&src, &ip, blur))
        }
    };
    // Choke (grow/shrink) then feather the edge.
    m = shape_plane(w, h, m, choke, feather, blur);
    if invert {
        m.par_iter_mut().for_each(|v| *v = 1.0 - *v);
    }
    let amount = p[7].clamp(0.0, 1.0);
    if amount < 1.0 {
        m.par_iter_mut().for_each(|v| *v *= amount);
    }
    if view == 1 {
        return gray_buffer(w, h, &m);
    }
    let bg = background.map(|b| if b.width == w && b.height == h { std::borrow::Cow::Borrowed(b) } else { std::borrow::Cow::Owned(fit(b, w, h)) });
    let mut out = Buffer::new(w, h);
    out.pixels.par_chunks_mut(4).enumerate().for_each(|(i, o)| {
        let k = m[i];
        let s = &subject.pixels[i * 4..i * 4 + 4];
        let b: [u8; 4] = match &bg {
            Some(bg) => {
                let q = &bg.pixels[i * 4..i * 4 + 4];
                [q[0], q[1], q[2], q[3]]
            }
            None => [0, 0, 0, 255],
        };
        let (ks, kb) = match view {
            2 => (k, 0.0),
            3 => (0.0, 1.0 - k),
            _ => (k, 1.0 - k),
        };
        for ch in 0..3 {
            o[ch] = (s[ch] as f32 * ks + b[ch] as f32 * bg_level * kb).round().clamp(0.0, 255.0) as u8;
        }
        o[3] = (s[3] as f32 * k + b[3] as f32 * (1.0 - k)).round() as u8;
    });
    out
}

fn line_taper(img: &Buffer, guide: Option<&Buffer>, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width, img.height);
    let g = match guide {
        Some(g) => luma_plane(&crate::dither::crossmod::fit(g, w, h)),
        None => luma_plane(img),
    };
    let (start, end, breakup, dot, minl) = (p[0], p[1], p[2].clamp(0.0, 1.0), p[3].max(1.0) as u32, p[4]);
    par_build(w, h, |x, y| {
        let i = (y * w + x) as usize;
        let f = smoothstep(start.min(end - 1e-3), end, g[i]).max(minl);
        let cell = ((y / dot) as i64) * 1_000_003 + (x / dot) as i64;
        let kept = if hash01(cell, 17) < f { 1.0 } else { 0.0 };
        let k = f * (1.0 - breakup) + kept * breakup;
        let c = px_at(img, x as i64, y as i64);
        [c[0] * k, c[1] * k, c[2] * k, c[3]]
    })
}

fn particles(img: &Buffer, p: &[f32; 8], time: f32) -> Buffer {
    let (w, h) = (img.width, img.height);
    let s = p[0].max(2.0);
    let (density, size, twinkle, tspeed, drift) = (p[1], p[2].max(0.2), p[3].clamp(0.0, 1.0), p[4], p[5]);
    let colour = p[6] > 0.5;
    let seed = p[7].max(0.0) as u32;
    let shift = drift * time;
    let tau = std::f32::consts::TAU;
    let reach = ((size * 3.0) / s).ceil() as i64 + 1;
    par_build(w, h, |x, y| {
        let fx = x as f32;
        let fy = y as f32 - shift;
        let (cx, cy) = ((fx / s).floor() as i64, (fy / s).floor() as i64);
        let mut acc = [0.0f32; 3];
        for oy in -reach..=reach {
            for ox in -reach..=reach {
                let (gx, gy) = (cx + ox, cy + oy);
                let key = gx.wrapping_mul(73_856_093) ^ gy.wrapping_mul(19_349_663);
                let px = (gx as f32 + hash01(key, seed)) * s;
                let py = (gy as f32 + hash01(key, seed ^ 0x11)) * s;
                let sy = (py + shift).round() as i64;
                let src = px_at(img, px.round() as i64, sy);
                let l = 0.299 * src[0] + 0.587 * src[1] + 0.114 * src[2];
                if hash01(key, seed ^ 0x22) >= l * density {
                    continue;
                }
                let d2 = (fx - px).powi(2) + (fy - py).powi(2);
                let a = (-d2 / (size * size)).exp();
                let tw = 1.0 - twinkle * (0.5 + 0.5 * (time * tspeed * tau + hash01(key, seed ^ 0x33) * tau).sin());
                let v = a * tw;
                let c = if colour { [src[0], src[1], src[2]] } else { [1.0, 1.0, 1.0] };
                for k in 0..3 {
                    acc[k] = acc[k].max(c[k] * v);
                }
            }
        }
        [acc[0], acc[1], acc[2], 1.0]
    })
}

fn edge_trace(img: &Buffer, p: &[f32; 8], blur: &dyn Fn(&Buffer, u32) -> Buffer) -> Buffer {
    let (w, h) = (img.width, img.height);
    let l = luma_plane(img);
    let (wu, hu) = (w as usize, h as usize);
    let thr = p[0];
    let edges: Vec<f32> = (0..wu * hu)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % wu, i / wu);
            let at = |dx: isize, dy: isize| {
                let xx = (x as isize + dx).clamp(0, wu as isize - 1) as usize;
                let yy = (y as isize + dy).clamp(0, hu as isize - 1) as usize;
                l[yy * wu + xx]
            };
            let gx = at(1, 0) - at(-1, 0);
            let gy = at(0, 1) - at(0, -1);
            if (gx * gx + gy * gy).sqrt() > thr {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let reach = p[1].max(2.0) as u32;
    let field = blur_plane(w, h, &edges, (reach / 3).max(1), 3, blur);
    let maxv = field.iter().cloned().fold(1e-4f32, f32::max);
    let (rings, thick, dot, fade) = (p[2].max(1.0), p[3], p[4] as u32, p[5].clamp(0.0, 1.0));
    par_build(w, h, |x, y| {
        let f = field[(y * w + x) as usize] / maxv;
        if f < 0.01 {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let v = (1.0 - f) * rings;
        let mut on = v.fract() < thick;
        if on && dot > 1 {
            on = (x + y) % dot < dot / 2 + 1;
        }
        let k = if on { 1.0 - fade * (1.0 - f) } else { 0.0 };
        [k, k, k, 1.0]
    })
}

fn chroma_lines(img: &Buffer, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width, img.height);
    let vertical = p[5] > 0.5;
    let split = p[3];
    let mut chans: Vec<Vec<u8>> = Vec::with_capacity(3);
    for c in 0..3 {
        let mut ch = img.clone();
        ch.pixels.par_chunks_mut(4).for_each(|px| {
            let v = px[c];
            px[0] = v;
            px[1] = v;
            px[2] = v;
        });
        let lines = line_contour_noisy(
            &ch,
            p[0].max(2.0) as u32,
            p[1].max(1.0) as u32,
            p[2],
            vertical,
            true,
            p[4].max(0.0) as u32,
            None,
            LineNoise::default(),
        );
        chans.push(lines.pixels.par_chunks(4).map(|q| q[0]).collect());
    }
    let (wi, hi) = (w as i64, h as i64);
    par_build(w, h, |x, y| {
        let mut out = [0.0f32, 0.0, 0.0, 1.0];
        for c in 0..3 {
            let off = ((c as f32 - 1.0) * split).round() as i64;
            let (sx, sy) = if vertical { (x as i64 - off, y as i64) } else { (x as i64, y as i64 - off) };
            if sx >= 0 && sy >= 0 && sx < wi && sy < hi {
                out[c] = chans[c][(sy * wi + sx) as usize] as f32 / 255.0;
            }
        }
        out
    })
}

fn afterglow(img: &Buffer, prev: Option<&Buffer>, p: &[f32; 8]) -> Buffer {
    let Some(prev) = prev.filter(|b| b.width == img.width && b.height == img.height) else {
        return img.clone();
    };
    let (decay, thr, gain) = (p[0].clamp(0.0, 0.999), p[1], p[2]);
    let mut out = img.clone();
    out.pixels.par_chunks_mut(4).zip(prev.pixels.par_chunks(4)).for_each(|(o, q)| {
        if luma_px(q) < thr {
            return;
        }
        for c in 0..3 {
            let trail = (q[c] as f32 * decay * gain).min(255.0);
            if trail > o[c] as f32 {
                o[c] = trail.round() as u8;
            }
        }
    });
    out
}

fn depth(img: &Buffer, p: &[f32; 8], blur: &dyn Fn(&Buffer, u32) -> Buffer) -> Buffer {
    let (w, h) = (img.width, img.height);
    let l = luma_plane(img);
    let base = blur_plane(w, h, &l, p[0].max(1.0) as u32, 2, blur);
    let (detail, contrast, invert) = (p[1].clamp(0.0, 1.0), p[2], p[3] > 0.5);
    let d: Vec<f32> = base
        .par_iter()
        .zip(l.par_iter())
        .map(|(&b, &v)| {
            let m = b + (v - b) * detail;
            let c = ((m - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
            if invert {
                1.0 - c
            } else {
                c
            }
        })
        .collect();
    gray_buffer(w, h, &d)
}

fn isolate(img: &Buffer, p: &[f32; 8], blur: &dyn Fn(&Buffer, u32) -> Buffer) -> Buffer {
    let (w, h) = (img.width, img.height);
    let l = luma_plane(img);
    let local = blur_plane(w, h, &l, 8, 1, blur);
    let (thr, soft, ew, grow, mask_out) = (p[0], p[1].max(1e-3), p[2], p[3].max(0.0) as u32, p[4] > 0.5);
    let score: Vec<f32> = l
        .par_iter()
        .zip(local.par_iter())
        .map(|(&v, &b)| {
            let s = v + ew * (v - b).abs() * 4.0;
            smoothstep(thr - soft, thr + soft, s)
        })
        .collect();
    let m = if grow > 0 {
        blur_plane(w, h, &score, grow, 2, blur).into_iter().map(|v| (v * 1.6).min(1.0)).collect()
    } else {
        score
    };
    if mask_out {
        return gray_buffer(w, h, &m);
    }
    let mut out = img.clone();
    out.pixels.par_chunks_mut(4).zip(m.par_iter()).for_each(|(o, &k)| {
        for c in 0..3 {
            o[c] = (o[c] as f32 * k).round() as u8;
        }
    });
    out
}

/// 1D box blur of an RGB f32 image along rows (prefix sums).
fn row_blur(src: &[[f32; 3]], w: usize, h: usize, r: usize) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let line = &src[y * w..(y + 1) * w];
        let mut pre = vec![[0.0f32; 3]; w + 1];
        for x in 0..w {
            for c in 0..3 {
                pre[x + 1][c] = pre[x][c] + line[x][c];
            }
        }
        for x in 0..w {
            let lo = x.saturating_sub(r);
            let hi = (x + r + 1).min(w);
            let n = (hi - lo) as f32;
            for c in 0..3 {
                row[x][c] = (pre[hi][c] - pre[lo][c]) / n;
            }
        }
    });
    out
}

fn streaks(img: &Buffer, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width as usize, img.height as usize);
    let (thr, len, inten, vertical) = (p[0], p[1].max(1.0) as usize, p[2], p[3] > 0.5);
    let tint = [p[4], p[5], p[6]];
    // Bright parts only, in the blur's row direction.
    let (bw, bh) = if vertical { (h, w) } else { (w, h) };
    let mut bright = vec![[0.0f32; 3]; w * h];
    bright.par_chunks_mut(bw).enumerate().for_each(|(j, row)| {
        for (i, v) in row.iter_mut().enumerate() {
            let (x, y) = if vertical { (j, i) } else { (i, j) };
            let o = (y * w + x) * 4;
            let q = &img.pixels[o..o + 4];
            let l = luma_px(q);
            if l > thr {
                let k = (l - thr) / (1.0 - thr).max(1e-3);
                *v = [q[0] as f32 / 255.0 * k, q[1] as f32 / 255.0 * k, q[2] as f32 / 255.0 * k];
            }
        }
    });
    let r = len / 2;
    let once = row_blur(&bright, bw, bh, r);
    let streak = row_blur(&once, bw, bh, r / 2 + 1);
    par_build(w as u32, h as u32, |x, y| {
        let (x, y) = (x as usize, y as usize);
        let si = if vertical { x * bw + y } else { y * bw + x };
        let base = px_at(img, x as i64, y as i64);
        let mut out = base;
        for c in 0..3 {
            let add = (streak[si][c] * inten * tint[c] * (len as f32).sqrt() * 0.5).clamp(0.0, 1.0);
            out[c] = 1.0 - (1.0 - base[c]) * (1.0 - add);
        }
        out
    })
}

const FONT: &[(char, [u8; 7])] = &[
    (' ', [0, 0, 0, 0, 0, 0, 0]),
    ('!', [4, 4, 4, 4, 4, 0, 4]),
    ('"', [10, 10, 0, 0, 0, 0, 0]),
    ('#', [10, 10, 31, 10, 31, 10, 10]),
    ('%', [24, 25, 2, 4, 8, 19, 3]),
    ('\'', [4, 4, 8, 0, 0, 0, 0]),
    ('(', [2, 4, 8, 8, 8, 4, 2]),
    (')', [8, 4, 2, 2, 2, 4, 8]),
    ('*', [0, 21, 14, 31, 14, 21, 0]),
    ('+', [0, 4, 4, 31, 4, 4, 0]),
    (',', [0, 0, 0, 0, 12, 4, 8]),
    ('-', [0, 0, 0, 31, 0, 0, 0]),
    ('.', [0, 0, 0, 0, 0, 12, 12]),
    ('/', [1, 1, 2, 4, 8, 16, 16]),
    ('0', [14, 17, 19, 21, 25, 17, 14]),
    ('1', [4, 12, 4, 4, 4, 4, 14]),
    ('2', [14, 17, 1, 2, 4, 8, 31]),
    ('3', [30, 1, 1, 14, 1, 1, 30]),
    ('4', [2, 6, 10, 18, 31, 2, 2]),
    ('5', [31, 16, 30, 1, 1, 17, 14]),
    ('6', [14, 16, 16, 30, 17, 17, 14]),
    ('7', [31, 1, 2, 4, 8, 8, 8]),
    ('8', [14, 17, 17, 14, 17, 17, 14]),
    ('9', [14, 17, 17, 15, 1, 1, 14]),
    (':', [0, 4, 4, 0, 4, 4, 0]),
    ('<', [2, 4, 8, 16, 8, 4, 2]),
    ('=', [0, 0, 31, 0, 31, 0, 0]),
    ('>', [8, 4, 2, 1, 2, 4, 8]),
    ('?', [14, 17, 1, 2, 4, 0, 4]),
    ('A', [14, 17, 17, 31, 17, 17, 17]),
    ('B', [30, 17, 17, 30, 17, 17, 30]),
    ('C', [14, 17, 16, 16, 16, 17, 14]),
    ('D', [30, 17, 17, 17, 17, 17, 30]),
    ('E', [31, 16, 16, 30, 16, 16, 31]),
    ('F', [31, 16, 16, 30, 16, 16, 16]),
    ('G', [14, 17, 16, 23, 17, 17, 15]),
    ('H', [17, 17, 17, 31, 17, 17, 17]),
    ('I', [14, 4, 4, 4, 4, 4, 14]),
    ('J', [7, 2, 2, 2, 2, 18, 12]),
    ('K', [17, 18, 20, 24, 20, 18, 17]),
    ('L', [16, 16, 16, 16, 16, 16, 31]),
    ('M', [17, 27, 21, 21, 17, 17, 17]),
    ('N', [17, 25, 21, 19, 17, 17, 17]),
    ('O', [14, 17, 17, 17, 17, 17, 14]),
    ('P', [30, 17, 17, 30, 16, 16, 16]),
    ('Q', [14, 17, 17, 17, 21, 18, 13]),
    ('R', [30, 17, 17, 30, 20, 18, 17]),
    ('S', [15, 16, 16, 14, 1, 1, 30]),
    ('T', [31, 4, 4, 4, 4, 4, 4]),
    ('U', [17, 17, 17, 17, 17, 17, 14]),
    ('V', [17, 17, 17, 17, 17, 10, 4]),
    ('W', [17, 17, 17, 21, 21, 21, 10]),
    ('X', [17, 17, 10, 4, 10, 17, 17]),
    ('Y', [17, 17, 10, 4, 4, 4, 4]),
    ('Z', [31, 1, 2, 4, 8, 16, 31]),
    ('[', [14, 8, 8, 8, 8, 8, 14]),
    (']', [14, 2, 2, 2, 2, 2, 14]),
    ('_', [0, 0, 0, 0, 0, 0, 31]),
    ('|', [4, 4, 4, 4, 4, 4, 4]),
];

pub(crate) fn glyph(c: char) -> Option<&'static [u8; 7]> {
    let c = c.to_ascii_uppercase();
    FONT.iter().find(|(k, _)| *k == c).map(|(_, g)| g)
}

fn text_overlay(img: &Buffer, p: &[f32; 8], text: &str, time: f32) -> Buffer {
    let (w, h) = (img.width as i64, img.height as i64);
    let scale = p[2].max(1.0) as i64;
    let col = [p[3], p[4], p[5]].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
    let x0 = (p[0] * w as f32) as i64;
    let y0 = (p[1] * h as f32) as i64;
    let total: usize = text.chars().count();
    let shown = if p[6] > 0.0 { ((time * p[6]).floor().max(0.0) as usize).min(total) } else { total };
    let mut out = img.clone();
    let mut put = |px: i64, py: i64| {
        for dy in 0..scale {
            for dx in 0..scale {
                let (x, y) = (px * scale + dx, py * scale + dy);
                if x < 0 || y < 0 || x >= w || y >= h {
                    continue;
                }
                let o = ((y * w + x) * 4) as usize;
                out.pixels[o..o + 3].copy_from_slice(&col);
            }
        }
    };
    let (ox, oy) = (x0 / scale, y0 / scale);
    let (mut cx, mut cy) = (0i64, 0i64);
    for (n, ch) in text.chars().enumerate() {
        if n >= shown {
            break;
        }
        if ch == '\n' {
            cx = 0;
            cy += 9;
            continue;
        }
        if let Some(g) = glyph(ch) {
            for (row, bits) in g.iter().enumerate() {
                for bit in 0..5 {
                    if bits & (1 << (4 - bit)) != 0 {
                        put(ox + cx + bit, oy + cy + row as i64);
                    }
                }
            }
        }
        cx += 6;
    }
    if p[7] > 0.5 && (time * 2.0).fract() < 0.5 {
        for row in 0..7 {
            for bit in 0..5 {
                put(ox + cx + bit, oy + cy + row);
            }
        }
    }
    out
}

fn halftone_lines(img: &Buffer, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width, img.height);
    let sp = p[0].max(1.0);
    let (s, c) = p[1].to_radians().sin_cos();
    let (wave, wlen, invert, minw) = (p[2], p[3].max(1.0), p[4] > 0.5, p[5].clamp(0.0, 0.5));
    let tau = std::f32::consts::TAU;
    let l = luma_plane(img);
    par_build(w, h, |x, y| {
        let (fx, fy) = (x as f32, y as f32);
        let u = fx * c + fy * s;
        let v = -fx * s + fy * c + wave * (u / wlen * tau).sin();
        let f = v.rem_euclid(sp) / sp;
        let dist = (f - 0.5).abs() * 2.0;
        let lum = l[(y * w + x) as usize];
        let dark = if invert { lum } else { 1.0 - lum };
        let width = dark.max(minw);
        let ink = dist < width;
        let v = if invert { if ink { 1.0 } else { 0.0 } } else if ink { 0.0 } else { 1.0 };
        [v, v, v, 1.0]
    })
}

fn bayer(n: u32, x: u32, y: u32) -> f32 {
    // Recursive Bayer index for an n x n matrix (n a power of two).
    let mut v = 0u32;
    let mut size = n;
    let (mut xx, mut yy) = (x % n, y % n);
    let mut mul = 1u32;
    while size > 1 {
        size /= 2;
        let (qx, qy) = (xx / size, yy / size);
        let q = match (qx, qy) {
            (0, 0) => 0,
            (1, 1) => 1,
            (1, 0) => 2,
            _ => 3,
        };
        v += q * mul;
        mul *= 4;
        xx %= size;
        yy %= size;
    }
    // v = coarse quadrant + 4 * (position within it): the standard
    // recursive Bayer ordering.
    (v as f32 + 0.5) / (n * n) as f32
}

/// Threshold (0..1) of algorithm `a` at pixel (x, y). `cell` is the
/// pattern size in px; (u, v) are rotated coordinates.
fn lab_threshold(a: u32, x: u32, y: u32, cell: f32, u: f32, v: f32, cx: f32, cy: f32, seed: u32) -> f32 {
    let tau = std::f32::consts::TAU;
    let (xi, yi) = ((x as f32 / cell.max(1.0) * 4.0) as u32, (y as f32 / cell.max(1.0) * 4.0) as u32);
    let (fu, fv) = ((u / cell).rem_euclid(1.0), (v / cell).rem_euclid(1.0));
    match a {
        0 => 0.5,
        1 => hash01(((yi as i64) << 20) ^ xi as i64, seed),
        2 => (52.982_918 * (0.067_110_56 * xi as f32 + 0.005_837_15 * yi as f32).fract()).fract(),
        3 => (xi as f32 * 0.754_877_7 + yi as f32 * 0.569_840_3).fract(),
        4 => ((xi.wrapping_add(yi.wrapping_mul(237))).wrapping_mul(119) & 255) as f32 / 256.0,
        5 => ((xi ^ yi.wrapping_mul(149)).wrapping_mul(1234) & 511) as f32 / 511.0,
        6 => bayer(2, xi / 4, yi / 4),
        7 => bayer(4, xi / 4, yi / 4),
        8 => bayer(8, xi / 4, yi / 4),
        9 => bayer(16, xi / 4, yi / 4),
        10 => {
            const M: [u32; 9] = [0, 7, 3, 6, 5, 2, 4, 1, 8];
            (M[((yi / 4 % 3) * 3 + xi / 4 % 3) as usize] as f32 + 0.5) / 9.0
        }
        11 | 12 => {
            let (a2, b2) = if a == 11 { ((u + v) * 0.7071, (v - u) * 0.7071) } else { (x as f32, y as f32) };
            let (pa, pb) = ((a2 / cell).rem_euclid(1.0) - 0.5, (b2 / cell).rem_euclid(1.0) - 0.5);
            ((pa * pa + pb * pb).sqrt() / 0.7071).min(1.0)
        }
        13 => 0.5 - 0.25 * ((tau * fu).cos() + (tau * fv).cos()),
        14 => ((fu - 0.5).abs() + (fv - 0.5).abs()).min(1.0),
        15 => ((fu - 0.5).abs().min((fv - 0.5).abs()) * 2.0).min(1.0),
        16 => {
            let r3 = 3f32.sqrt();
            let (hx, hy) = (u / cell, v / (cell * r3 * 0.5));
            let row = hy.floor();
            let off = if (row as i64) % 2 == 0 { 0.0 } else { 0.5 };
            let (px, py) = ((hx + off).rem_euclid(1.0) - 0.5, hy.rem_euclid(1.0) - 0.5);
            ((px * px + py * py).sqrt() / 0.7071).min(1.0)
        }
        17 => ((((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt()) / cell).rem_euclid(1.0),
        18 => {
            let ang = (y as f32 - cy).atan2(x as f32 - cx) / tau + 0.5;
            let r = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt() / cell;
            (ang + r).rem_euclid(1.0)
        }
        19 => (fv - 0.5).abs() * 2.0,
        20 => (fu - 0.5).abs() * 2.0,
        21 => (((u + v) / cell).rem_euclid(1.0) - 0.5).abs() * 2.0,
        22 => {
            let d1 = (((u + v) / cell).rem_euclid(1.0) - 0.5).abs() * 2.0;
            let d2 = (((u - v) / cell).rem_euclid(1.0) - 0.5).abs() * 2.0;
            d1.min(d2)
        }
        23 => (((v + (u / cell * tau).sin() * cell * 0.4) / cell).rem_euclid(1.0) - 0.5).abs() * 2.0,
        24 => {
            let c = (((u / cell).floor() + (v / cell).floor()) as i64).rem_euclid(2) as f32;
            0.25 + 0.5 * c
        }
        25 => {
            let row = (v / cell).floor();
            let off = if (row as i64) % 2 == 0 { 0.0 } else { 0.5 };
            let bx = (u / (cell * 2.0) + off).rem_euclid(1.0);
            let mortar = (bx.min(1.0 - bx) * 2.0).min(fv.min(1.0 - fv) * 2.0);
            1.0 - mortar
        }
        26 => {
            let t = (fu + fv * 0.5).rem_euclid(1.0);
            (t - 0.5).abs() * 2.0
        }
        27 => hash01(((u / cell).floor() as i64) * 100_003 + (v / cell).floor() as i64, seed),
        28 => {
            let n = |gx: f32, gy: f32| hash01((gx as i64) * 100_003 + gy as i64, seed);
            let (gx, gy) = (u / cell, v / cell);
            let (x0, y0) = (gx.floor(), gy.floor());
            let (tx, ty) = (gx - x0, gy - y0);
            let s = |t: f32| t * t * (3.0 - 2.0 * t);
            let a0 = n(x0, y0) + (n(x0 + 1.0, y0) - n(x0, y0)) * s(tx);
            let a1 = n(x0, y0 + 1.0) + (n(x0 + 1.0, y0 + 1.0) - n(x0, y0 + 1.0)) * s(tx);
            a0 + (a1 - a0) * s(ty)
        }
        _ => {
            const C: [u32; 16] = [12, 5, 6, 13, 4, 0, 1, 7, 11, 3, 2, 8, 15, 10, 9, 14];
            (C[((yi / 4 % 4) * 4 + xi / 4 % 4) as usize] as f32 + 0.5) / 16.0
        }
    }
}

fn dither_lab(img: &Buffer, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width, img.height);
    let algo = p[0].round().clamp(0.0, (LAB_ALGOS.len() - 1) as f32) as u32;
    let levels = p[1].round().clamp(2.0, 64.0);
    let size = p[2].max(1.0);
    let colour = p[3] > 0.5;
    let (contrast, bright) = (p[4], p[5]);
    let (s, c) = p[6].to_radians().sin_cos();
    let seed = p[7].max(0.0) as u32;
    let cell = size * 4.0;
    let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);
    par_build(w, h, |x, y| {
        // Pixelate first when the pattern size is above 1.
        let (sx, sy) = if size > 1.0 {
            ((x as f32 / size).floor() * size, (y as f32 / size).floor() * size)
        } else {
            (x as f32, y as f32)
        };
        let src = px_at(img, sx as i64, sy as i64);
        let (u, v) = (x as f32 * c + y as f32 * s, -(x as f32) * s + y as f32 * c);
        let t = lab_threshold(algo, x, y, cell, u, v, cx, cy, seed).clamp(0.0, 0.999);
        let q = |val: f32| {
            let val = ((val - 0.5) * contrast + 0.5 + bright).clamp(0.0, 1.0);
            ((val * (levels - 1.0) + t).floor() / (levels - 1.0)).clamp(0.0, 1.0)
        };
        if colour {
            [q(src[0]), q(src[1]), q(src[2]), src[3]]
        } else {
            let l = q(0.299 * src[0] + 0.587 * src[1] + 0.114 * src[2]);
            [l, l, l, src[3]]
        }
    })
}

/// Sample a 0..1 plane of size (gw, gh) at full-res pixel (x, y), cell `c`.
fn plane_at(v: &[f32], gw: usize, gh: usize, x: u32, y: u32, c: usize) -> f32 {
    let gx = (x as usize / c).min(gw - 1);
    let gy = (y as usize / c).min(gh - 1);
    v[gy * gw + gx]
}

/// Downsampled luma grid (cell `c`) of a buffer.
fn luma_grid(buf: &Buffer, c: usize) -> (Vec<f32>, usize, usize) {
    let (w, h) = (buf.width as usize, buf.height as usize);
    let (gw, gh) = ((w / c).max(1), (h / c).max(1));
    let v = (0..gw * gh)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % gw) * c + c / 2, (i / gw) * c + c / 2);
            let o = (y.min(h - 1) * w + x.min(w - 1)) * 4;
            luma_px(&buf.pixels[o..o + 4])
        })
        .collect();
    (v, gw, gh)
}

fn reaction_diffusion(img: &Buffer, prev: Option<&Buffer>, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width, img.height);
    let c = p[4].max(1.0) as usize;
    let (feed, kill, thr, invert) = (p[2], p[3], p[5], p[6] > 0.5);
    let cont = prev.filter(|b| b.width == w && b.height == h);
    let (seed, gw, gh) = luma_grid(cont.unwrap_or(img), c);
    // State: V from the seed (picture threshold, or previous output).
    let mut v: Vec<f32> = if cont.is_some() {
        seed.iter().map(|&l| if invert { 1.0 - l } else { l }).collect()
    } else {
        seed.iter().map(|&l| if l > thr { 0.25 + 0.5 * l } else { 0.0 }).collect()
    };
    let mut u: Vec<f32> = v.iter().map(|&x| 1.0 - x).collect();
    let steps = (if cont.is_some() { p[1] } else { p[0] }) as usize;
    let lap = |a: &[f32], x: usize, y: usize| -> f32 {
        let at = |dx: isize, dy: isize| {
            let xx = (x as isize + dx).rem_euclid(gw as isize) as usize;
            let yy = (y as isize + dy).rem_euclid(gh as isize) as usize;
            a[yy * gw + xx]
        };
        -a[y * gw + x] + 0.2 * (at(1, 0) + at(-1, 0) + at(0, 1) + at(0, -1)) + 0.05 * (at(1, 1) + at(-1, 1) + at(1, -1) + at(-1, -1))
    };
    for _ in 0..steps.min(4000) {
        let (nu, nv): (Vec<f32>, Vec<f32>) = (0..gw * gh)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % gw, i / gw);
                let (a, b) = (u[i], v[i]);
                let r = a * b * b;
                ((a + lap(&u, x, y) - r + feed * (1.0 - a)).clamp(0.0, 1.0), (b + 0.5 * lap(&v, x, y) + r - (kill + feed) * b).clamp(0.0, 1.0))
            })
            .unzip();
        u = nu;
        v = nv;
    }
    par_build(w, h, |x, y| {
        let mut k = (plane_at(&v, gw, gh, x, y, c) * 2.5).clamp(0.0, 1.0);
        if invert {
            k = 1.0 - k;
        }
        [k, k, k, 1.0]
    })
}

fn cellular(img: &Buffer, prev: Option<&Buffer>, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width, img.height);
    let rule = p[0].round() as u32;
    let (thr, c, reseed) = (p[1], p[2].max(1.0) as usize, p[5].clamp(0.0, 1.0));
    let cont = prev.filter(|b| b.width == w && b.height == h);
    let (pic, gw, gh) = luma_grid(img, c);
    let mut alive: Vec<bool> = match cont {
        Some(pb) => {
            let (pv, _, _) = luma_grid(pb, c);
            pv.iter().zip(pic.iter()).enumerate().map(|(i, (&a, &l))| {
                a > 0.5 || (reseed > 0.0 && l > thr && hash01(i as i64, 3) < reseed * 0.2)
            }).collect()
        }
        None => pic.iter().map(|&l| l > thr).collect(),
    };
    let (birth, survive): (&[u8], &[u8]) = match rule {
        1 => (&[3, 6], &[2, 3]),
        2 => (&[2], &[]),
        3 => (&[3, 6, 7, 8], &[3, 4, 6, 7, 8]),
        _ => (&[3], &[2, 3]),
    };
    let steps = (if cont.is_some() { p[4] } else { p[3] }) as usize;
    for _ in 0..steps.min(1000) {
        alive = (0..gw * gh)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % gw, i / gw);
                let mut n = 0u8;
                for dy in [-1isize, 0, 1] {
                    for dx in [-1isize, 0, 1] {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let xx = (x as isize + dx).rem_euclid(gw as isize) as usize;
                        let yy = (y as isize + dy).rem_euclid(gh as isize) as usize;
                        n += alive[yy * gw + xx] as u8;
                    }
                }
                if alive[i] { survive.contains(&n) } else { birth.contains(&n) }
            })
            .collect();
    }
    par_build(w, h, |x, y| {
        let gx = (x as usize / c).min(gw - 1);
        let gy = (y as usize / c).min(gh - 1);
        let k = if alive[gy * gw + gx] { 1.0 } else { 0.0 };
        [k, k, k, 1.0]
    })
}

fn particle_flow(img: &Buffer, prev: Option<&Buffer>, p: &[f32; 8], time: f32) -> Buffer {
    let (w, h) = (img.width, img.height);
    let (wu, hu) = (w as usize, h as usize);
    let s = p[0].max(2.0);
    let (speed, trail, size, along, colour, seed) = (p[1], p[2].clamp(0.0, 0.99), p[3].max(0.2), p[4] > 0.5, p[5] > 0.5, p[6] as u32);
    let l = luma_plane(img);
    let grad = |x: f32, y: f32| -> (f32, f32) {
        let xi = (x as isize).clamp(1, wu as isize - 2) as usize;
        let yi = (y as isize).clamp(1, hu as isize - 2) as usize;
        let gx = l[yi * wu + xi + 1] - l[yi * wu + xi - 1];
        let gy = l[(yi + 1) * wu + xi] - l[(yi - 1) * wu + xi];
        (gx, gy)
    };
    // Advect a jittered grid of particles; each lives for a cycle so the
    // field keeps refreshing.
    let (cols, rows) = ((w as f32 / s) as usize + 1, (h as f32 / s) as usize + 1);
    let life = 2.0f32;
    let mut dots: Vec<(f32, f32, [f32; 3])> = Vec::with_capacity(cols * rows);
    for gy in 0..rows {
        for gx in 0..cols {
            let key = (gy * cols + gx) as i64;
            let phase = hash01(key, seed ^ 5) * life;
            let age = (time + phase).rem_euclid(life);
            let mut x = (gx as f32 + hash01(key, seed)) * s;
            let mut y = (gy as f32 + hash01(key, seed ^ 9)) * s;
            let steps = 12;
            let dt = age * speed / steps as f32;
            for _ in 0..steps {
                let (gx2, gy2) = grad(x, y);
                let n = (gx2 * gx2 + gy2 * gy2).sqrt().max(1e-4);
                let (dx, dy) = if along { (-gy2 / n, gx2 / n) } else { (gx2 / n, gy2 / n) };
                x += dx * dt;
                y += dy * dt;
            }
            if x < 0.0 || y < 0.0 || x >= w as f32 || y >= h as f32 {
                continue;
            }
            let src = px_at(img, x as i64, y as i64);
            let c = if colour { [src[0], src[1], src[2]] } else { [1.0, 1.0, 1.0] };
            dots.push((x, y, c));
        }
    }
    let mut canvas = vec![[0.0f32; 3]; wu * hu];
    if let Some(pb) = prev.filter(|b| b.width == w && b.height == h) {
        canvas.par_iter_mut().zip(pb.pixels.par_chunks(4)).for_each(|(o, q)| {
            for k in 0..3 {
                o[k] = q[k] as f32 / 255.0 * trail;
            }
        });
    }
    let r = (size * 2.0).ceil() as i64;
    for (x, y, c) in dots {
        for dy in -r..=r {
            for dx in -r..=r {
                let (px, py) = (x as i64 + dx, y as i64 + dy);
                if px < 0 || py < 0 || px >= w as i64 || py >= h as i64 {
                    continue;
                }
                let d2 = (px as f32 - x).powi(2) + (py as f32 - y).powi(2);
                let a = (-d2 / (size * size)).exp();
                let o = &mut canvas[py as usize * wu + px as usize];
                for k in 0..3 {
                    o[k] = o[k].max(c[k] * a);
                }
            }
        }
    }
    par_build(w, h, |x, y| {
        let c = canvas[y as usize * wu + x as usize];
        [c[0], c[1], c[2], 1.0]
    })
}

fn coherent(img: &Buffer, prev: Option<&Buffer>, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width as usize, img.height as usize);
    let (memory, levels, contrast) = (p[0].clamp(-1.0, 1.0), p[1].round().clamp(2.0, 16.0), p[2]);
    let space = p[3].round() as u8;
    let l: Vec<f32> = luma_plane(img).into_iter().map(|v| crate::dither::fx_extra::tone_space(v, space)).collect();
    let pl = prev.filter(|b| b.width as usize == w && b.height as usize == h).map(luma_plane);
    let mut v: Vec<f32> = l.iter().map(|&x| ((x - 0.5) * contrast + 0.5).clamp(0.0, 1.0)).collect();
    // Bias toward (or away from) last frame's dots, then Floyd-Steinberg.
    if let Some(pl) = &pl {
        for (a, &b) in v.iter_mut().zip(pl.iter()) {
            *a += memory * (b - 0.5) * 0.35;
        }
    }
    let q = levels - 1.0;
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let old = v[i];
            let new = (old * q).round().clamp(0.0, q) / q;
            out[i] = new;
            let e = old - new;
            if x + 1 < w {
                v[i + 1] += e * 7.0 / 16.0;
            }
            if y + 1 < h {
                if x > 0 {
                    v[i + w - 1] += e * 3.0 / 16.0;
                }
                v[i + w] += e * 5.0 / 16.0;
                if x + 1 < w {
                    v[i + w + 1] += e * 1.0 / 16.0;
                }
            }
        }
    }
    gray_buffer(w as u32, h as u32, &out)
}

fn scope_lines(img: &Buffer, p: &[f32; 8], time: f32) -> Buffer {
    let (w, h) = (img.width, img.height);
    let rows = p[0].max(1.0);
    let (amp, thick, freq, speed, drive, gate) = (p[1], p[2].max(0.3), p[3], p[4], p[5].clamp(0.0, 1.0), p[6].clamp(0.0, 1.0));
    let spacing = h as f32 / rows;
    let l = luma_plane(img);
    let tau = std::f32::consts::TAU;
    par_build(w, h, |x, y| {
        let fy = y as f32;
        let r0 = (fy / spacing).floor() as i64;
        let mut best = 0.0f32;
        for r in [r0 - 1, r0, r0 + 1] {
            if r < 0 || r as f32 >= rows {
                continue;
            }
            let y0 = (r as f32 + 0.5) * spacing;
            let li = l[(y0.min(h as f32 - 1.0) as u32 * w + x) as usize];
            let sine = (x as f32 / w as f32 * freq * tau + time * speed + r as f32 * 0.7).sin();
            let sig = (li - 0.5) * 2.0 * drive + sine * (1.0 - drive);
            let ty = y0 - sig * amp;
            let d = (fy - ty).abs();
            let mut k = (1.0 - (d - thick * 0.5).max(0.0)).clamp(0.0, 1.0);
            if gate > 0.0 {
                k *= ((li - gate * 0.5) / 0.1).clamp(0.0, 1.0);
            }
            best = best.max(k);
        }
        [best, best, best, 1.0]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bayer_4x4_is_a_permutation() {
        let mut v: Vec<u32> = (0..16).map(|i| (bayer(4, i % 4, i / 4) * 16.0) as u32).collect();
        v.sort();
        assert_eq!(v, (0..16).collect::<Vec<_>>());
    }

    #[test]
    fn every_lab_algorithm_runs() {
        let mut img = Buffer::new(24, 24);
        for (i, p) in img.pixels.chunks_mut(4).enumerate() {
            let v = (i * 7 % 255) as u8;
            p.copy_from_slice(&[v, v, v, 255]);
        }
        for a in 0..LAB_ALGOS.len() {
            let mut p = FxKind::DitherLab.defaults();
            p[0] = a as f32;
            let out = dither_lab(&img, &p);
            assert!(out.pixels.chunks(4).all(|q| q[0] == 0 || q[0] == 255), "algo {a}");
        }
    }

    #[test]
    fn mask_merge_picks_layers_by_mask() {
        let mut sub = Buffer::new(4, 1);
        sub.pixels.chunks_mut(4).for_each(|p| p.copy_from_slice(&[200, 0, 0, 255]));
        let mut bg = Buffer::new(4, 1);
        bg.pixels.chunks_mut(4).for_each(|p| p.copy_from_slice(&[0, 0, 200, 255]));
        let mut mask = Buffer::new(4, 1);
        for (i, p) in mask.pixels.chunks_mut(4).enumerate() {
            let v = if i < 2 { 255 } else { 0 };
            p.copy_from_slice(&[v, v, v, 255]);
        }
        let mut p = FxKind::MaskMerge.defaults();
        p[0] = 0.0; // no feather
        let out = mask_merge(&sub, Some(&bg), Some(&mask), None, &p, &box_blur);
        assert_eq!(&out.pixels[0..3], &[200, 0, 0]);
        assert_eq!(&out.pixels[12..15], &[0, 0, 200]);
        p[2] = 1.0; // invert
        let out = mask_merge(&sub, Some(&bg), Some(&mask), None, &p, &box_blur);
        assert_eq!(&out.pixels[0..3], &[0, 0, 200]);
    }

    #[test]
    fn every_kind_runs_and_keeps_size() {
        let mut img = Buffer::new(40, 30);
        for (i, p) in img.pixels.chunks_mut(4).enumerate() {
            let v = (i % 255) as u8;
            p.copy_from_slice(&[v, 255 - v, v / 2, 255]);
        }
        for kind in [
            FxKind::LineTaper,
            FxKind::ParticleScatter,
            FxKind::EdgeTraceLines,
            FxKind::ChromaticLineSplit,
            FxKind::Afterglow,
            FxKind::DepthFromImage,
            FxKind::SubjectIsolation,
            FxKind::GlowStreaks,
            FxKind::TextOverlay,
            FxKind::HalftoneLines,
            FxKind::DitherLab,
            FxKind::ReactionDiffusion,
            FxKind::CellularAutomata,
            FxKind::ParticleFlow,
            FxKind::CoherentDiffusion,
            FxKind::ScopeLines,
            FxKind::MaskMerge,
            FxKind::KeyMask,
            FxKind::MaskMath,
            FxKind::LumaMask,
            FxKind::ChromaSubsample,
            FxKind::DctCrush,
            FxKind::WaveletCrush,
            FxKind::StreamDamage,
            FxKind::BitRot,
            FxKind::Interlace,
            FxKind::Aliasing,
            FxKind::CodecRoundtrip,
            FxKind::Stipple,
            FxKind::DepthFromMotion,
            FxKind::CustomKernel,
            FxKind::ThresholdMap,
            FxKind::Shader,
            FxKind::Recombine,
        ] {
            let out = run(kind, &img, None, &kind.defaults(), "HELLO 42", 1.0, Some(&img));
            assert_eq!((out.width, out.height), (40, 30), "{kind:?}");
            assert!(kind.params().len() <= 8);
        }
    }
}
