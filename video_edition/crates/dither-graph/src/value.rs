use std::sync::Arc;

use dither_core::Buffer;

/// Images travel between nodes as shared, immutable buffers: caching a
/// node's output and handing it to several consumers is a refcount bump
/// instead of a full-frame copy (8 MB per copy at 1080p).
pub type ImageRef = Arc<Buffer>;

/// The data type that flows along a wire between two node ports. This
/// is the concrete implementation of the "wire data types" from the
/// planning doc's node system design (section 3): `Image`, `Scalar`,
/// `Color`, `Palette`, and `Pattern`/`KernelMatrix`.
///
/// Phase 2 only produces and consumes `Image` and `Pattern` values --
/// `Scalar`, `Color`, and `Palette` exist here now so the type doesn't
/// need to change shape when Phase 3 adds the node categories that use
/// them (Math, Color, Palette Selection).
#[derive(Clone, Debug)]
pub enum Value {
    Image(ImageRef),
    Scalar(f32),
    Color([f32; 4]),
    Palette(Vec<[f32; 4]>),
    Pattern(PatternMatrix),
    /// A raw per-pixel `[0, 1]` data field -- what `Sensor` outputs and
    /// what a warp/overlay's `modulation` input expects. Deliberately
    /// distinct from `Image`: an `Image` is RGBA `u8` (lossy once you
    /// round-trip a fine reading through it, and semantically "a
    /// picture"), while `Modulation` stays `f32` end-to-end and reads
    /// as "a field of numbers meant to drive another parameter", not
    /// something meant to be looked at directly. Convert to/from Image
    /// explicitly via the `Convert` node when you do want to view or
    /// route a reading through the normal image pipeline.
    Modulation(ModulationMap),
}

impl Value {
    /// Wrap a freshly computed buffer.
    pub fn img(b: Buffer) -> Self {
        Value::Image(Arc::new(b))
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Image(_) => "Image",
            Value::Scalar(_) => "Scalar",
            Value::Color(_) => "Color",
            Value::Palette(_) => "Palette",
            Value::Pattern(_) => "Pattern",
            Value::Modulation(_) => "Modulation",
        }
    }
}

/// A `width * height` field of `[0, 1]` values -- see `Value::Modulation`.
#[derive(Clone, Debug)]
pub struct ModulationMap {
    pub width: u32,
    pub height: u32,
    /// Row-major, `width * height` entries, each in `[0.0, 1.0]`.
    pub data: Vec<f32>,
}

/// A small, tileable 2D array of threshold values in `[0.0, 1.0]` --
/// what a Bayer/blue-noise/halftone generator produces and what
/// Ordered Dither (and, later, custom threshold nodes) consumes.
/// Deliberately distinct from `Image`: a 4x4 Bayer matrix and a
/// 4000x3000 photo are both "grids of numbers" but should never be
/// interchangeable on a wire, which is exactly what having a separate
/// `Value::Pattern` variant enforces at the type level.
#[derive(Clone, Debug)]
pub struct PatternMatrix {
    pub width: usize,
    pub height: usize,
    /// Row-major, `width * height` entries, each in `[0.0, 1.0]`.
    pub data: Vec<f32>,
}

impl PatternMatrix {
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[(y % self.height) * self.width + (x % self.width)]
    }
}
