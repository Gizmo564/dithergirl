use image::{DynamicImage, RgbaImage};
use rayon::prelude::*;

/// The universal image data type passed between pipeline stages (and,
/// later, between node graph ports). Stored as interleaved 8-bit RGBA,
/// row-major, top-to-bottom.
///
/// A `frame` index/count isn't modeled yet — v1 only handles still
/// images — but every algorithm here operates on a single flat buffer
/// so extending `Buffer` with a frame dimension later (Phase 7, GIF /
/// frame-sequence support) won't require touching this API.
#[derive(Clone)]
pub struct Buffer {
    pub width: u32,
    pub height: u32,
    /// RGBA8, 4 bytes per pixel, `pixels.len() == width * height * 4`.
    pub pixels: Vec<u8>,
}

/// Hand-written rather than derived: a derived impl would dump every
/// pixel byte, which is both useless and enormous for anything but a
/// tiny test image.
impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("pixels_len", &self.pixels.len())
            .finish()
    }
}

impl Buffer {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pixels: vec![0u8; (width * height * 4) as usize],
        }
    }

    pub fn from_dynamic_image(img: &DynamicImage) -> Self {
        let rgba = img.to_rgba8();
        let (width, height) = rgba.dimensions();
        Self {
            width,
            height,
            pixels: rgba.into_raw(),
        }
    }

    pub fn to_rgba_image(&self) -> RgbaImage {
        RgbaImage::from_raw(self.width, self.height, self.pixels.clone())
            .expect("Buffer pixel count did not match width * height * 4")
    }

    /// Per-pixel luminance in `[0.0, 1.0]` using Rec. 601 luma weights.
    /// This is the grayscale signal that every dithering algorithm below
    /// thresholds/diffuses. A dedicated "Grayscale" node with selectable
    /// weighting (see planning doc section 3) will replace this fixed
    /// conversion once the node graph exists.
    pub fn to_grayscale_f32(&self) -> Vec<f32> {
        // Parallel over pixels (rayon); order is preserved by `collect`.
        self.pixels
            .par_chunks_exact(4)
            .map(|chunk| {
                let r = chunk[0] as f32 / 255.0;
                let g = chunk[1] as f32 / 255.0;
                let b = chunk[2] as f32 / 255.0;
                0.299 * r + 0.587 * g + 0.114 * b
            })
            .collect()
    }

    /// Build an RGBA buffer from a single-channel grayscale signal in
    /// `[0.0, 1.0]`. This is the same conversion as [`Self::from_bw_mask`]
    /// under the hood -- there's nothing binary-specific about the math,
    /// just a name that reads better at continuous-grayscale call sites
    /// (e.g. the node graph's Grayscale node).
    pub fn from_luma_f32(width: u32, height: u32, luma: &[f32]) -> Self {
        Self::from_bw_mask(width, height, luma)
    }

    /// Build an RGBA buffer from a single-channel black/white mask
    /// (`0.0` = black, `1.0` = white), the common output shape for the
    /// v1 dithering algorithms.
    pub fn from_bw_mask(width: u32, height: u32, mask: &[f32]) -> Self {
        let mut pixels = vec![0u8; (width * height * 4) as usize];
        pixels.par_chunks_exact_mut(4).zip(mask.par_iter()).for_each(|(px, &v)| {
            let byte = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            px[0] = byte;
            px[1] = byte;
            px[2] = byte;
            px[3] = 255;
        });
        Self {
            width,
            height,
            pixels,
        }
    }
}
