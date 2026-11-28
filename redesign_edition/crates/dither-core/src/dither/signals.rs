//! Control-signal helpers: LFOs and whole-image statistics (turned into
//! Modulation values by the graph).

use crate::buffer::Buffer;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LfoShape {
    Sine,
    Triangle,
    Saw,
    Square,
    /// A new random value each cycle (stepped).
    SampleHold,
    /// Random values smoothly interpolated (wandering).
    SmoothRandom,
}

impl LfoShape {
    pub const ALL: [LfoShape; 6] = [
        LfoShape::Sine,
        LfoShape::Triangle,
        LfoShape::Saw,
        LfoShape::Square,
        LfoShape::SampleHold,
        LfoShape::SmoothRandom,
    ];
    pub fn label(&self) -> &'static str {
        match self {
            LfoShape::Sine => "Sine",
            LfoShape::Triangle => "Triangle",
            LfoShape::Saw => "Saw",
            LfoShape::Square => "Square",
            LfoShape::SampleHold => "Random (stepped)",
            LfoShape::SmoothRandom => "Random (smooth)",
        }
    }
}

/// Deterministic 0..1 hash of an integer and a seed.
pub fn hash01(i: i64, seed: u32) -> f32 {
    let mut x = (i as u64) ^ ((seed as u64) << 32) ^ 0x9E37_79B9_7F4A_7C15;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 40) as f32 / (1u64 << 24) as f32
}

/// LFO value in 0..1 at `seconds`.
pub fn lfo_value(shape: LfoShape, seconds: f32, rate_hz: f32, phase: f32, duty: f32, seed: u32) -> f32 {
    let t = seconds * rate_hz + phase;
    let f = t - t.floor();
    match shape {
        LfoShape::Sine => 0.5 + 0.5 * (std::f32::consts::TAU * f).sin(),
        LfoShape::Triangle => 1.0 - (2.0 * f - 1.0).abs(),
        LfoShape::Saw => f,
        LfoShape::Square => {
            if f < duty.clamp(0.0, 1.0) {
                1.0
            } else {
                0.0
            }
        }
        LfoShape::SampleHold => hash01(t.floor() as i64, seed),
        LfoShape::SmoothRandom => {
            let i = t.floor() as i64;
            let a = hash01(i, seed);
            let b = hash01(i + 1, seed);
            let s = f * f * (3.0 - 2.0 * f);
            a + (b - a) * s
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StatKind {
    Brightness,
    Saturation,
    Red,
    Green,
    Blue,
    Contrast,
    Edges,
    /// How much changed since the previous frame.
    Motion,
}

impl StatKind {
    pub const ALL: [StatKind; 8] = [
        StatKind::Brightness,
        StatKind::Saturation,
        StatKind::Red,
        StatKind::Green,
        StatKind::Blue,
        StatKind::Contrast,
        StatKind::Edges,
        StatKind::Motion,
    ];
    pub fn label(&self) -> &'static str {
        match self {
            StatKind::Brightness => "Brightness",
            StatKind::Saturation => "Saturation",
            StatKind::Red => "Red",
            StatKind::Green => "Green",
            StatKind::Blue => "Blue",
            StatKind::Contrast => "Contrast",
            StatKind::Edges => "Edge amount",
            StatKind::Motion => "Motion amount",
        }
    }
}

#[inline]
fn luma8(p: &[u8]) -> f32 {
    (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0
}

/// One number (roughly 0..1) summarizing the whole image. `prev` is the
/// previous frame (Motion only; 0 when absent or a different size).
pub fn image_stat(img: &Buffer, kind: StatKind, prev: Option<&Buffer>) -> f32 {
    let n = (img.pixels.len() / 4).max(1) as f64;
    let px = &img.pixels;
    let mean = |f: &(dyn Fn(&[u8]) -> f32 + Sync)| -> f32 { (px.par_chunks(4).map(|p| f(p) as f64).sum::<f64>() / n) as f32 };
    match kind {
        StatKind::Brightness => mean(&|p| luma8(p)),
        StatKind::Saturation => mean(&|p| {
            let mx = p[0].max(p[1]).max(p[2]) as f32;
            let mn = p[0].min(p[1]).min(p[2]) as f32;
            if mx <= 0.0 {
                0.0
            } else {
                (mx - mn) / mx
            }
        }),
        StatKind::Red => mean(&|p| p[0] as f32 / 255.0),
        StatKind::Green => mean(&|p| p[1] as f32 / 255.0),
        StatKind::Blue => mean(&|p| p[2] as f32 / 255.0),
        StatKind::Contrast => {
            let m = mean(&|p| luma8(p));
            let var = mean(&|p| {
                let d = luma8(p) - m;
                d * d
            });
            (var.sqrt() * 3.0).min(1.0)
        }
        StatKind::Edges => {
            let (w, h) = (img.width as usize, img.height as usize);
            if w < 2 || h < 2 {
                return 0.0;
            }
            let s: f64 = (0..h - 1)
                .into_par_iter()
                .map(|y| {
                    let mut acc = 0.0f64;
                    for x in 0..w - 1 {
                        let o = (y * w + x) * 4;
                        let c = luma8(&px[o..o + 4]);
                        let r = luma8(&px[o + 4..o + 8]);
                        let d = luma8(&px[o + w * 4..o + w * 4 + 4]);
                        acc += ((c - r).abs() + (c - d).abs()) as f64;
                    }
                    acc
                })
                .sum();
            ((s / ((w - 1) * (h - 1)) as f64) as f32 * 4.0).min(1.0)
        }
        StatKind::Motion => match prev {
            Some(p) if p.width == img.width && p.height == img.height => {
                let s: f64 = px
                    .par_chunks(4)
                    .zip(p.pixels.par_chunks(4))
                    .map(|(a, b)| (luma8(a) - luma8(b)).abs() as f64)
                    .sum();
                ((s / n) as f32 * 5.0).min(1.0)
            }
            _ => 0.0,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfo_shapes_stay_in_range_and_hit_expected_points() {
        for shape in LfoShape::ALL {
            for i in 0..200 {
                let v = lfo_value(shape, i as f32 * 0.013, 1.7, 0.2, 0.5, 3);
                assert!((0.0..=1.0).contains(&v), "{shape:?} gave {v}");
            }
        }
        assert!((lfo_value(LfoShape::Saw, 0.25, 1.0, 0.0, 0.5, 1) - 0.25).abs() < 1e-5);
        assert!((lfo_value(LfoShape::Triangle, 0.5, 1.0, 0.0, 0.5, 1) - 1.0).abs() < 1e-5);
        assert_eq!(lfo_value(LfoShape::Square, 0.1, 1.0, 0.0, 0.5, 1), 1.0);
        assert_eq!(lfo_value(LfoShape::Square, 0.6, 1.0, 0.0, 0.5, 1), 0.0);
    }

    #[test]
    fn stats_on_flat_images() {
        let mut b = Buffer::new(8, 8);
        for p in b.pixels.chunks_mut(4) {
            p.copy_from_slice(&[255, 255, 255, 255]);
        }
        assert!((image_stat(&b, StatKind::Brightness, None) - 1.0).abs() < 1e-3);
        assert!(image_stat(&b, StatKind::Contrast, None) < 1e-3);
        assert!(image_stat(&b, StatKind::Edges, None) < 1e-3);
        assert_eq!(image_stat(&b, StatKind::Motion, Some(&b)), 0.0);
        assert_eq!(image_stat(&b, StatKind::Motion, None), 0.0);
    }
}
