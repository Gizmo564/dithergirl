//! Palette-related operations: extracting a small representative color
//! set from an image (or a region of one), mapping pixels onto an
//! explicit palette with no dithering, and Yliluoma-style arbitrary-
//! palette positional dithering. These are what make the `Palette` wire
//! type (defined in `dither-graph`'s `Value` but previously unused by
//! any node) actually load-bearing.

use rayon::prelude::*;
use crate::Buffer;
use super::ordered::bayer_matrix;

/// Extracts a `k`-color palette from `buf` via the median-cut
/// algorithm: repeatedly splits the widest-ranging color bucket (by
/// whichever of R/G/B has the largest spread in that bucket) at its
/// median, until there are `k` buckets, then averages each bucket's
/// pixels into one palette color. Large images are subsampled (roughly
/// every Nth pixel, capped around 20,000 samples) rather than read in
/// full to keep the bucket-splitting cost bounded -- median-cut
/// produces a set of *representative* colors, not an exact per-pixel
/// fit, so subsampling barely changes the result for any source with
/// real color redundancy (i.e. basically every photo).
pub fn extract_palette(buf: &Buffer, k: u32) -> Vec<[f32; 4]> {
    let pixel_count = (buf.width as usize) * (buf.height as usize);
    let stride = (pixel_count / 20_000).max(1);
    let mut samples: Vec<[u8; 3]> = Vec::with_capacity(pixel_count / stride + 1);
    for (i, px) in buf.pixels.chunks_exact(4).enumerate() {
        if i % stride == 0 {
            samples.push([px[0], px[1], px[2]]);
        }
    }
    palette_from_samples(samples, k)
}

/// Same idea as `extract_palette`, but only over a square region
/// (`2*radius+1` pixels wide) centered on normalized `(cx, cy)` -- the
/// "Palette From Region" node, letting you pull a palette from just
/// part of an image instead of the whole thing.
pub fn extract_palette_region(buf: &Buffer, cx: f32, cy: f32, radius: u32, k: u32) -> Vec<[f32; 4]> {
    if buf.width == 0 || buf.height == 0 {
        return vec![[0.0, 0.0, 0.0, 1.0]];
    }
    let center_x = ((cx.clamp(0.0, 1.0) * (buf.width - 1) as f32).round() as i32).min(buf.width as i32 - 1);
    let center_y = ((cy.clamp(0.0, 1.0) * (buf.height - 1) as f32).round() as i32).min(buf.height as i32 - 1);
    let r = radius as i32;
    let mut samples = Vec::new();
    for y in (center_y - r)..=(center_y + r) {
        if y < 0 || y >= buf.height as i32 {
            continue;
        }
        for x in (center_x - r)..=(center_x + r) {
            if x < 0 || x >= buf.width as i32 {
                continue;
            }
            let idx = ((y as u32 * buf.width + x as u32) * 4) as usize;
            samples.push([buf.pixels[idx], buf.pixels[idx + 1], buf.pixels[idx + 2]]);
        }
    }
    palette_from_samples(samples, k)
}

fn palette_from_samples(samples: Vec<[u8; 3]>, k: u32) -> Vec<[f32; 4]> {
    if samples.is_empty() {
        return vec![[0.0, 0.0, 0.0, 1.0]];
    }
    median_cut_split(samples, k.max(1) as usize)
        .into_iter()
        .map(|bucket| average_rgb(&bucket))
        .collect()
}

fn average_rgb(bucket: &[[u8; 3]]) -> [f32; 4] {
    let mut sum = [0u64; 3];
    for px in bucket {
        for c in 0..3 {
            sum[c] += px[c] as u64;
        }
    }
    let n = (bucket.len().max(1)) as f64;
    [
        (sum[0] as f64 / n / 255.0) as f32,
        (sum[1] as f64 / n / 255.0) as f32,
        (sum[2] as f64 / n / 255.0) as f32,
        1.0,
    ]
}

fn median_cut_split(samples: Vec<[u8; 3]>, k: usize) -> Vec<Vec<[u8; 3]>> {
    let mut buckets = vec![samples];
    while buckets.len() < k {
        let mut best_idx = 0;
        let mut best_channel = 0;
        let mut best_range = 0u32;
        for (i, b) in buckets.iter().enumerate() {
            let (ch, range) = widest_channel(b);
            if range > best_range {
                best_range = range;
                best_idx = i;
                best_channel = ch;
            }
        }
        if best_range == 0 {
            break; // every remaining bucket is already a single flat color
        }
        let bucket = buckets.remove(best_idx);
        if bucket.len() < 2 {
            buckets.push(bucket);
            break;
        }
        let mut sorted = bucket;
        sorted.sort_by_key(|px| px[best_channel]);
        let mid = sorted.len() / 2;
        let hi = sorted.split_off(mid);
        buckets.push(sorted);
        buckets.push(hi);
    }
    buckets
}

fn widest_channel(bucket: &[[u8; 3]]) -> (usize, u32) {
    let mut min = [255u8; 3];
    let mut max = [0u8; 3];
    for px in bucket {
        for c in 0..3 {
            min[c] = min[c].min(px[c]);
            max[c] = max[c].max(px[c]);
        }
    }
    let ranges = [
        max[0] as u32 - min[0] as u32,
        max[1] as u32 - min[1] as u32,
        max[2] as u32 - min[2] as u32,
    ];
    let mut best = (0usize, ranges[0]);
    for (ch, &r) in ranges.iter().enumerate().skip(1) {
        if r > best.1 {
            best = (ch, r);
        }
    }
    best
}

/// Renders `palette` as equal-width vertical color stripes across a
/// `width x height` canvas -- a swatch-strip preview, and the Palette ->
/// Image conversion's building block. An empty palette renders solid
/// black.
pub fn palette_stripes(width: u32, height: u32, palette: &[[f32; 4]]) -> Buffer {
    let mut out = Buffer::new(width, height);
    if palette.is_empty() {
        return out;
    }
    let n = palette.len() as u32;
    for x in 0..width {
        let idx = ((x * n) / width.max(1)).min(n - 1) as usize;
        let color = palette[idx];
        for y in 0..height {
            let o = ((y * width + x) * 4) as usize;
            out.pixels[o] = (color[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            out.pixels[o + 1] = (color[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            out.pixels[o + 2] = (color[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            out.pixels[o + 3] = (color[3].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    out
}

/// Maps every pixel of `buf` to its nearest color in `palette` (plain
/// Euclidean RGB distance) -- posterization to a real, explicit set of
/// colors, no dithering at all. Returns `buf` unchanged if `palette` is
/// empty (nothing to map onto).
pub fn palette_quantize(buf: &Buffer, palette: &[[f32; 4]]) -> Buffer {
    if palette.is_empty() {
        return buf.clone();
    }
    let mut out = buf.clone();
    out.pixels.par_chunks_exact_mut(4).for_each(|px| {
        let target = [px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0];
        let nearest = nearest_color(palette, target);
        px[0] = (nearest[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        px[1] = (nearest[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        px[2] = (nearest[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    });
    out
}

fn nearest_color(palette: &[[f32; 4]], target: [f32; 3]) -> [f32; 4] {
    let mut best = palette[0];
    let mut best_dist = dist_sq(best, target);
    for &c in &palette[1..] {
        let d = dist_sq(c, target);
        if d < best_dist {
            best_dist = d;
            best = c;
        }
    }
    best
}

fn dist_sq(c: [f32; 4], target: [f32; 3]) -> f32 {
    let dr = c[0] - target[0];
    let dg = c[1] - target[1];
    let db = c[2] - target[2];
    dr * dr + dg * dg + db * db
}

/// Arbitrary-palette *positional* dithering, in the spirit of Joel
/// Yliluoma's algorithm (see bisqwit.iki.fi's writeup): rather than
/// snapping each pixel to its single nearest palette color (which is
/// all `palette_quantize` does), this builds a small ordered list of
/// palette colors whose *mix* approximates the pixel's true color, then
/// uses a Bayer threshold matrix (`matrix_size x matrix_size`) to pick
/// which candidate in that list "wins" at each pixel position -- the
/// same idea as ordered dithering, but against a per-pixel custom
/// candidate list instead of a single fixed 2-level threshold.
///
/// This is a *simplified, greedy* approximation of Yliluoma's actual
/// algorithm, not a byte-for-byte port: the original searches for an
/// optimal mixing proportion among a candidate set; this instead adds
/// one palette color at a time, always picking whichever color brings
/// the running average closest to the target (see `greedy_candidates`).
/// Slower to converge to a truly optimal mix, much simpler to implement
/// correctly, and visually similar for reasonable palette sizes.
pub fn yliluoma_dither(buf: &Buffer, palette: &[[f32; 4]], matrix_size: u32) -> Buffer {
    if palette.is_empty() {
        return buf.clone();
    }
    let n = matrix_size.max(2) as usize;
    let candidate_count = (n * n).clamp(2, 64);
    let matrix = bayer_matrix(matrix_size.max(2));
    let w = buf.width.max(1) as usize;
    let target_of = |k: [u8; 3]| [k[0] as f32 / 255.0, k[1] as f32 / 255.0, k[2] as f32 / 255.0];

    // Flat-colored regions (skies, backgrounds, generator output) repeat
    // the same color a lot, so precompute each *unique* color's candidate
    // list once -- in parallel. Photos can have hundreds of thousands of
    // unique colors, so past a cap we skip the table (it would cost
    // gigabytes) and compute per pixel instead, still in parallel.
    let mut keys: Vec<[u8; 3]> = buf.pixels.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect();
    keys.sort_unstable();
    keys.dedup();
    const MAX_CACHED: usize = 65_536;
    let cache: Option<std::collections::HashMap<[u8; 3], Vec<[f32; 4]>>> = if keys.len() <= MAX_CACHED {
        Some(
            keys.into_par_iter()
                .map(|k| (k, greedy_candidates(palette, target_of(k), candidate_count)))
                .collect(),
        )
    } else {
        None
    };

    let mut out = buf.clone();
    out.pixels.par_chunks_exact_mut(4).enumerate().for_each(|(i, px)| {
        let (x, y) = (i % w, i / w);
        let key = [px[0], px[1], px[2]];
        let owned;
        let candidates: &Vec<[f32; 4]> = match &cache {
            Some(c) => &c[&key],
            None => {
                owned = greedy_candidates(palette, target_of(key), candidate_count);
                &owned
            }
        };
        let threshold = matrix[y % n][x % n];
        let pick = ((threshold * candidates.len() as f32) as usize).min(candidates.len() - 1);
        let chosen = candidates[pick];
        px[0] = (chosen[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        px[1] = (chosen[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        px[2] = (chosen[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    });
    out
}

fn greedy_candidates(palette: &[[f32; 4]], target: [f32; 3], count: usize) -> Vec<[f32; 4]> {
    let mut chosen: Vec<[f32; 4]> = Vec::with_capacity(count);
    let mut running_sum = [0.0f32; 3];
    for step in 0..count {
        let n = (step + 1) as f32;
        let mut best_idx = 0;
        let mut best_err = f32::MAX;
        for (i, color) in palette.iter().enumerate() {
            let avg_r = (running_sum[0] + color[0]) / n;
            let avg_g = (running_sum[1] + color[1]) / n;
            let avg_b = (running_sum[2] + color[2]) / n;
            let dr = avg_r - target[0];
            let dg = avg_g - target[1];
            let db = avg_b - target[2];
            let err = dr * dr + dg * dg + db * db;
            if err < best_err {
                best_err = err;
                best_idx = i;
            }
        }
        let picked = palette[best_idx];
        running_sum[0] += picked[0];
        running_sum[1] += picked[1];
        running_sum[2] += picked[2];
        chosen.push(picked);
    }
    // Sort by luminance so the threshold matrix sweeps smoothly from
    // dark to light candidates instead of in pick-order (which can jump
    // around and look noisier than necessary).
    chosen.sort_by(|a, b| {
        let la = 0.299 * a[0] + 0.587 * a[1] + 0.114 * a[2];
        let lb = 0.299 * b[0] + 0.587 * b[1] + 0.114 * b[2];
        la.partial_cmp(&lb).unwrap_or(std::cmp::Ordering::Equal)
    });
    chosen
}

use serde::{Deserialize, Serialize};

/// Built-in retro palettes, so palette dithering doesn't depend on
/// extracting colors from an image. Feed the output of `builtin_palette`
/// into Palette Quantize / Palette Dither.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PalettePreset {
    BlackWhite,
    GameBoy,
    Cga,
    Pico8,
    Cmyk,
    Grayscale4,
    Sepia,
    Teletext,
}

impl PalettePreset {
    pub const ALL: [PalettePreset; 8] = [
        PalettePreset::BlackWhite,
        PalettePreset::GameBoy,
        PalettePreset::Cga,
        PalettePreset::Pico8,
        PalettePreset::Cmyk,
        PalettePreset::Grayscale4,
        PalettePreset::Sepia,
        PalettePreset::Teletext,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            PalettePreset::BlackWhite => "Black & White",
            PalettePreset::GameBoy => "Game Boy",
            PalettePreset::Cga => "CGA",
            PalettePreset::Pico8 => "PICO-8",
            PalettePreset::Cmyk => "CMYK",
            PalettePreset::Grayscale4 => "Grayscale (4)",
            PalettePreset::Sepia => "Sepia",
            PalettePreset::Teletext => "Teletext",
        }
    }
}

fn hexes(list: &[u32]) -> Vec<[f32; 4]> {
    list.iter()
        .map(|&h| {
            [
                ((h >> 16) & 0xFF) as f32 / 255.0,
                ((h >> 8) & 0xFF) as f32 / 255.0,
                (h & 0xFF) as f32 / 255.0,
                1.0,
            ]
        })
        .collect()
}

/// A ready-made palette (list of RGBA colors).
pub fn builtin_palette(preset: PalettePreset) -> Vec<[f32; 4]> {
    match preset {
        PalettePreset::BlackWhite => hexes(&[0x000000, 0xFFFFFF]),
        PalettePreset::GameBoy => hexes(&[0x0F380F, 0x306230, 0x8BAC0F, 0x9BBC0F]),
        PalettePreset::Cga => hexes(&[0x000000, 0x55FFFF, 0xFF55FF, 0xFFFFFF]),
        PalettePreset::Pico8 => hexes(&[
            0x000000, 0x1D2B53, 0x7E2553, 0x008751, 0xAB5236, 0x5F574F, 0xC2C3C7, 0xFFF1E8, 0xFF004D, 0xFFA300,
            0xFFEC27, 0x00E436, 0x29ADFF, 0x83769C, 0xFF77A8, 0xFFCCAA,
        ]),
        PalettePreset::Cmyk => hexes(&[0x000000, 0x00FFFF, 0xFF00FF, 0xFFFF00, 0xFFFFFF]),
        PalettePreset::Grayscale4 => hexes(&[0x000000, 0x555555, 0xAAAAAA, 0xFFFFFF]),
        PalettePreset::Sepia => hexes(&[0x2B1D0E, 0x7A5230, 0xC0A080, 0xF4ECD8]),
        PalettePreset::Teletext => hexes(&[
            0x000000, 0xFF0000, 0x00FF00, 0xFFFF00, 0x0000FF, 0xFF00FF, 0x00FFFF, 0xFFFFFF,
        ]),
    }
}
