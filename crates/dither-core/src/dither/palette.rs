//! Palette-related operations: extracting a small representative color
//! set from an image (or a region of one), mapping pixels onto an
//! explicit palette with no dithering, and Yliluoma-style arbitrary-
//! palette positional dithering. These are what make the `Palette` wire
//! type (defined in `dither-graph`'s `Value` but previously unused by
//! any node) actually load-bearing.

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
    for px in out.pixels.chunks_exact_mut(4) {
        let target = [px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0];
        let nearest = nearest_color(palette, target);
        px[0] = (nearest[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        px[1] = (nearest[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        px[2] = (nearest[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    }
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
    let (w, h) = (buf.width, buf.height);
    let mut out = buf.clone();

    // Cache candidate lists per unique source color so a flat-colored
    // region (very common -- skies, backgrounds, generator output)
    // doesn't repeat the same greedy search per pixel.
    let mut cache: std::collections::HashMap<[u8; 3], Vec<[f32; 4]>> = std::collections::HashMap::new();

    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = ((y as u32 * w + x as u32) * 4) as usize;
            let key = [buf.pixels[idx], buf.pixels[idx + 1], buf.pixels[idx + 2]];
            let candidates = cache.entry(key).or_insert_with(|| {
                let target = [key[0] as f32 / 255.0, key[1] as f32 / 255.0, key[2] as f32 / 255.0];
                greedy_candidates(palette, target, candidate_count)
            });
            let threshold = matrix[y % n][x % n];
            let pick = ((threshold * candidates.len() as f32) as usize).min(candidates.len() - 1);
            let chosen = candidates[pick];
            out.pixels[idx] = (chosen[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            out.pixels[idx + 1] = (chosen[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            out.pixels[idx + 2] = (chosen[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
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
