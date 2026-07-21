//! Helpers backing the graph's Color-producing/consuming nodes (Solid
//! Color, Sample Color, Duotone). Every dithering algorithm elsewhere in
//! this app outputs a grayscale/black-white mask meant to *be* the final
//! pixels; this module's job is strictly re-coloring or extracting color
//! from an already-existing `Buffer`, not dithering itself.

use crate::buffer::Buffer;

/// Maps a grayscale/black-white mask through two colors: `shadow` at
/// luminance `0.0`, `highlight` at luminance `1.0`, linearly
/// interpolated per channel in between. This is what makes "duotone"
/// dithering possible -- the app's usual black/white dither output fed
/// through this node comes out tinted in any two colors instead.
pub fn duotone(gray_mask: &[f32], width: u32, height: u32, shadow: [f32; 4], highlight: [f32; 4]) -> Buffer {
    let mut pixels = vec![0u8; (width * height * 4) as usize];
    for (i, &v) in gray_mask.iter().enumerate() {
        let t = v.clamp(0.0, 1.0);
        let o = i * 4;
        for c in 0..4 {
            let mixed = shadow[c] * (1.0 - t) + highlight[c] * t;
            pixels[o + c] = (mixed.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    Buffer { width, height, pixels }
}

/// Average color of an entire image, as `[r, g, b, a]` in `[0.0, 1.0]`.
pub fn average_color(buf: &Buffer) -> [f32; 4] {
    if buf.pixels.is_empty() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let mut sum = [0f64; 4];
    let count = (buf.pixels.len() / 4) as f64;
    for px in buf.pixels.chunks_exact(4) {
        for (c, sum_c) in sum.iter_mut().enumerate() {
            *sum_c += px[c] as f64;
        }
    }
    [
        (sum[0] / count / 255.0) as f32,
        (sum[1] / count / 255.0) as f32,
        (sum[2] / count / 255.0) as f32,
        (sum[3] / count / 255.0) as f32,
    ]
}

/// Nearest-pixel color sample at normalized coordinates (each `0.0..=1.0`
/// across the image), as `[r, g, b, a]` in `[0.0, 1.0]`.
pub fn sample_color_at(buf: &Buffer, nx: f32, ny: f32) -> [f32; 4] {
    if buf.width == 0 || buf.height == 0 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let x = ((nx.clamp(0.0, 1.0) * (buf.width - 1) as f32).round() as u32).min(buf.width - 1);
    let y = ((ny.clamp(0.0, 1.0) * (buf.height - 1) as f32).round() as u32).min(buf.height - 1);
    let idx = ((y * buf.width + x) * 4) as usize;
    [
        buf.pixels[idx] as f32 / 255.0,
        buf.pixels[idx + 1] as f32 / 255.0,
        buf.pixels[idx + 2] as f32 / 255.0,
        buf.pixels[idx + 3] as f32 / 255.0,
    ]
}

/// Same idea as `sample_color_at`, but averages a `(2*radius+1)`-square
/// block of pixels centered on the sample point instead of reading just
/// the one nearest pixel -- "pixel-chunk color extraction" rather than
/// a single, possibly-unrepresentative pixel (a stray noisy/anti-aliased
/// pixel right at the sample point no longer dominates the result).
/// `radius: 0` is exactly equivalent to `sample_color_at`.
pub fn sample_color_chunk(buf: &Buffer, nx: f32, ny: f32, radius: u32) -> [f32; 4] {
    if buf.width == 0 || buf.height == 0 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    if radius == 0 {
        return sample_color_at(buf, nx, ny);
    }
    let cx = ((nx.clamp(0.0, 1.0) * (buf.width - 1) as f32).round() as i32).min(buf.width as i32 - 1);
    let cy = ((ny.clamp(0.0, 1.0) * (buf.height - 1) as f32).round() as i32).min(buf.height as i32 - 1);
    let r = radius as i32;
    let mut sum = [0f64; 4];
    let mut count = 0f64;
    for y in (cy - r)..=(cy + r) {
        if y < 0 || y >= buf.height as i32 {
            continue;
        }
        for x in (cx - r)..=(cx + r) {
            if x < 0 || x >= buf.width as i32 {
                continue;
            }
            let idx = ((y as u32 * buf.width + x as u32) * 4) as usize;
            for c in 0..4 {
                sum[c] += buf.pixels[idx + c] as f64;
            }
            count += 1.0;
        }
    }
    if count == 0.0 {
        return sample_color_at(buf, nx, ny);
    }
    [
        (sum[0] / count / 255.0) as f32,
        (sum[1] / count / 255.0) as f32,
        (sum[2] / count / 255.0) as f32,
        (sum[3] / count / 255.0) as f32,
    ]
}

/// Samples color at a regular grid of points across the image --
/// `interval` pixels apart, each point's color averaged over a
/// `(2*sample_radius+1)`-square block via `sample_color_chunk` -- then
/// recolors the whole image area by area: every output pixel takes the
/// color sampled from whichever grid cell it falls under. That sampled
/// color is then modulated by the *source* pixel's own luminance
/// (`brightness_mix` controls how much: `0.0` leaves the sampled color
/// untouched, `1.0` multiplies it fully by the source's brightness, so
/// shadows in the original image darken the recolored output and
/// highlights keep the sampled color at full strength), and finally
/// blended back against the original image by `opacity` (`0.0` =
/// original image unchanged, `1.0` = fully replaced by the recolored
/// result). This is what makes a flat "grid of sampled colors" actually
/// track the original picture's shape instead of looking like a plain
/// mosaic -- brightness and opacity are what tie the recoloring back to
/// the source image's own area-by-area shading.
#[allow(clippy::too_many_arguments)]
pub fn color_grid(
    buf: &Buffer,
    interval: u32,
    sample_radius: u32,
    brightness_mix: f32,
    opacity: f32,
    mod_mix: Option<(&[f32], u32, u32)>,
    mod_opacity: Option<(&[f32], u32, u32)>,
) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    if w == 0 || h == 0 {
        return buf.clone();
    }
    let interval = interval.max(1);
    let gray = buf.to_grayscale_f32();

    // Manual ceiling division (not `div_ceil`) -- same MSRV caution
    // `resize.rs` already notes for this codebase.
    let cols = ((w + interval - 1) / interval).max(1);
    let rows = ((h + interval - 1) / interval).max(1);
    let mut cell_colors = vec![[0.0f32; 4]; (cols * rows) as usize];
    for cy in 0..rows {
        for cx in 0..cols {
            let center_x = (cx * interval + interval / 2).min(w - 1);
            let center_y = (cy * interval + interval / 2).min(h - 1);
            let nx = center_x as f32 / (w.max(2) - 1) as f32;
            let ny = center_y as f32 / (h.max(2) - 1) as f32;
            cell_colors[(cy * cols + cx) as usize] = sample_color_chunk(buf, nx, ny, sample_radius);
        }
    }

    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mix = match mod_mix {
                Some((m, mw, mh)) => brightness_mix * grid_sample(m, mw, mh, x, y, w, h),
                None => brightness_mix,
            }
            .clamp(0.0, 1.0);
            let op = match mod_opacity {
                Some((m, mw, mh)) => opacity * grid_sample(m, mw, mh, x, y, w, h),
                None => opacity,
            }
            .clamp(0.0, 1.0);
            let cx = (x / interval).min(cols - 1);
            let cy = (y / interval).min(rows - 1);
            let cell = cell_colors[(cy * cols + cx) as usize];
            let l = gray[(y * w + x) as usize];
            // At mix=1 this is exactly `l`; at mix=0 it's exactly 1.0
            // (no darkening at all).
            let brightness_factor = 1.0 - mix * (1.0 - l);
            let idx = ((y * w + x) * 4) as usize;
            for c in 0..3 {
                let modulated = (cell[c] * brightness_factor).clamp(0.0, 1.0);
                let src = buf.pixels[idx + c] as f32 / 255.0;
                let blended = src * (1.0 - op) + modulated * op;
                out.pixels[idx + c] = (blended.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            out.pixels[idx + 3] = buf.pixels[idx + 3];
        }
    }
    out
}

/// Nearest-sample a `mw x mh` modulation field at pixel `(x, y)` of a
/// `w x h` target (local copy; same mapping as `filters::sample_modulation`).
fn grid_sample(map: &[f32], mw: u32, mh: u32, x: u32, y: u32, w: u32, h: u32) -> f32 {
    if map.is_empty() || mw == 0 || mh == 0 || w == 0 || h == 0 {
        return 1.0;
    }
    let sx = ((x as u64 * mw as u64) / w as u64).min(mw as u64 - 1) as usize;
    let sy = ((y as u64 * mh as u64) / h as u64).min(mh as u64 - 1) as usize;
    map[sy * mw as usize + sx]
}

/// Blends two images per-pixel using a third grayscale "mask" image's
/// luminance as the blend factor (`0.0` = fully `a`, `1.0` = fully
/// `b`) -- the standard "mask" compositing operation: paint through `b`
/// only where the mask is bright, keep `a` where it's dark, with a
/// smooth blend anywhere the mask itself is gray. `invert` flips the
/// mask (`1 - v`) so a mask drawn the "wrong" way round doesn't need to
/// be redrawn. `a` and `b` are assumed already the same size (the
/// caller resamples `b` if needed, same as `Blend` does); the mask is
/// nearest-sampled onto that size independently since it will often
/// come from a different source resolution (a pattern converted to an
/// image, a differently-sized generator, ...).
pub fn mask_blend(a: &Buffer, b: &Buffer, mask: &Buffer, invert: bool) -> Buffer {
    let (w, h) = (a.width, a.height);
    let mut out = Buffer::new(w, h);
    if w == 0 || h == 0 {
        return out;
    }
    let mask_gray = mask.to_grayscale_f32();
    let (mw, mh) = (mask.width.max(1), mask.height.max(1));
    for y in 0..h {
        for x in 0..w {
            let mx = (x * mw / w).min(mw - 1);
            let my = (y * mh / h).min(mh - 1);
            let mut m = mask_gray[(my * mw + mx) as usize];
            if invert {
                m = 1.0 - m;
            }
            let idx = ((y * w + x) * 4) as usize;
            for c in 0..4 {
                let blended = a.pixels[idx + c] as f32 * (1.0 - m) + b.pixels[idx + c] as f32 * m;
                out.pixels[idx + c] = blended.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}
