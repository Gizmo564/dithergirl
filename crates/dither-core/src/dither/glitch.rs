//! Glitch/randomness effects -- these operate on full RGBA `Buffer`s
//! (not just a grayscale luminance signal like most of `dither/`) since
//! they're meant to be chained *before* a dithering node, distorting the
//! source image first rather than the dither pattern itself.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::buffer::Buffer;

/// Classic "RGB split" glitch: shifts each color channel by its own
/// `(dx, dy)` pixel offset, wrapping at the image edges rather than
/// clipping, so the shifted result always fills the frame.
pub fn channel_shift(buf: &Buffer, shift_r: (i32, i32), shift_g: (i32, i32), shift_b: (i32, i32)) -> Buffer {
    let w = buf.width as i32;
    let h = buf.height as i32;
    let mut out = Buffer::new(buf.width, buf.height);

    if w == 0 || h == 0 {
        return out;
    }

    let sample_channel = |dx: i32, dy: i32, x: i32, y: i32, channel: usize| -> u8 {
        let sx = (x - dx).rem_euclid(w);
        let sy = (y - dy).rem_euclid(h);
        let idx = ((sy * w + sx) * 4) as usize;
        buf.pixels[idx + channel]
    };

    for y in 0..h {
        for x in 0..w {
            let o = ((y * w + x) * 4) as usize;
            out.pixels[o] = sample_channel(shift_r.0, shift_r.1, x, y, 0);
            out.pixels[o + 1] = sample_channel(shift_g.0, shift_g.1, x, y, 1);
            out.pixels[o + 2] = sample_channel(shift_b.0, shift_b.1, x, y, 2);
            out.pixels[o + 3] = buf.pixels[o + 3];
        }
    }

    out
}

fn luminance_u8(px: &[u8]) -> f32 {
    (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) / 255.0
}

/// "Pixel sorting" glitch (after Kim Asendorf's well-known technique):
/// within each row (or column, if `vertical`), find contiguous runs of
/// pixels whose luminance falls inside `[threshold_low, threshold_high]`
/// and sort just that run by brightness -- everything outside the
/// threshold band acts as a "wall" the sort can't cross, which is what
/// produces the characteristic streaked/melted look rather than sorting
/// the whole image into a gradient.
pub fn pixel_sort(buf: &Buffer, threshold_low: f32, threshold_high: f32, vertical: bool) -> Buffer {
    let mut out = buf.clone();
    let w = buf.width as usize;
    let h = buf.height as usize;
    let (lo, hi) = (threshold_low.min(threshold_high), threshold_low.max(threshold_high));

    if vertical {
        for x in 0..w {
            let mut y = 0;
            while y < h {
                let idx = (y * w + x) * 4;
                if !(lo..=hi).contains(&luminance_u8(&out.pixels[idx..idx + 4])) {
                    y += 1;
                    continue;
                }
                let start = y;
                while y < h {
                    let idx = (y * w + x) * 4;
                    if !(lo..=hi).contains(&luminance_u8(&out.pixels[idx..idx + 4])) {
                        break;
                    }
                    y += 1;
                }
                sort_run(&mut out.pixels, w, |i| (i * w + x) * 4, start, y);
            }
        }
    } else {
        for row in 0..h {
            let mut x = 0;
            while x < w {
                let idx = (row * w + x) * 4;
                if !(lo..=hi).contains(&luminance_u8(&out.pixels[idx..idx + 4])) {
                    x += 1;
                    continue;
                }
                let start = x;
                while x < w {
                    let idx = (row * w + x) * 4;
                    if !(lo..=hi).contains(&luminance_u8(&out.pixels[idx..idx + 4])) {
                        break;
                    }
                    x += 1;
                }
                sort_run(&mut out.pixels, w, |i| (row * w + i) * 4, start, x);
            }
        }
    }

    out
}

/// Sorts one contiguous run `[start, end)` of pixels by luminance,
/// ascending, where `pixel_index(i)` maps a logical position in the run
/// to a byte offset into `pixels`. Shared by both the horizontal
/// (per-row) and vertical (per-column) passes in `pixel_sort` -- only
/// the indexing closure differs between them.
fn sort_run(pixels: &mut [u8], _w: usize, pixel_index: impl Fn(usize) -> usize, start: usize, end: usize) {
    if end <= start + 1 {
        return;
    }
    let mut run: Vec<[u8; 4]> = (start..end)
        .map(|i| {
            let idx = pixel_index(i);
            [pixels[idx], pixels[idx + 1], pixels[idx + 2], pixels[idx + 3]]
        })
        .collect();
    run.sort_by(|a, b| luminance_u8(a).partial_cmp(&luminance_u8(b)).unwrap());
    for (offset, px) in run.into_iter().enumerate() {
        let idx = pixel_index(start + offset);
        pixels[idx..idx + 4].copy_from_slice(&px);
    }
}

/// Datamosh-style glitch: divides the image into `block_size` blocks and
/// displaces each one by a random `(dx, dy)` up to `max_offset` pixels
/// (wrapping at the edges), independently per block. `seed` makes the
/// result reproducible -- the same seed always produces the same
/// displacement pattern.
pub fn block_displace(buf: &Buffer, block_size: u32, max_offset: u32, seed: u32) -> Buffer {
    let block_size = block_size.max(1);
    let (w, h) = (buf.width, buf.height);
    let mut out = buf.clone();

    if w == 0 || h == 0 {
        return out;
    }

    let mut rng = StdRng::seed_from_u64(seed as u64);
    let blocks_x = w.div_ceil_compat(block_size);
    let blocks_y = h.div_ceil_compat(block_size);
    let range = max_offset as i32;

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let offset_x: i32 = if range > 0 { rng.gen_range(-range..=range) } else { 0 };
            let offset_y: i32 = if range > 0 { rng.gen_range(-range..=range) } else { 0 };
            if offset_x == 0 && offset_y == 0 {
                continue;
            }

            let x0 = bx * block_size;
            let y0 = by * block_size;
            let x1 = (x0 + block_size).min(w);
            let y1 = (y0 + block_size).min(h);

            for y in y0..y1 {
                for x in x0..x1 {
                    let sx = (x as i32 - offset_x).rem_euclid(w as i32) as u32;
                    let sy = (y as i32 - offset_y).rem_euclid(h as i32) as u32;
                    let src_idx = ((sy * w + sx) * 4) as usize;
                    let dst_idx = ((y * w + x) * 4) as usize;
                    let px = [
                        buf.pixels[src_idx],
                        buf.pixels[src_idx + 1],
                        buf.pixels[src_idx + 2],
                        buf.pixels[src_idx + 3],
                    ];
                    out.pixels[dst_idx..dst_idx + 4].copy_from_slice(&px);
                }
            }
        }
    }

    out
}

/// Adds uniform random noise (same random delta applied to R/G/B so the
/// noise reads as luminance grain rather than color speckle) to every
/// pixel. `amount` in `[0, 1]` scales the maximum per-pixel delta;
/// `seed` makes it reproducible.
/// Resamples a `mw x mh` modulation map (e.g. a `Sensor` reading) to a
/// coordinate in a `w x h` target, nearest-sampled so a differently
/// sized modulation source still lines up proportionally. Local copy of
/// the same technique `filters.rs`'s `sample_modulation` and
/// `color::mask_blend` already use -- see those for the "why duplicate
/// instead of share" convention this crate follows for tiny helpers.
fn sample_modulation(map: &[f32], mw: u32, mh: u32, x: u32, y: u32, w: u32, h: u32) -> f32 {
    if mw == 0 || mh == 0 || w == 0 || h == 0 {
        return 1.0;
    }
    let mx = (x * mw / w).min(mw - 1);
    let my = (y * mh / h).min(mh - 1);
    map[(my * mw + mx) as usize]
}

/// Adds per-pixel white noise. `amount` is the base noise strength
/// (`0..1`, scaled to a max +/-255*amount delta per channel).
///
/// `modulation` is an optional `(map, width, height)` grayscale image --
/// e.g. a `Sensor` reading, optionally reshaped by `SensorAdjust` --
/// that per-pixel-multiplies `amount`, so noise can be concentrated
/// where the modulation source reads high (dark areas, edges, a
/// particular hue, etc.) instead of spread uniformly. `None` reproduces
/// the exact old uniform-amount behavior.
pub fn noise_overlay(buf: &Buffer, amount: f32, seed: u32, modulation: Option<(&[f32], u32, u32)>) -> Buffer {
    let amount = amount.clamp(0.0, 1.0);
    let (w, h) = (buf.width, buf.height);
    let mut out = buf.clone();
    let mut rng = StdRng::seed_from_u64(seed as u64);

    for (i, px) in out.pixels.chunks_exact_mut(4).enumerate() {
        let local_amount = match modulation {
            Some((map, mw, mh)) => {
                let x = i as u32 % w.max(1);
                let y = i as u32 / w.max(1);
                (amount * sample_modulation(map, mw, mh, x, y, w, h)).clamp(0.0, 1.0)
            }
            None => amount,
        };
        let delta = (rng.gen::<f32>() - 0.5) * 2.0 * local_amount * 255.0;
        px[0] = (px[0] as f32 + delta).clamp(0.0, 255.0) as u8;
        px[1] = (px[1] as f32 + delta).clamp(0.0, 255.0) as u8;
        px[2] = (px[2] as f32 + delta).clamp(0.0, 255.0) as u8;
    }

    out
}

/// Small local helper so this file doesn't depend on `u32::div_ceil`'s
/// MSRV (same reasoning as `resize.rs`).
trait DivCeilCompat {
    fn div_ceil_compat(self, rhs: Self) -> Self;
}

impl DivCeilCompat for u32 {
    fn div_ceil_compat(self, rhs: Self) -> Self {
        (self + rhs - 1) / rhs
    }
}
