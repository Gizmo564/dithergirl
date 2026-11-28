//! Time-based / analog-video effects: time displacement (slit-scan) and
//! a VHS tape emulation.

use crate::buffer::Buffer;
use crate::dither::signals::hash01;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlitMode {
    /// Top rows are now, lower rows are older.
    Down,
    /// Bottom rows are now, upper rows are older.
    Up,
    /// Left columns now, right older.
    Right,
    /// Right columns now, left older.
    Left,
    /// Centre now, edges older.
    Outward,
    /// Edges now, centre older.
    Inward,
    /// Brightness of the `map` input picks the delay (bright = older).
    Map,
    /// Random blocks of delay (time-shattered).
    Blocks,
}

impl SlitMode {
    pub const ALL: [SlitMode; 8] = [
        SlitMode::Down,
        SlitMode::Up,
        SlitMode::Right,
        SlitMode::Left,
        SlitMode::Outward,
        SlitMode::Inward,
        SlitMode::Map,
        SlitMode::Blocks,
    ];
    pub fn label(&self) -> &'static str {
        match self {
            SlitMode::Down => "Rows: top = now",
            SlitMode::Up => "Rows: bottom = now",
            SlitMode::Right => "Columns: left = now",
            SlitMode::Left => "Columns: right = now",
            SlitMode::Outward => "Radial: centre = now",
            SlitMode::Inward => "Radial: edges = now",
            SlitMode::Map => "From map image",
            SlitMode::Blocks => "Random blocks",
        }
    }
}

/// Time displacement: each pixel shows a past frame chosen by `mode`.
/// `frames[0]` is the current frame, `frames[i]` is `i` frames ago (all
/// must be the current frame's size -- callers drop mismatched ones).
/// With `smooth`, neighbouring frames are blended.
pub fn time_displace(frames: &[&Buffer], map: Option<&Buffer>, mode: SlitMode, block: u32, smooth: bool) -> Buffer {
    let cur = frames[0];
    let (w, h) = (cur.width, cur.height);
    let n = frames.len();
    let mut out = Buffer::new(w, h);
    if n == 0 || w == 0 || h == 0 {
        return out;
    }
    let map = map.map(|m| crate::dither::crossmod::fit(m, w, h));
    let last = (n - 1) as f32;
    let block = block.max(2);
    out.pixels.par_chunks_mut(w as usize * 4).enumerate().for_each(|(y, row)| {
        let y = y as u32;
        for x in 0..w {
            let fx = x as f32 / (w.max(2) - 1) as f32;
            let fy = y as f32 / (h.max(2) - 1) as f32;
            let d = match mode {
                SlitMode::Down => fy,
                SlitMode::Up => 1.0 - fy,
                SlitMode::Right => fx,
                SlitMode::Left => 1.0 - fx,
                SlitMode::Outward | SlitMode::Inward => {
                    let dx = fx - 0.5;
                    let dy = fy - 0.5;
                    let r = ((dx * dx + dy * dy).sqrt() / 0.7071).min(1.0);
                    if mode == SlitMode::Outward {
                        r
                    } else {
                        1.0 - r
                    }
                }
                SlitMode::Map => match &map {
                    Some(m) => {
                        let o = ((y * w + x) * 4) as usize;
                        let p = &m.pixels[o..o + 4];
                        (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0
                    }
                    None => fy,
                },
                SlitMode::Blocks => hash01(((y / block) as i64) * 100_003 + (x / block) as i64, 7),
            };
            let pos = d.clamp(0.0, 1.0) * last;
            let i0 = pos.floor() as usize;
            let i1 = (i0 + 1).min(n - 1);
            let t = if smooth { pos - i0 as f32 } else { 0.0 };
            let o = ((y * w + x) * 4) as usize;
            let a = &frames[i0].pixels[o..o + 4];
            let b = &frames[i1].pixels[o..o + 4];
            let ox = (x * 4) as usize;
            for c in 0..4 {
                row[ox + c] = (a[c] as f32 + (b[c] as f32 - a[c] as f32) * t).round() as u8;
            }
        }
    });
    out
}

/// VHS tape look. `bleed` = chroma smear in pixels, `tracking` 0..1 =
/// tracking-error bands + jittery lines + head-switch noise, `noise` 0..1
/// = snow and streaks, `wobble` 0..1 = horizontal line wobble, `fade`
/// 0..1 = washed-out colour and lifted blacks. `frame` animates it.
pub fn vhs(buf: &Buffer, bleed: f32, tracking: f32, noise: f32, wobble: f32, fade: f32, frame: u32, seed: u32) -> Buffer {
    let (w, h) = (buf.width as usize, buf.height as usize);
    let mut out = Buffer::new(buf.width, buf.height);
    if w == 0 || h == 0 {
        return out;
    }
    let fr = frame as f32;
    let scale = (w as f32 / 640.0).max(0.25);
    let band_center = (hash01(frame as i64 / 45, seed) * 1.4 - 0.2) * h as f32;
    let band_half = h as f32 * 0.04 * tracking;
    let head_start = h as f32 * 0.965;
    let bleed_px = (bleed * scale).round().max(0.0) as usize;
    out.pixels.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let yf = y as f32;
        // Horizontal offset for this line.
        let mut off = wobble * scale * (1.5 * (yf * 0.031 + fr * 0.7).sin() + 3.0 * (yf * 0.0047 + fr * 0.23).sin());
        let in_band = (yf - band_center).abs() < band_half;
        if in_band {
            off += (hash01(y as i64 / 2 + frame as i64 * 7919, seed) - 0.5) * 60.0 * scale * tracking;
        }
        if hash01(y as i64 * 31 + frame as i64 * 104_729, seed ^ 0x55) < tracking * 0.015 {
            off += (hash01(y as i64 + frame as i64, seed ^ 0xAA) - 0.5) * 50.0 * scale * tracking;
        }
        let head = yf > head_start;
        if head {
            off += (yf - head_start) / (h as f32 - head_start).max(1.0) * 40.0 * scale * (0.3 + tracking);
        }
        // Shifted source row in YCbCr.
        let src = &buf.pixels[y * w * 4..(y + 1) * w * 4];
        let mut ys = vec![0.0f32; w];
        let mut cb = vec![0.0f32; w + 1];
        let mut cr = vec![0.0f32; w + 1];
        for x in 0..w {
            let sx = (x as f32 - off).clamp(0.0, (w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let t = sx - x0 as f32;
            let mut p = [0.0f32; 3];
            for c in 0..3 {
                p[c] = (src[x0 * 4 + c] as f32 + (src[x1 * 4 + c] as f32 - src[x0 * 4 + c] as f32) * t) / 255.0;
            }
            let yy = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            ys[x] = yy;
            // Prefix sums of chroma.
            cb[x + 1] = cb[x] + (p[2] - yy) * 0.564;
            cr[x + 1] = cr[x] + (p[0] - yy) * 0.713;
        }
        let streak = hash01(y as i64 * 13 + frame as i64 * 7, seed ^ 0x33) < noise * 0.02;
        let streak_x0 = (hash01(y as i64 + frame as i64 * 3, seed) * w as f32) as usize;
        let streak_len = (hash01(y as i64 * 5 + frame as i64, seed) * 120.0 * scale) as usize;
        for x in 0..w {
            // Luma: slight blur plus a little edge ringing.
            let l = ys[x.saturating_sub(1)];
            let r = ys[(x + 1).min(w - 1)];
            let soft = (l + 2.0 * ys[x] + r) * 0.25;
            let ring = ys[x.saturating_sub(3)];
            let mut yy = soft + 0.25 * (soft - ring);
            // Chroma: trailing average over `bleed_px` pixels (smears right).
            let lo = x.saturating_sub(bleed_px);
            let cnt = (x + 1 - lo) as f32;
            let mut ccb = (cb[x + 1] - cb[lo]) / cnt;
            let mut ccr = (cr[x + 1] - cr[lo]) / cnt;
            // Fade: desaturate, lift blacks, soften highlights.
            let sat = 1.0 - fade * 0.6;
            ccb *= sat;
            ccr *= sat;
            yy = yy * (1.0 - fade * 0.18) + fade * 0.07;
            // Noise / snow.
            let nz = hash01((y * w + x) as i64 + frame as i64 * 1_000_003, seed);
            yy += (nz - 0.5) * noise * 0.22;
            if in_band || head {
                yy += (nz - 0.5) * 0.35 * (0.3 + tracking);
            }
            if streak && x >= streak_x0 && x < streak_x0 + streak_len {
                yy += 0.45 * (1.0 - (x - streak_x0) as f32 / streak_len.max(1) as f32);
            }
            let rr = yy + 1.403 * ccr;
            let gg = yy - 0.344 * ccb - 0.714 * ccr;
            let bb = yy + 1.773 * ccb;
            let o = x * 4;
            row[o] = (rr.clamp(0.0, 1.0) * 255.0).round() as u8;
            row[o + 1] = (gg.clamp(0.0, 1.0) * 255.0).round() as u8;
            row[o + 2] = (bb.clamp(0.0, 1.0) * 255.0).round() as u8;
            row[o + 3] = src[o + 3];
        }
    });
    out
}

/// Per-line noise, like an unstable hologram / CRT: the frame is cut into
/// horizontal bands `band` px tall; each band is shifted sideways by a
/// random amount up to `amount` px and dimmed by up to `flicker` (0..1).
/// The randomness changes with `frame`, so it shimmers over time.
pub fn scan_jitter(buf: &Buffer, band: u32, amount: f32, flicker: f32, frame: u32, seed: u32) -> Buffer {
    let (w, h) = (buf.width as usize, buf.height as usize);
    let mut out = Buffer::new(buf.width, buf.height);
    if w == 0 || h == 0 {
        return out;
    }
    let band = band.max(1) as usize;
    out.pixels.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let b = (y / band) as i64;
        let f = frame as i64;
        let off = ((hash01(b * 7919 + f * 104_729, seed) - 0.5) * 2.0 * amount).round() as i64;
        let dim = 1.0 - flicker.clamp(0.0, 1.0) * hash01(b * 31 + f * 17, seed ^ 0x5f5f);
        let src = &buf.pixels[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let sx = x as i64 - off;
            let o = x * 4;
            if sx < 0 || sx >= w as i64 {
                row[o..o + 3].copy_from_slice(&[0, 0, 0]);
                row[o + 3] = 255;
                continue;
            }
            let si = sx as usize * 4;
            for c in 0..3 {
                row[o + c] = (src[si + c] as f32 * dim).round() as u8;
            }
            row[o + 3] = src[si + 3];
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(v: u8) -> Buffer {
        let mut b = Buffer::new(16, 8);
        for p in b.pixels.chunks_mut(4) {
            p.copy_from_slice(&[v, v, v, 255]);
        }
        b
    }

    #[test]
    fn time_displace_single_frame_is_identity() {
        let a = solid(90);
        let out = time_displace(&[&a], None, SlitMode::Down, 8, true);
        assert_eq!(out.pixels, a.pixels);
    }

    #[test]
    fn time_displace_rows_reach_the_oldest_frame_at_the_bottom() {
        let now = solid(0);
        let old = solid(200);
        let out = time_displace(&[&now, &old], None, SlitMode::Down, 8, false);
        assert_eq!(out.pixels[0], 0); // top row = now
        let last_row = ((out.height - 1) * out.width * 4) as usize;
        assert_eq!(out.pixels[last_row], 200); // bottom row = oldest
    }

    #[test]
    fn vhs_keeps_size_and_alpha() {
        let a = solid(128);
        let out = vhs(&a, 4.0, 0.5, 0.5, 0.5, 0.3, 7, 1);
        assert_eq!((out.width, out.height), (a.width, a.height));
        assert!(out.pixels.chunks(4).all(|p| p[3] == 255));
    }
}
