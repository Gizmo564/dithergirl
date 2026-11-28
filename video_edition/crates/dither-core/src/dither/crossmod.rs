//! Two-image operations:
//!
//! * **Datamosh** -- block-matching motion estimation plus "P-frame"
//!   reuse: the previous *output* is pushed around by the motion measured
//!   between two *source* frames, the way a video codec does when its
//!   keyframes are removed. Variants (classic, transition, smear, bloom,
//!   motion transfer) all share `motion_vectors` + `mosh_apply`.
//! * **Modulated Mix** -- blend A and B per pixel, the amount driven by a
//!   mask image and/or a Modulation field.
//! * **Signal Mod** -- synth-style A x B operations (ring, AM, FM, ...).
//! * **Transfer** -- move one property of B (colour stats, histogram,
//!   luma, chroma, fine detail) onto A.

use crate::buffer::Buffer;
use crate::dither::filters::par_build;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------

/// Resize `buf` (nearest) to `w x h` if it isn't already that size.
pub fn fit(buf: &Buffer, w: u32, h: u32) -> Buffer {
    if buf.width == w && buf.height == h {
        buf.clone()
    } else {
        crate::resize::upscale_nearest(buf, w, h)
    }
}

#[inline]
fn px(buf: &Buffer, x: u32, y: u32) -> [f32; 4] {
    let o = ((y * buf.width + x) * 4) as usize;
    let p = &buf.pixels[o..o + 4];
    [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0, p[3] as f32 / 255.0]
}

#[inline]
fn px_clamped(buf: &Buffer, x: i32, y: i32) -> [f32; 4] {
    let x = x.clamp(0, buf.width as i32 - 1) as u32;
    let y = y.clamp(0, buf.height as i32 - 1) as u32;
    px(buf, x, y)
}

fn sample_nearest(buf: &Buffer, x: f32, y: f32) -> [f32; 4] {
    px_clamped(buf, x.round() as i32, y.round() as i32)
}

fn sample_bilinear(buf: &Buffer, x: f32, y: f32) -> [f32; 4] {
    let x0 = x.floor();
    let y0 = y.floor();
    let fx = x - x0;
    let fy = y - y0;
    let (x0, y0) = (x0 as i32, y0 as i32);
    let a = px_clamped(buf, x0, y0);
    let b = px_clamped(buf, x0 + 1, y0);
    let c = px_clamped(buf, x0, y0 + 1);
    let d = px_clamped(buf, x0 + 1, y0 + 1);
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        let top = a[i] + (b[i] - a[i]) * fx;
        let bot = c[i] + (d[i] - c[i]) * fx;
        out[i] = top + (bot - top) * fy;
    }
    out
}

#[inline]
fn luma(p: [f32; 4]) -> f32 {
    0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
}

fn luma_plane(buf: &Buffer) -> Vec<f32> {
    buf.pixels
        .par_chunks(4)
        .map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32)
        .collect()
}

/// Sample a modulation map proportionally at image-space (x, y); 1.0 when
/// absent.
pub(crate) fn sample_mod(m: Option<(&[f32], u32, u32)>, x: u32, y: u32, w: u32, h: u32) -> f32 {
    match m {
        Some((map, mw, mh)) if mw > 0 && mh > 0 && w > 0 && h > 0 && !map.is_empty() => {
            let mx = ((x as u64 * mw as u64 / w as u64) as u32).min(mw - 1);
            let my = ((y as u64 * mh as u64 / h as u64) as u32).min(mh - 1);
            map[(my * mw + mx) as usize]
        }
        _ => 1.0,
    }
}

fn to_ycc(p: [f32; 4]) -> [f32; 3] {
    let y = luma(p);
    [y, (p[2] - y) * 0.564 + 0.5, (p[0] - y) * 0.713 + 0.5]
}

fn from_ycc(c: [f32; 3], alpha: f32) -> [f32; 4] {
    let (y, cb, cr) = (c[0], c[1] - 0.5, c[2] - 0.5);
    [y + 1.403 * cr, y - 0.344 * cb - 0.714 * cr, y + 1.773 * cb, alpha]
}

// ---------------------------------------------------------------------
// Datamosh
// ---------------------------------------------------------------------

/// Which datamosh node this is. They share one engine node; the variant
/// decides which inputs are used and how state evolves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoshVariant {
    /// Motion from the input itself, pushed onto the held frame. Blocky,
    /// codec-like.
    Classic,
    /// Starts from a chosen keyframe image (second input), then moves it
    /// with the input's motion -- "clip A melts into clip B".
    Transition,
    /// Smooth (interpolated) vectors and bilinear sampling: liquid smear
    /// instead of blocks.
    Smear,
    /// Captures the first motion after the start frame and keeps
    /// re-applying it every frame, so the image swells/streams forever.
    Bloom,
    /// Motion measured on a separate "motion" input, applied to the main
    /// input's held frame.
    Transfer,
}

impl MoshVariant {
    pub fn label(&self) -> &'static str {
        match self {
            MoshVariant::Classic => "Datamosh",
            MoshVariant::Transition => "Datamosh Transition",
            MoshVariant::Smear => "Motion Smear",
            MoshVariant::Bloom => "Datamosh Bloom",
            MoshVariant::Transfer => "Motion Transfer",
        }
    }
}

/// Per-block motion vectors. `vecs[i]` is the offset (in pixels) from a
/// block in the current frame to where its content was in the previous
/// frame.
#[derive(Clone, Debug)]
pub struct MotionField {
    pub bw: u32,
    pub bh: u32,
    pub block: u32,
    pub vecs: Vec<[f32; 2]>,
}

impl MotionField {
    fn at_block(&self, x: u32, y: u32) -> [f32; 2] {
        let bx = (x / self.block).min(self.bw - 1);
        let by = (y / self.block).min(self.bh - 1);
        self.vecs[(by * self.bw + bx) as usize]
    }

    fn get(&self, bx: i32, by: i32) -> [f32; 2] {
        let bx = bx.clamp(0, self.bw as i32 - 1) as u32;
        let by = by.clamp(0, self.bh as i32 - 1) as u32;
        self.vecs[(by * self.bw + bx) as usize]
    }

    /// Bilinear interpolation between block centres.
    fn at_smooth(&self, x: u32, y: u32) -> [f32; 2] {
        let fx = (x as f32 + 0.5) / self.block as f32 - 0.5;
        let fy = (y as f32 + 0.5) / self.block as f32 - 0.5;
        let x0 = fx.floor();
        let y0 = fy.floor();
        let tx = fx - x0;
        let ty = fy - y0;
        let (x0, y0) = (x0 as i32, y0 as i32);
        let a = self.get(x0, y0);
        let b = self.get(x0 + 1, y0);
        let c = self.get(x0, y0 + 1);
        let d = self.get(x0 + 1, y0 + 1);
        let mut out = [0.0f32; 2];
        for i in 0..2 {
            let top = a[i] + (b[i] - a[i]) * tx;
            let bot = c[i] + (d[i] - c[i]) * tx;
            out[i] = top + (bot - top) * ty;
        }
        out
    }
}

/// Luma plane box-averaged down by `f` (f >= 1): (data, width, height).
fn luma_reduced(buf: &Buffer, f: u32) -> (Vec<f32>, u32, u32) {
    if f <= 1 {
        return (luma_plane(buf), buf.width, buf.height);
    }
    let (w, h) = (buf.width, buf.height);
    let rw = (w / f).max(1);
    let rh = (h / f).max(1);
    let data: Vec<f32> = (0..rw * rh)
        .into_par_iter()
        .map(|i| {
            let (rx, ry) = (i % rw, i / rw);
            let mut s = 0.0f32;
            let mut n = 0u32;
            for y in ry * f..((ry + 1) * f).min(h) {
                for x in rx * f..((rx + 1) * f).min(w) {
                    let o = ((y * w + x) * 4) as usize;
                    let p = &buf.pixels[o..o + 3];
                    s += 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
                    n += 1;
                }
            }
            s / n.max(1) as f32
        })
        .collect();
    (data, rw, rh)
}

/// Block-matching motion estimation (logarithmic search, mean absolute
/// luma difference, slight bias toward zero motion to keep static areas
/// still). `prev` and `cur` must be the same size. Large frames are
/// searched at half / quarter resolution (vectors scaled back up), which
/// keeps HD/4K moshing fast.
pub fn motion_vectors(prev: &Buffer, cur: &Buffer, block: u32, search: u32) -> MotionField {
    motion_vectors_with(prev, cur, block, search, &|_, _, _, _, _, _, _| None)
}

/// GPU hook for the block search: (prev luma, cur luma, width, height,
/// block, search, sample step) -> one vector per block, or `None` to use
/// the CPU.
pub type MotionSearchFn<'a> = &'a dyn Fn(&[f32], &[f32], u32, u32, u32, i32, u32) -> Option<Vec<[f32; 2]>>;

/// `motion_vectors` with an optional accelerated block search.
pub fn motion_vectors_with(prev: &Buffer, cur: &Buffer, block: u32, search: u32, accel: MotionSearchFn) -> MotionField {
    let (w, h) = (cur.width, cur.height);
    let block = block.clamp(2, 128);
    if w == 0 || h == 0 || prev.width != w || prev.height != h {
        let bw = ((w + block - 1) / block).max(1);
        let bh = ((h + block - 1) / block).max(1);
        return MotionField { bw, bh, block, vecs: vec![[0.0, 0.0]; (bw * bh) as usize] };
    }
    let px_count = w as u64 * h as u64;
    let f: u32 = if px_count > 6_000_000 {
        4
    } else if px_count > 1_200_000 {
        2
    } else {
        1
    };
    let (lp, rw, rh) = luma_reduced(prev, f);
    let (lc, _, _) = luma_reduced(cur, f);
    let rblock = (block / f).max(2);
    let search = ((search.min(128) + f - 1) / f) as i32;
    let bw = ((rw + rblock - 1) / rblock).max(1);
    let bh = ((rh + rblock - 1) / rblock).max(1);
    // Sample at most ~8x8 points per block so big blocks stay cheap.
    let step = (rblock / 8).max(1);
    let (w, h) = (rw, rh);
    if let Some(v) = accel(&lp, &lc, w, h, rblock, search, step) {
        if v.len() == (bw * bh) as usize {
            let fs = f as f32;
            return MotionField { bw, bh, block: rblock * f, vecs: v.into_iter().map(|[x, y]| [x * fs, y * fs]).collect() };
        }
    }
    let vecs: Vec<[f32; 2]> = (0..bw * bh)
        .into_par_iter()
        .map(|bi| {
            let bx = (bi % bw) * rblock;
            let by = (bi / bw) * rblock;
            let x1 = (bx + rblock).min(w);
            let y1 = (by + rblock).min(h);
            let sad = |dx: i32, dy: i32| -> f32 {
                let mut s = 0.0f32;
                let mut n = 0u32;
                let mut y = by;
                while y < y1 {
                    let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as u32;
                    let mut x = bx;
                    while x < x1 {
                        let sx = (x as i32 + dx).clamp(0, w as i32 - 1) as u32;
                        s += (lc[(y * w + x) as usize] - lp[(sy * w + sx) as usize]).abs();
                        n += 1;
                        x += step;
                    }
                    y += step;
                }
                s / n.max(1) as f32
            };
            let mut best = (0i32, 0i32);
            let mut best_cost = sad(0, 0);
            if best_cost < 0.75 || search == 0 {
                return [0.0, 0.0];
            }
            // Step search: at each step size keep moving to the best
            // neighbour until none improves, then halve the step. (One
            // move per step size got stuck a pixel or two off.)
            let mut st = ((search + 1) / 2).max(1);
            loop {
                let mut moves = 0;
                loop {
                    let (cx, cy) = best;
                    for (ox, oy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                        let dx = (cx + ox * st).clamp(-search, search);
                        let dy = (cy + oy * st).clamp(-search, search);
                        if (dx, dy) == best {
                            continue;
                        }
                        let c = sad(dx, dy) + 0.03 * (dx.abs() + dy.abs()) as f32;
                        if c < best_cost {
                            best_cost = c;
                            best = (dx, dy);
                        }
                    }
                    moves += 1;
                    if best == (cx, cy) || moves >= 2 * search as usize + 2 {
                        break;
                    }
                }
                if st <= 1 {
                    break;
                }
                st = (st + 1) / 2;
            }
            [(best.0 * f as i32) as f32, (best.1 * f as i32) as f32]
        })
        .collect();
    MotionField { bw, bh, block: rblock * f, vecs }
}

/// Datamosh knobs shared by every variant.
#[derive(Clone, Copy, Debug)]
pub struct MoshParams {
    /// Multiplies every vector (>1 exaggerates the motion each frame).
    pub amplify: f32,
    /// 0 = pure motion (classic mosh); 1 = add back the full codec
    /// residual, which mostly reconstructs the real frame.
    pub residual: f32,
    /// Per-frame blend toward the real current frame (slow healing).
    pub heal: f32,
    /// Interpolated vectors + bilinear sampling instead of blocks.
    pub smooth: bool,
}

/// One "P-frame": move `held` (last output) by `field`, optionally add
/// the codec residual (`src_cur - motion-compensated src_prev`) and heal
/// toward `cur`. All buffers must already be `cur`'s size.
pub fn mosh_apply(held: &Buffer, cur: &Buffer, field: &MotionField, src_prev: &Buffer, src_cur: &Buffer, p: &MoshParams) -> Buffer {
    let (w, h) = (cur.width, cur.height);
    par_build(w, h, |x, y| {
        let v = if p.smooth { field.at_smooth(x, y) } else { field.at_block(x, y) };
        let sx = x as f32 + v[0] * p.amplify;
        let sy = y as f32 + v[1] * p.amplify;
        let mut out = if p.smooth { sample_bilinear(held, sx, sy) } else { sample_nearest(held, sx, sy) };
        if p.residual > 0.0 {
            let a = px(src_cur, x, y);
            let (rx, ry) = (x as f32 + v[0], y as f32 + v[1]);
            let b = if p.smooth { sample_bilinear(src_prev, rx, ry) } else { sample_nearest(src_prev, rx, ry) };
            for i in 0..3 {
                out[i] += p.residual * (a[i] - b[i]);
            }
        }
        let c = px(cur, x, y);
        if p.heal > 0.0 {
            for i in 0..3 {
                out[i] += (c[i] - out[i]) * p.heal;
            }
        }
        out[3] = c[3];
        out
    })
}

// ---------------------------------------------------------------------
// Modulated Mix
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MixMode {
    Normal,
    Add,
    Subtract,
    Multiply,
    Screen,
    Overlay,
    SoftLight,
    HardLight,
    Difference,
    Lighten,
    Darken,
    ColorDodge,
    ColorBurn,
}

impl MixMode {
    pub const ALL: [MixMode; 13] = [
        MixMode::Normal,
        MixMode::Add,
        MixMode::Subtract,
        MixMode::Multiply,
        MixMode::Screen,
        MixMode::Overlay,
        MixMode::SoftLight,
        MixMode::HardLight,
        MixMode::Difference,
        MixMode::Lighten,
        MixMode::Darken,
        MixMode::ColorDodge,
        MixMode::ColorBurn,
    ];
    pub fn label(&self) -> &'static str {
        match self {
            MixMode::Normal => "Normal",
            MixMode::Add => "Add",
            MixMode::Subtract => "Subtract",
            MixMode::Multiply => "Multiply",
            MixMode::Screen => "Screen",
            MixMode::Overlay => "Overlay",
            MixMode::SoftLight => "Soft Light",
            MixMode::HardLight => "Hard Light",
            MixMode::Difference => "Difference",
            MixMode::Lighten => "Lighten",
            MixMode::Darken => "Darken",
            MixMode::ColorDodge => "Color Dodge",
            MixMode::ColorBurn => "Color Burn",
        }
    }
}

fn blend_ch(m: MixMode, a: f32, b: f32) -> f32 {
    match m {
        MixMode::Normal => b,
        MixMode::Add => a + b,
        MixMode::Subtract => a - b,
        MixMode::Multiply => a * b,
        MixMode::Screen => 1.0 - (1.0 - a) * (1.0 - b),
        MixMode::Overlay => {
            if a < 0.5 {
                2.0 * a * b
            } else {
                1.0 - 2.0 * (1.0 - a) * (1.0 - b)
            }
        }
        MixMode::SoftLight => (1.0 - 2.0 * b) * a * a + 2.0 * b * a,
        MixMode::HardLight => {
            if b < 0.5 {
                2.0 * a * b
            } else {
                1.0 - 2.0 * (1.0 - a) * (1.0 - b)
            }
        }
        MixMode::Difference => (a - b).abs(),
        MixMode::Lighten => a.max(b),
        MixMode::Darken => a.min(b),
        MixMode::ColorDodge => {
            if b >= 1.0 {
                1.0
            } else {
                (a / (1.0 - b)).min(1.0)
            }
        }
        MixMode::ColorBurn => {
            if b <= 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - a) / b).min(1.0)
            }
        }
    }
}

/// Blend `b` over `a` with `mode`; the per-pixel amount is
/// `amount * mask_luma * modulation` (each factor 1 when not wired).
pub fn mod_mix(
    a: &Buffer,
    b: &Buffer,
    mask: Option<&Buffer>,
    modulation: Option<(&[f32], u32, u32)>,
    mode: MixMode,
    amount: f32,
    invert: bool,
) -> Buffer {
    let (w, h) = (a.width, a.height);
    let b = fit(b, w, h);
    let mask = mask.map(|m| fit(m, w, h));
    par_build(w, h, |x, y| {
        let pa = px(a, x, y);
        let pb = px(&b, x, y);
        let mut t = match &mask {
            Some(m) => luma(px(m, x, y)),
            None => 1.0,
        };
        if invert {
            t = 1.0 - t;
        }
        let t = (t * amount * sample_mod(modulation, x, y, w, h)).clamp(0.0, 1.0);
        let mut out = pa;
        for i in 0..3 {
            let blended = blend_ch(mode, pa[i], pb[i]);
            out[i] = pa[i] + (blended - pa[i]) * t;
        }
        out
    })
}

// ---------------------------------------------------------------------
// Signal Mod
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SignalOp {
    /// Bipolar multiply: (2a-1)(2b-1) -- like a ring modulator.
    Ring,
    /// Amplitude modulation: B's brightness scales A.
    Am,
    /// Frequency/phase modulation: B's brightness shifts where A is
    /// sampled (wavy, liquid displacement).
    Fm,
    /// Fringes where the two images' brightness differ (moire contours),
    /// alternating between A and B.
    Interference,
    /// Two brightness carriers multiplied -- beat patterns.
    Heterodyne,
    /// Bitwise XOR of the 8-bit channels (harsh digital glitch).
    Xor,
}

impl SignalOp {
    pub const ALL: [SignalOp; 6] = [SignalOp::Ring, SignalOp::Am, SignalOp::Fm, SignalOp::Interference, SignalOp::Heterodyne, SignalOp::Xor];
    pub fn label(&self) -> &'static str {
        match self {
            SignalOp::Ring => "Ring mod",
            SignalOp::Am => "AM (amplitude)",
            SignalOp::Fm => "FM (phase shift)",
            SignalOp::Interference => "Interference",
            SignalOp::Heterodyne => "Heterodyne (beats)",
            SignalOp::Xor => "XOR",
        }
    }
}

/// Synth-style modulation of A by B. `depth` 0..1 is the wet amount
/// (scaled per pixel by `modulation`); `freq` sets the carrier frequency
/// for FM/Interference/Heterodyne; `angle_deg` the FM shift direction.
pub fn signal_mod(
    a: &Buffer,
    b: &Buffer,
    op: SignalOp,
    depth: f32,
    freq: f32,
    angle_deg: f32,
    modulation: Option<(&[f32], u32, u32)>,
) -> Buffer {
    let (w, h) = (a.width, a.height);
    let b = fit(b, w, h);
    let tau = std::f32::consts::TAU;
    let (sin_a, cos_a) = angle_deg.to_radians().sin_cos();
    let fm_scale = 0.1 * w.max(h) as f32;
    par_build(w, h, |x, y| {
        let d = (depth * sample_mod(modulation, x, y, w, h)).clamp(0.0, 1.0);
        let pa = px(a, x, y);
        let pb = px(&b, x, y);
        let lb = luma(pb);
        let mut out = pa;
        match op {
            SignalOp::Ring => {
                for i in 0..3 {
                    let r = ((2.0 * pa[i] - 1.0) * (2.0 * pb[i] - 1.0) + 1.0) * 0.5;
                    out[i] = pa[i] + (r - pa[i]) * d;
                }
            }
            SignalOp::Am => {
                let g = 1.0 - d + d * lb * 2.0;
                for i in 0..3 {
                    out[i] = pa[i] * g;
                }
            }
            SignalOp::Fm => {
                // `depth` here is the shift strength (up to 10% of the
                // frame); always fully wet.
                let off = depth * sample_mod(modulation, x, y, w, h) * fm_scale * (tau * freq.max(0.01) * lb).sin();
                let s = sample_bilinear(a, x as f32 + cos_a * off, y as f32 + sin_a * off);
                out = [s[0], s[1], s[2], pa[3]];
            }
            SignalOp::Interference | SignalOp::Heterodyne => {
                let la = luma(pa);
                let v = if op == SignalOp::Interference {
                    0.5 + 0.5 * (tau * freq * (la - lb)).cos()
                } else {
                    0.5 + 0.5 * (tau * freq * la).cos() * (tau * freq * lb).cos()
                };
                for i in 0..3 {
                    let mixed = pa[i] * v + pb[i] * (1.0 - v);
                    out[i] = pa[i] + (mixed - pa[i]) * d;
                }
            }
            SignalOp::Xor => {
                for i in 0..3 {
                    let av = (pa[i] * 255.0).round() as u8;
                    let bv = (pb[i] * 255.0).round() as u8;
                    let xv = (av ^ bv) as f32 / 255.0;
                    out[i] = pa[i] + (xv - pa[i]) * d;
                }
            }
        }
        out
    })
}

// ---------------------------------------------------------------------
// Transfer
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransferMode {
    /// Match B's average colour and contrast (Reinhard-style, in YCbCr).
    ColorStats,
    /// Match B's per-channel histogram exactly.
    Histogram,
    /// B's brightness with A's colour.
    LumaFromB,
    /// A's brightness with B's colour.
    ColorFromB,
    /// Add B's fine texture (high-pass) onto A.
    DetailFromB,
}

impl TransferMode {
    pub const ALL: [TransferMode; 5] = [
        TransferMode::ColorStats,
        TransferMode::Histogram,
        TransferMode::LumaFromB,
        TransferMode::ColorFromB,
        TransferMode::DetailFromB,
    ];
    pub fn label(&self) -> &'static str {
        match self {
            TransferMode::ColorStats => "Color mood (stats)",
            TransferMode::Histogram => "Histogram match",
            TransferMode::LumaFromB => "Brightness from B",
            TransferMode::ColorFromB => "Color from B",
            TransferMode::DetailFromB => "Detail/texture from B",
        }
    }
}

fn ycc_stats(buf: &Buffer) -> ([f32; 3], [f32; 3]) {
    let n = (buf.pixels.len() / 4).max(1) as f64;
    let (sum, sq) = buf
        .pixels
        .par_chunks(4)
        .map(|p| {
            let c = to_ycc([p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0, 1.0]);
            let s = [c[0] as f64, c[1] as f64, c[2] as f64];
            (s, [s[0] * s[0], s[1] * s[1], s[2] * s[2]])
        })
        .reduce(
            || ([0.0f64; 3], [0.0f64; 3]),
            |(a, b), (c, d)| ([a[0] + c[0], a[1] + c[1], a[2] + c[2]], [b[0] + d[0], b[1] + d[1], b[2] + d[2]]),
        );
    let mut mean = [0.0f32; 3];
    let mut std = [0.0f32; 3];
    for i in 0..3 {
        let m = sum[i] / n;
        mean[i] = m as f32;
        std[i] = ((sq[i] / n - m * m).max(0.0)).sqrt() as f32;
    }
    (mean, std)
}

fn channel_cdfs(buf: &Buffer) -> [[f32; 256]; 3] {
    let mut hist = [[0u64; 256]; 3];
    for p in buf.pixels.chunks_exact(4) {
        for c in 0..3 {
            hist[c][p[c] as usize] += 1;
        }
    }
    let n = (buf.pixels.len() / 4).max(1) as f32;
    let mut cdf = [[0.0f32; 256]; 3];
    for c in 0..3 {
        let mut acc = 0u64;
        for v in 0..256 {
            acc += hist[c][v];
            cdf[c][v] = acc as f32 / n;
        }
    }
    cdf
}

/// Move one property of `b` onto `a`, blended by `amount`. `radius` is
/// the blur radius that separates "detail" for `DetailFromB`.
pub fn transfer(a: &Buffer, b: &Buffer, mode: TransferMode, amount: f32, radius: u32) -> Buffer {
    let (w, h) = (a.width, a.height);
    let amount = amount.clamp(0.0, 2.0);
    match mode {
        TransferMode::ColorStats => {
            let (ma, sa) = ycc_stats(a);
            let (mb, sb) = ycc_stats(b);
            par_build(w, h, |x, y| {
                let pa = px(a, x, y);
                let c = to_ycc(pa);
                let mut t = [0.0f32; 3];
                for i in 0..3 {
                    let scale = if sa[i] > 1e-4 { sb[i] / sa[i] } else { 1.0 };
                    t[i] = (c[i] - ma[i]) * scale + mb[i];
                }
                let o = from_ycc(t, pa[3]);
                let mut out = pa;
                for i in 0..3 {
                    out[i] = pa[i] + (o[i] - pa[i]) * amount;
                }
                out
            })
        }
        TransferMode::Histogram => {
            let ca = channel_cdfs(a);
            let cb = channel_cdfs(b);
            // lut[c][v]: smallest u with cdfB[u] >= cdfA[v].
            let mut lut = [[0u8; 256]; 3];
            for c in 0..3 {
                let mut u = 0usize;
                for v in 0..256 {
                    while u < 255 && cb[c][u] < ca[c][v] {
                        u += 1;
                    }
                    lut[c][v] = u as u8;
                }
            }
            let mut out = a.clone();
            out.pixels.par_chunks_mut(4).for_each(|p| {
                for c in 0..3 {
                    let m = lut[c][p[c] as usize] as f32;
                    let v = p[c] as f32 + (m - p[c] as f32) * amount;
                    p[c] = v.round().clamp(0.0, 255.0) as u8;
                }
            });
            out
        }
        TransferMode::LumaFromB | TransferMode::ColorFromB => {
            let b = fit(b, w, h);
            par_build(w, h, |x, y| {
                let pa = px(a, x, y);
                let ya = to_ycc(pa);
                let yb = to_ycc(px(&b, x, y));
                let t = if mode == TransferMode::LumaFromB { [yb[0], ya[1], ya[2]] } else { [ya[0], yb[1], yb[2]] };
                let o = from_ycc(t, pa[3]);
                let mut out = pa;
                for i in 0..3 {
                    out[i] = pa[i] + (o[i] - pa[i]) * amount;
                }
                out
            })
        }
        TransferMode::DetailFromB => {
            let b = fit(b, w, h);
            let blurred = crate::dither::filters::box_blur(&b, radius.max(1));
            par_build(w, h, |x, y| {
                let pa = px(a, x, y);
                let pb = px(&b, x, y);
                let pl = px(&blurred, x, y);
                let mut out = pa;
                for i in 0..3 {
                    out[i] = pa[i] + (pb[i] - pl[i]) * amount;
                }
                out
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn smooth_texture(w: u32, h: u32, shift_x: i32) -> Buffer {
        let mut b = Buffer::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let xf = x as f32 - shift_x as f32;
                let v = 127.5 + 60.0 * (xf * 0.15).sin() + 60.0 * (y as f32 * 0.11).cos();
                let o = ((y * w + x) * 4) as usize;
                b.pixels[o] = v as u8;
                b.pixels[o + 1] = v as u8;
                b.pixels[o + 2] = v as u8;
                b.pixels[o + 3] = 255;
            }
        }
        b
    }

    #[test]
    fn motion_vectors_find_a_horizontal_shift() {
        let prev = smooth_texture(128, 128, 0);
        let cur = smooth_texture(128, 128, 3);
        let f = motion_vectors(&prev, &cur, 16, 8);
        // Interior blocks: content at x in `cur` came from x-3 in `prev`.
        let mut good = 0;
        let mut total = 0;
        for by in 1..f.bh - 1 {
            for bx in 1..f.bw - 1 {
                total += 1;
                let v = f.vecs[(by * f.bw + bx) as usize];
                if v == [-3.0, 0.0] {
                    good += 1;
                }
            }
        }
        assert!(good * 10 >= total * 8, "only {good}/{total} blocks found the shift");
    }

    #[test]
    fn mosh_with_zero_motion_keeps_held_frame() {
        let a = smooth_texture(64, 64, 0);
        let held = smooth_texture(64, 64, 10);
        let field = motion_vectors(&a, &a, 16, 8);
        let p = MoshParams { amplify: 1.0, residual: 0.0, heal: 0.0, smooth: false };
        let out = mosh_apply(&held, &a, &field, &a, &a, &p);
        assert_eq!(out.pixels, held.pixels);
    }

    #[test]
    fn normal_mix_at_full_amount_is_b() {
        let a = smooth_texture(32, 32, 0);
        let b = smooth_texture(32, 32, 7);
        let out = mod_mix(&a, &b, None, None, MixMode::Normal, 1.0, false);
        assert_eq!(out.pixels, b.pixels);
        let out0 = mod_mix(&a, &b, None, None, MixMode::Normal, 0.0, false);
        assert_eq!(out0.pixels, a.pixels);
    }

    #[test]
    fn histogram_transfer_onto_itself_is_identity() {
        let a = smooth_texture(32, 32, 0);
        let out = transfer(&a, &a, TransferMode::Histogram, 1.0, 4);
        assert_eq!(out.pixels, a.pixels);
    }

    #[test]
    fn xor_of_image_with_itself_is_black_at_full_depth() {
        let a = smooth_texture(16, 16, 0);
        let out = signal_mod(&a, &a, SignalOp::Xor, 1.0, 1.0, 0.0, None);
        assert!(out.pixels.chunks(4).all(|p| p[0] == 0 && p[1] == 0 && p[2] == 0));
    }
}

// ---------------------------------------------------------------------
// Shape masks
// ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaskShape {
    Rectangle,
    Ellipse,
    /// Linear ramp across the frame along `angle`.
    LinearGradient,
    /// Radial ramp from the centre outwards.
    RadialGradient,
}

impl MaskShape {
    pub const ALL: [MaskShape; 4] = [MaskShape::Rectangle, MaskShape::Ellipse, MaskShape::LinearGradient, MaskShape::RadialGradient];
    pub fn label(&self) -> &'static str {
        match self {
            MaskShape::Rectangle => "Rectangle",
            MaskShape::Ellipse => "Ellipse",
            MaskShape::LinearGradient => "Linear gradient",
            MaskShape::RadialGradient => "Radial gradient",
        }
    }
}

/// A white-on-black mask image. `cx, cy, sw, sh` are the shape's centre
/// and size as fractions of the frame, `angle_deg` rotates it, `feather`
/// (fraction of the shape size) softens the edge.
#[allow(clippy::too_many_arguments)]
pub fn shape_mask(
    w: u32,
    h: u32,
    shape: MaskShape,
    cx: f32,
    cy: f32,
    sw: f32,
    sh: f32,
    angle_deg: f32,
    feather: f32,
    invert: bool,
) -> Buffer {
    let (s, c) = angle_deg.to_radians().sin_cos();
    let feather = feather.max(1e-4);
    let smooth = |e0: f32, e1: f32, x: f32| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    par_build(w, h, |x, y| {
        let u = (x as f32 + 0.5) / w.max(1) as f32 - cx;
        let v = (y as f32 + 0.5) / h.max(1) as f32 - cy;
        // Rotate into the shape's frame.
        let ru = u * c + v * s;
        let rv = -u * s + v * c;
        let hw = (sw * 0.5).max(1e-4);
        let hh = (sh * 0.5).max(1e-4);
        let m = match shape {
            MaskShape::Rectangle => {
                let d = ((ru.abs() - hw) / hw).max((rv.abs() - hh) / hh);
                1.0 - smooth(-feather, 0.0, d)
            }
            MaskShape::Ellipse => {
                let d = ((ru / hw).powi(2) + (rv / hh).powi(2)).sqrt() - 1.0;
                1.0 - smooth(-feather, 0.0, d)
            }
            MaskShape::LinearGradient => (0.5 + ru / (2.0 * hw)).clamp(0.0, 1.0),
            MaskShape::RadialGradient => 1.0 - ((ru / hw).powi(2) + (rv / hh).powi(2)).sqrt().clamp(0.0, 1.0),
        };
        let m = if invert { 1.0 - m } else { m };
        [m, m, m, 1.0]
    })
}

/// Rasterize painted brush dabs into a white-on-black mask. Each stroke is
/// `[x, y, radius, erase]` with x/y/radius as fractions of the frame width
/// (y of the height) and `erase` 1.0 for eraser dabs. `softness` 0..1
/// feathers the brush edge.
pub fn paint_mask(w: u32, h: u32, strokes: &[[f32; 4]], softness: f32, invert: bool) -> Buffer {
    let (w, h) = (w.max(1), h.max(1));
    let mut m = vec![0.0f32; (w * h) as usize];
    let soft = softness.clamp(0.0, 1.0);
    for s in strokes {
        let (cx, cy) = (s[0] * w as f32, s[1] * h as f32);
        let r = (s[2] * w as f32).max(0.5);
        let erase = s[3] > 0.5;
        let x0 = (cx - r).floor().max(0.0) as u32;
        let x1 = ((cx + r).ceil() as u32).min(w - 1);
        let y0 = (cy - r).floor().max(0.0) as u32;
        let y1 = ((cy + r).ceil() as u32).min(h - 1);
        if cx + r < 0.0 || cy + r < 0.0 || x0 > x1 || y0 > y1 {
            continue;
        }
        for y in y0..=y1 {
            for x in x0..=x1 {
                let d = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt() / r;
                if d >= 1.0 {
                    continue;
                }
                let inner = 1.0 - soft;
                let a = if d <= inner { 1.0 } else { 1.0 - (d - inner) / (1.0 - inner).max(1e-4) };
                let i = (y * w + x) as usize;
                if erase {
                    m[i] = m[i].min(1.0 - a);
                } else {
                    m[i] = m[i].max(a);
                }
            }
        }
    }
    let mut out = Buffer::new(w, h);
    for (i, p) in out.pixels.chunks_exact_mut(4).enumerate() {
        let v = if invert { 1.0 - m[i] } else { m[i] };
        let b = (v * 255.0).round() as u8;
        p.copy_from_slice(&[b, b, b, 255]);
    }
    out
}
