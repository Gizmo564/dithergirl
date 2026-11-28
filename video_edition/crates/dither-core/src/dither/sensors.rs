//! "Sensor" nodes: read some measurable quantity out of an image as a
//! plain grayscale value per pixel or per area, plus a small set of
//! "modulation math" functions to reshape that reading before it drives
//! something else (most usefully, an optional per-pixel modulation
//! input on a warp/overlay like Pinch/Bulge, Ripple, or Noise Overlay --
//! see `filters::pinch_bulge`/`filters::ripple`/`glitch::noise_overlay`).
//!
//! Deliberately *not* a new wire type: a sensor's output is a plain
//! grayscale `Image`, exactly like `Grayscale`'s output already is --
//! it flows through the rest of the graph like any other image, so it
//! can be inspected via Pattern Preview / Image Output same as
//! anything else, composited, blurred, thresholded, whatever.
//!
//! `SensorKind` covers seven measurable qualities, not just brightness.
//! `Saturation`/`Hue` are computed locally here (rather than reusing
//! `filters::rgb_to_hsv`, which is private to that file) -- this crate's
//! convention is to tolerate small per-file duplicates of tiny helper
//! math rather than widen an existing function's visibility for a
//! single new caller.

use rayon::prelude::*;
use crate::Buffer;
use serde::{Deserialize, Serialize};

/// Which measurable quantity a `Sensor` node reads from an image.
/// Every kind is normalized to `[0, 1]` regardless of what it measures,
/// so any kind's output can drive a modulation input, `SensorAdjust`,
/// or any other grayscale-consuming node identically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SensorKind {
    /// Perceptual luminance (`0.299r + 0.587g + 0.114b`).
    Brightness,
    /// HSV saturation: `0` = gray, `1` = fully saturated.
    Saturation,
    /// HSV hue, wrapped from `0..360` degrees into `[0, 1]`.
    Hue,
    /// Red channel alone.
    Red,
    /// Green channel alone.
    Green,
    /// Blue channel alone.
    Blue,
    /// Local edge strength: gradient magnitude of luminance between
    /// each pixel and its right/down neighbors, clamped to `[0, 1]`.
    /// High where the image has fine detail or hard edges, low over
    /// flat/smooth regions.
    EdgeContrast,
}

impl SensorKind {
    pub const ALL: [SensorKind; 7] = [
        SensorKind::Brightness,
        SensorKind::Saturation,
        SensorKind::Hue,
        SensorKind::Red,
        SensorKind::Green,
        SensorKind::Blue,
        SensorKind::EdgeContrast,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            SensorKind::Brightness => "Brightness",
            SensorKind::Saturation => "Saturation",
            SensorKind::Hue => "Hue",
            SensorKind::Red => "Red",
            SensorKind::Green => "Green",
            SensorKind::Blue => "Blue",
            SensorKind::EdgeContrast => "Edge Contrast",
        }
    }
}

/// Per-pixel raw reading (before any `area` block-averaging), normalized
/// to `[0, 1]`, directly from a full RGBA `Buffer`.
fn read_raw(buf: &Buffer, kind: SensorKind) -> Vec<f32> {
    let (w, h) = (buf.width as usize, buf.height as usize);
    let mut out = vec![0.0f32; w * h];

    match kind {
        SensorKind::Brightness => {
            for (i, px) in buf.pixels.chunks_exact(4).enumerate() {
                let (r, g, b) = (px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
                out[i] = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0);
            }
        }
        SensorKind::Red => {
            for (i, px) in buf.pixels.chunks_exact(4).enumerate() {
                out[i] = px[0] as f32 / 255.0;
            }
        }
        SensorKind::Green => {
            for (i, px) in buf.pixels.chunks_exact(4).enumerate() {
                out[i] = px[1] as f32 / 255.0;
            }
        }
        SensorKind::Blue => {
            for (i, px) in buf.pixels.chunks_exact(4).enumerate() {
                out[i] = px[2] as f32 / 255.0;
            }
        }
        SensorKind::Saturation => {
            for (i, px) in buf.pixels.chunks_exact(4).enumerate() {
                let (r, g, b) = (px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
                let maxc = r.max(g).max(b);
                let minc = r.min(g).min(b);
                out[i] = if maxc <= 0.0001 { 0.0 } else { ((maxc - minc) / maxc).clamp(0.0, 1.0) };
            }
        }
        SensorKind::Hue => {
            for (i, px) in buf.pixels.chunks_exact(4).enumerate() {
                let (r, g, b) = (px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
                let maxc = r.max(g).max(b);
                let minc = r.min(g).min(b);
                let delta = maxc - minc;
                let hue_deg = if delta <= 0.0001 {
                    0.0
                } else if maxc == r {
                    60.0 * (((g - b) / delta).rem_euclid(6.0))
                } else if maxc == g {
                    60.0 * ((b - r) / delta + 2.0)
                } else {
                    60.0 * ((r - g) / delta + 4.0)
                };
                out[i] = (hue_deg / 360.0).clamp(0.0, 1.0);
            }
        }
        SensorKind::EdgeContrast => {
            let gray: Vec<f32> = buf
                .pixels
                .chunks_exact(4)
                .map(|px| {
                    (0.299 * (px[0] as f32 / 255.0) + 0.587 * (px[1] as f32 / 255.0) + 0.114 * (px[2] as f32 / 255.0))
                        .clamp(0.0, 1.0)
                })
                .collect();
            if w > 0 && h > 0 {
                for y in 0..h {
                    for x in 0..w {
                        let xr = if x + 1 < w { x + 1 } else { x };
                        let xl = if x > 0 { x - 1 } else { x };
                        let yd = if y + 1 < h { y + 1 } else { y };
                        let yu = if y > 0 { y - 1 } else { y };
                        let gx = gray[y * w + xr] - gray[y * w + xl];
                        let gy = gray[yd * w + x] - gray[yu * w + x];
                        out[y * w + x] = (gx * gx + gy * gy).sqrt().clamp(0.0, 1.0);
                    }
                }
            }
        }
    }

    out
}

/// By-pixel (`area <= 1`) or by-area (block-averaged over `area x area`
/// pixels) reading of the given `SensorKind` from a full RGBA `Buffer`.
/// At `area <= 1` this is a plain per-pixel reading (every pixel senses
/// only itself); larger `area` gives a blockier, lower-frequency
/// reading -- the same "coarser but more stable" tradeoff `Mosaic`/
/// `Color Grid` already make for their own block-average sampling.
pub fn sensor_read(buf: &Buffer, kind: SensorKind, area: u32) -> Vec<f32> {
    let raw = read_raw(buf, kind);
    block_average(&raw, buf.width, buf.height, area)
}

fn block_average(data: &[f32], width: u32, height: u32, area: u32) -> Vec<f32> {
    let (w, h) = (width as usize, height as usize);
    if area <= 1 || w == 0 || h == 0 {
        return data.to_vec();
    }
    let area = area as usize;
    let mut out = vec![0.0f32; w * h];
    let mut by = 0;
    while by < h {
        let y1 = (by + area).min(h);
        let mut bx = 0;
        while bx < w {
            let x1 = (bx + area).min(w);
            let mut sum = 0.0f32;
            let mut count = 0.0f32;
            for y in by..y1 {
                for x in bx..x1 {
                    sum += data[y * w + x];
                    count += 1.0;
                }
            }
            let avg = if count > 0.0 { sum / count } else { 0.0 };
            for y in by..y1 {
                for x in bx..x1 {
                    out[y * w + x] = avg;
                }
            }
            bx += area;
        }
        by += area;
    }
    out
}

/// Reshapes a sensor reading (or any grayscale value map) with a small
/// set of "modulation math" operations, applied in a fixed order so
/// combining them is predictable:
///
/// 1. `gain` -- multiplies every value (e.g. `2.0` doubles the
///    reading's effect once it drives something else; `0.5` halves it).
/// 2. `gamma` -- a power curve (`v.powf(gamma)`) applied after gain,
///    same direction convention as the existing Gamma node: `>1`
///    darkens/compresses low values, `<1` brightens/expands them.
/// 3. `smooth_radius` -- a box blur (`(2*radius+1)`-square average, `0`
///    = no smoothing) that softens blocky or noisy readings before
///    they drive anything downstream -- most useful straight after a
///    small-`area` Sensor reading or any per-pixel-noisy source.
/// 4. `invert` -- flips the final result (`1 - v`), applied last so it
///    reads as "flip the whole adjusted curve" rather than interacting
///    with gain/gamma in a confusing order.
///
/// Every step clamps back to `[0, 1]` before the next, so values can't
/// silently drift out of the range everything else in this crate
/// assumes for a grayscale/threshold buffer. Not tied to any one
/// `SensorKind` -- works on any grayscale value map, including a
/// `Grayscale` node's output or another `SensorAdjust`'s output.
/// Mean of each pixel's horizontal window `[x-r, x+r]` clipped to the
/// row (out-of-range samples are skipped, not clamped), via a running
/// sum; rows in parallel.
fn mean_rows(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    if w == 0 || h == 0 {
        return dst;
    }
    dst.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(out_row, row)| {
        let mut sum: f64 = row[..=r.min(w - 1)].iter().map(|&v| v as f64).sum();
        for x in 0..w {
            let lo = x.saturating_sub(r);
            let hi = (x + r).min(w - 1);
            out_row[x] = (sum / (hi - lo + 1) as f64) as f32;
            // Slide: drop x-r, add x+r+1.
            if x >= r {
                sum -= row[x - r] as f64;
            }
            if x + r + 1 < w {
                sum += row[x + r + 1] as f64;
            }
        }
    });
    dst
}

/// Transpose a `w x h` row-major f32 grid into `h x w`.
fn transpose_f32(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    if w == 0 || h == 0 {
        return dst;
    }
    dst.par_chunks_mut(h).enumerate().for_each(|(sx, row)| {
        for (sy, v) in row.iter_mut().enumerate() {
            *v = src[sy * w + sx];
        }
    });
    dst
}

pub fn sensor_adjust(data: &[f32], width: u32, height: u32, gain: f32, gamma: f32, smooth_radius: u32, invert: bool) -> Vec<f32> {
    let mut out: Vec<f32> = data.iter().map(|v| (v * gain).clamp(0.0, 1.0)).collect();

    if gamma != 1.0 {
        for v in out.iter_mut() {
            *v = v.max(0.0).powf(gamma).clamp(0.0, 1.0);
        }
    }

    if smooth_radius > 0 {
        let (w, h) = (width as usize, height as usize);
        if w > 0 && h > 0 {
            // Separable sliding-window mean (rows, transpose, rows,
            // transpose back): identical to the old 2D window average
            // that skips out-of-bounds samples, but O(1) per pixel
            // instead of O(radius^2), and parallel.
            let r = smooth_radius as usize;
            let horiz = mean_rows(&out, w, h, r);
            let vert_t = mean_rows(&transpose_f32(&horiz, w, h), h, w, r);
            out = transpose_f32(&vert_t, h, w).into_iter().map(|v| v.clamp(0.0, 1.0)).collect();
        }
    }

    if invert {
        for v in out.iter_mut() {
            *v = (1.0 - *v).clamp(0.0, 1.0);
        }
    }

    out
}

/// Which spatial pattern a `field_generate` call lays down. These are
/// *source* modulation fields -- they read nothing from an image, they
/// just produce a `[0, 1]` value that varies with pixel *location*, so
/// they can drive a parameter differently across the frame (a gradient
/// of blur, a radial threshold falloff, etc.). This is the "location-
/// based modulation" the Sensor path alone couldn't give you, since a
/// Sensor's field is dictated by the image content, not chosen freely.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FieldKind {
    /// A linear ramp across the frame along `angle` degrees (0 = ramps
    /// left->right, 90 = top->bottom). `phase` shifts it, `scale` sets
    /// how many full 0..1 sweeps span the frame (a triangle wave when
    /// `scale > 1`, so it stays in range and tiles).
    Linear,
    /// 0 at the center `(cx, cy)` rising to 1 at `radius` (as a fraction
    /// of the half-diagonal), clamped to 1 beyond. `scale` repeats the
    /// 0..1 ramp as concentric rings when `> 1`.
    Radial,
    /// Angular sweep around `(cx, cy)`: the polar angle wrapped into
    /// `[0, 1]`, i.e. a "conical"/pinwheel field. `scale` multiplies the
    /// number of wedges.
    Angular,
}

impl FieldKind {
    pub const ALL: [FieldKind; 3] = [FieldKind::Linear, FieldKind::Radial, FieldKind::Angular];

    pub fn label(&self) -> &'static str {
        match self {
            FieldKind::Linear => "Linear",
            FieldKind::Radial => "Radial",
            FieldKind::Angular => "Angular",
        }
    }
}

/// Generate a location-based modulation field of `width x height`,
/// every entry in `[0, 1]`. `cx`/`cy` (each `0..1`, only used by
/// Radial/Angular) place the center; `angle_deg` orients Linear/Angular;
/// `phase` (`0..1`) shifts the pattern; `scale` (`>= 1` sensible)
/// repeats it. Cheap, fully deterministic, no image input.
pub fn field_generate(width: u32, height: u32, kind: FieldKind, cx: f32, cy: f32, angle_deg: f32, phase: f32, scale: f32) -> Vec<f32> {
    let (w, h) = (width.max(1) as usize, height.max(1) as usize);
    let mut out = vec![0.0f32; w * h];
    let scale = scale.max(0.0001);
    let ang = angle_deg.to_radians();
    let (sa, ca) = (ang.sin(), ang.cos());
    // Normalize so a Linear ramp spans exactly one 0..1 sweep across the
    // frame's projection onto the angle direction before `scale`/`phase`.
    let diag = ((w * w + h * h) as f32).sqrt().max(1.0);
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, slot) in row.iter_mut().enumerate() {
            // Pixel center in [0,1] space.
            let u = (x as f32 + 0.5) / w as f32;
            let v = (y as f32 + 0.5) / h as f32;
            let raw = match kind {
                FieldKind::Linear => {
                    // Projection of (u,v) onto the unit angle direction.
                    let p = u * ca + v * sa;
                    triangle01((p * scale + phase).rem_euclid(1.0))
                }
                FieldKind::Radial => {
                    let dx = (x as f32 + 0.5) - cx * w as f32;
                    let dy = (y as f32 + 0.5) - cy * h as f32;
                    let dist = (dx * dx + dy * dy).sqrt() / (0.5 * diag);
                    triangle01((dist * scale + phase).rem_euclid(1.0))
                }
                FieldKind::Angular => {
                    let dx = (x as f32 + 0.5) - cx * w as f32;
                    let dy = (y as f32 + 0.5) - cy * h as f32;
                    let a = (dy.atan2(dx) - ang).rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU;
                    triangle01((a * scale + phase).rem_euclid(1.0))
                }
            };
            *slot = raw.clamp(0.0, 1.0);
        }
    });
    out
}

/// Maps `t` in `[0,1]` to a symmetric 0->1->0 triangle so repeated
/// fields tile seamlessly (no hard 1->0 cliff at each period boundary).
fn triangle01(t: f32) -> f32 {
    let t = t.rem_euclid(1.0);
    if t < 0.5 {
        t * 2.0
    } else {
        (1.0 - t) * 2.0
    }
}

/// The binary operations `mod_math` supports on two modulation fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Min,
    Max,
    Average,
    Difference,
}

impl ModOp {
    pub const ALL: [ModOp; 8] = [
        ModOp::Add,
        ModOp::Subtract,
        ModOp::Multiply,
        ModOp::Divide,
        ModOp::Min,
        ModOp::Max,
        ModOp::Average,
        ModOp::Difference,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            ModOp::Add => "Add",
            ModOp::Subtract => "Subtract",
            ModOp::Multiply => "Multiply",
            ModOp::Divide => "Divide",
            ModOp::Min => "Min",
            ModOp::Max => "Max",
            ModOp::Average => "Average",
            ModOp::Difference => "Difference",
        }
    }

    fn apply(&self, a: f32, b: f32) -> f32 {
        let v = match self {
            ModOp::Add => a + b,
            ModOp::Subtract => a - b,
            ModOp::Multiply => a * b,
            ModOp::Divide => {
                if b.abs() < 1e-6 {
                    a
                } else {
                    a / b
                }
            }
            ModOp::Min => a.min(b),
            ModOp::Max => a.max(b),
            ModOp::Average => 0.5 * (a + b),
            ModOp::Difference => (a - b).abs(),
        };
        v.clamp(0.0, 1.0)
    }
}

/// Nearest-sample a `sw x sh` field at normalized `(u, v)` in `[0,1)`.
fn sample_nearest(src: &[f32], sw: u32, sh: u32, u: f32, v: f32) -> f32 {
    if src.is_empty() || sw == 0 || sh == 0 {
        return 0.0;
    }
    let sx = ((u * sw as f32) as u32).min(sw - 1);
    let sy = ((v * sh as f32) as u32).min(sh - 1);
    src[sy as usize * sw as usize + sx as usize]
}

/// Combine two modulation fields with `op`, producing a field at
/// `out_w x out_h`. The two inputs may be any size (including `1x1` for
/// a constant): each is nearest-sampled onto the output grid before the
/// op, so a small hand-built field and a full-resolution sensor reading
/// can be combined without the caller pre-matching their sizes. `mix`
/// (`0..1`) finally blends the op's result back toward input `a`, so the
/// node can dial the effect in gradually (`1.0` = full result). Every
/// entry is clamped to `[0, 1]`.
pub fn mod_math(a: &[f32], aw: u32, ah: u32, b: &[f32], bw: u32, bh: u32, out_w: u32, out_h: u32, op: ModOp, mix: f32) -> Vec<f32> {
    let (w, h) = (out_w.max(1) as usize, out_h.max(1) as usize);
    let mut out = vec![0.0f32; w * h];
    let mix = mix.clamp(0.0, 1.0);
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, slot) in row.iter_mut().enumerate() {
            let u = (x as f32 + 0.5) / w as f32;
            let v = (y as f32 + 0.5) / h as f32;
            let av = sample_nearest(a, aw, ah, u, v);
            let bv = sample_nearest(b, bw, bh, u, v);
            let r = op.apply(av, bv);
            *slot = (av * (1.0 - mix) + r * mix).clamp(0.0, 1.0);
        }
    });
    out
}

/// Evaluate a piecewise-linear keyframe curve at position `t` in
/// `[0, 1]`. Each control point is `(t, v)` with both in `[0, 1]`;
/// `t` is "how far through the video" and `v` is the value the curve
/// outputs there. Points need not be pre-sorted. Before the first / after
/// the last point the value clamps to that endpoint. This is what the
/// Curve node uses to turn a shape you draw into a per-frame modulation
/// value (see the `dither-app` Curve node + its time injection).
pub fn curve_eval(points: &[(f32, f32)], t: f32) -> f32 {
    if points.is_empty() {
        return 0.5;
    }
    let mut pts: Vec<(f32, f32)> = points.to_vec();
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let t = t.clamp(0.0, 1.0);
    if t <= pts[0].0 {
        return pts[0].1.clamp(0.0, 1.0);
    }
    let last = pts.len() - 1;
    if t >= pts[last].0 {
        return pts[last].1.clamp(0.0, 1.0);
    }
    for w in pts.windows(2) {
        let (t0, v0) = w[0];
        let (t1, v1) = w[1];
        if t >= t0 && t <= t1 {
            let span = (t1 - t0).max(1e-6);
            let f = (t - t0) / span;
            return (v0 + (v1 - v0) * f).clamp(0.0, 1.0);
        }
    }
    pts[last].1.clamp(0.0, 1.0)
}
