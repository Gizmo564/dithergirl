//! Higher-level creative effects added for the Dither Boy–style feature
//! push: iso-luminance contour lines, angled halftone screens, chromatic
//! aberration, bloom/glow, and channel split/join. All operate on a
//! single RGBA `Buffer` and are wired up as their own nodes.

use crate::dither::filters;
use crate::dither::filters::par_build_u8;
use crate::Buffer;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use super::crossmod::sample_mod;

fn luma(r: f32, g: f32, b: f32) -> f32 {
    (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0)
}

/// RGB (each 0..1) -> HSV (h in 0..1, s in 0..1, v in 0..1).
fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let maxc = r.max(g).max(b);
    let minc = r.min(g).min(b);
    let delta = maxc - minc;
    let v = maxc;
    let s = if maxc <= 1e-6 { 0.0 } else { delta / maxc };
    let h = if delta <= 1e-6 {
        0.0
    } else if maxc == r {
        (((g - b) / delta).rem_euclid(6.0)) / 6.0
    } else if maxc == g {
        ((b - r) / delta + 2.0) / 6.0
    } else {
        ((r - g) / delta + 4.0) / 6.0
    };
    (h.rem_euclid(1.0), s.clamp(0.0, 1.0), v.clamp(0.0, 1.0))
}

/// HSV (all 0..1) -> RGB (each 0..1).
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let h6 = (h.rem_euclid(1.0)) * 6.0;
    let i = h6.floor() as i32;
    let f = h6 - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match i.rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

/// Iso-luminance "contour map": quantize luminance into `bands` levels
/// and draw the boundaries between them as lines. This is the signature
/// look in the Dither Boy reference images (topographic contours of a
/// face/figure). `thickness` widens the lines; `invert` swaps line/fill
/// (white lines on black vs. black lines on white).
pub fn contour_lines(buf: &Buffer, bands: u32, thickness: u32, invert: bool) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    if w == 0 || h == 0 {
        return buf.clone();
    }
    let bands = bands.max(2);
    let gray = buf.to_grayscale_f32();
    let band_of = |l: f32| -> i32 { ((l.clamp(0.0, 1.0) * bands as f32).floor() as i32).min(bands as i32 - 1) };
    let t = thickness.max(1) as i32;
    par_build_u8(w, h, |xu, yu| {
        let (x, y) = (xu as i32, yu as i32);
        let idx = (yu * w + xu) as usize;
        let b0 = band_of(gray[idx]);
        let mut edge = false;
        'scan: for dy in -t..=t {
            for dx in -t..=t {
                let nx = (x + dx).clamp(0, w as i32 - 1) as u32;
                let ny = (y + dy).clamp(0, h as i32 - 1) as u32;
                if band_of(gray[(ny * w + nx) as usize]) != b0 {
                    edge = true;
                    break 'scan;
                }
            }
        }
        let v = if edge ^ invert { 255 } else { 0 };
        [v, v, v, buf.pixels[idx * 4 + 3]]
    })
}

/// The mark each halftone cell is filled with (its size still grows with
/// local darkness). Round is the classic print dot; the others give
/// line-screen, mezzotint-square, diamond, and crosshatch looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HalftoneShape {
    Dot,
    Line,
    Square,
    Diamond,
    Cross,
}

impl HalftoneShape {
    pub const ALL: [HalftoneShape; 5] = [
        HalftoneShape::Dot,
        HalftoneShape::Line,
        HalftoneShape::Square,
        HalftoneShape::Diamond,
        HalftoneShape::Cross,
    ];
    pub fn label(&self) -> &'static str {
        match self {
            HalftoneShape::Dot => "Dot",
            HalftoneShape::Line => "Line",
            HalftoneShape::Square => "Square",
            HalftoneShape::Diamond => "Diamond",
            HalftoneShape::Cross => "Cross",
        }
    }
}

/// Classic angled halftone screen: the image is covered in a rotated
/// grid of marks whose size grows with local darkness. `cell` is the
/// screen spacing (px), `angle_deg` rotates the grid, `shape` picks the
/// mark (dot/line/square/diamond/cross), `invert` swaps ink/paper. Black
/// on white by default (print-like).
pub fn halftone(buf: &Buffer, cell: u32, angle_deg: f32, shape: HalftoneShape, invert: bool) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    if w == 0 || h == 0 {
        return buf.clone();
    }
    let cell = (cell.max(2)) as f32;
    let gray = buf.to_grayscale_f32();
    let ang = angle_deg.to_radians();
    let (ca, sa) = (ang.cos(), ang.sin());
    let max_r = cell * 0.5 * std::f32::consts::SQRT_2;
    par_build_u8(w, h, |x, y| {
        let (fx, fy) = (x as f32, y as f32);
        // Rotate into screen space.
        let rx = fx * ca - fy * sa;
        let ry = fx * sa + fy * ca;
        // Nearest cell center in screen space.
        let cxs = (rx / cell).floor() * cell + cell * 0.5;
        let cys = (ry / cell).floor() * cell + cell * 0.5;
        // Rotate the cell center back to sample the source luminance.
        let sx = (cxs * ca + cys * sa).round().clamp(0.0, (w - 1) as f32) as u32;
        let sy = (-cxs * sa + cys * ca).round().clamp(0.0, (h - 1) as f32) as u32;
        let l = gray[(sy * w + sx) as usize];
        let r = (1.0 - l).sqrt() * max_r;
        let (ox, oy) = (rx - cxs, ry - cys);
        let covered = match shape {
            HalftoneShape::Dot => (ox * ox + oy * oy).sqrt() <= r,
            HalftoneShape::Square => ox.abs().max(oy.abs()) <= r * 0.886,
            HalftoneShape::Diamond => ox.abs() + oy.abs() <= r * 1.128,
            HalftoneShape::Line => oy.abs() <= r * 0.5,
            HalftoneShape::Cross => ox.abs() <= r * 0.4 || oy.abs() <= r * 0.4,
        };
        let v = if covered ^ invert { 0 } else { 255 };
        [v, v, v, buf.pixels[((y * w + x) * 4 + 3) as usize]]
    })
}

/// Radial chromatic aberration: the red channel is sampled shifted
/// outward from center and the blue channel inward (green stays),
/// giving the lens-fringe look that intensifies toward the edges.
/// `amount` is roughly a percent of the radius.
pub fn chromatic_aberration(buf: &Buffer, amount: f32) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    if w == 0 || h == 0 {
        return buf.clone();
    }
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let k = amount * 0.01;
    let sample = |x: f32, y: f32, ch: usize| -> u8 {
        let sx = x.round().clamp(0.0, (w - 1) as f32) as u32;
        let sy = y.round().clamp(0.0, (h - 1) as f32) as u32;
        buf.pixels[((sy * w + sx) * 4) as usize + ch]
    };
    par_build_u8(w, h, |x, y| {
        let dx = x as f32 - cx;
        let dy = y as f32 - cy;
        let o = ((y * w + x) * 4) as usize;
        [
            sample(x as f32 + dx * k, y as f32 + dy * k, 0),
            buf.pixels[o + 1],
            sample(x as f32 - dx * k, y as f32 - dy * k, 2),
            buf.pixels[o + 3],
        ]
    })
}

/// Bloom / glow: the bright parts of the image (above `threshold`) are
/// blurred by `radius` and added back at `intensity`. Sits nicely after
/// a dither so the lit dots bleed light. Screen-blend so it never
/// darkens.
pub fn bloom(buf: &Buffer, threshold: f32, radius: u32, intensity: f32) -> Buffer {
    bloom_with(buf, threshold, radius, intensity, &filters::box_blur)
}

/// `bloom` with a caller-supplied box blur (the GPU path passes its own).
pub fn bloom_with(buf: &Buffer, threshold: f32, radius: u32, intensity: f32, blur: &dyn Fn(&Buffer, u32) -> Buffer) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    if w == 0 || h == 0 {
        return buf.clone();
    }
    // Extract bright regions.
    let mut bright = buf.clone();
    bright.pixels.par_chunks_exact_mut(4).for_each(|px| {
        let l = luma(px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
        let keep = l >= threshold;
        for c in 0..3 {
            if !keep {
                px[c] = 0;
            }
        }
    });
    let glow = blur(&bright, radius.max(1));
    let mut out = buf.clone();
    out.pixels.par_chunks_exact_mut(4).zip(glow.pixels.par_chunks_exact(4)).for_each(|(o, g)| {
        for c in 0..3 {
            let base = o[c] as f32 / 255.0;
            let add = (g[c] as f32 / 255.0) * intensity;
            // Screen blend: 1 - (1-a)(1-b).
            let v = 1.0 - (1.0 - base) * (1.0 - add.clamp(0.0, 1.0));
            o[c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    });
    out
}

/// Which single component `extract_channel` pulls out as a grayscale
/// image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChannelKind {
    Red,
    Green,
    Blue,
    Luma,
    Hue,
    Saturation,
    Value,
}

impl ChannelKind {
    pub const ALL: [ChannelKind; 7] = [
        ChannelKind::Red,
        ChannelKind::Green,
        ChannelKind::Blue,
        ChannelKind::Luma,
        ChannelKind::Hue,
        ChannelKind::Saturation,
        ChannelKind::Value,
    ];
    pub fn label(&self) -> &'static str {
        match self {
            ChannelKind::Red => "Red",
            ChannelKind::Green => "Green",
            ChannelKind::Blue => "Blue",
            ChannelKind::Luma => "Luma",
            ChannelKind::Hue => "Hue",
            ChannelKind::Saturation => "Saturation",
            ChannelKind::Value => "Value",
        }
    }
}

/// Split one component of the image out as a grayscale image (each of
/// R/G/B/Luma/Hue/Saturation/Value). Add several of these to break an
/// image into parts and recombine with `combine_channels`.
pub fn extract_channel(buf: &Buffer, kind: ChannelKind) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    out.pixels.par_chunks_exact_mut(4).zip(buf.pixels.par_chunks_exact(4)).for_each(|(o, p)| {
        let (r, g, b) = (p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0);
        let v = match kind {
            ChannelKind::Red => r,
            ChannelKind::Green => g,
            ChannelKind::Blue => b,
            ChannelKind::Luma => luma(r, g, b),
            ChannelKind::Hue => rgb_to_hsv(r, g, b).0,
            ChannelKind::Saturation => rgb_to_hsv(r, g, b).1,
            ChannelKind::Value => rgb_to_hsv(r, g, b).2,
        };
        let u = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        o[0] = u;
        o[1] = u;
        o[2] = u;
        o[3] = p[3];
    });
    out
}

/// How `combine_channels` interprets its three input images.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JoinMode {
    /// Each input's luma becomes the R / G / B channel.
    Rgb,
    /// Each input's luma becomes the H / S / V channel.
    Hsv,
    /// Hue / Saturation / Lightness.
    Hsl,
    /// Luma / Blue-difference / Red-difference chroma (a, b, c = Y, Cb, Cr).
    YCbCr,
    /// Subtractive Cyan / Magenta / Yellow.
    Cmy,
}

impl JoinMode {
    pub const ALL: [JoinMode; 5] =
        [JoinMode::Rgb, JoinMode::Hsv, JoinMode::Hsl, JoinMode::YCbCr, JoinMode::Cmy];
    pub fn label(&self) -> &'static str {
        match self {
            JoinMode::Rgb => "RGB",
            JoinMode::Hsv => "HSV",
            JoinMode::Hsl => "HSL",
            JoinMode::YCbCr => "YCbCr",
            JoinMode::Cmy => "CMY",
        }
    }
}

/// HSL (all 0..1) -> RGB (each 0..1).
fn hsl_to_rgb(h: f32, s: f32, l: f32) -> (f32, f32, f32) {
    if s <= 1e-6 {
        return (l, l, l);
    }
    let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p = 2.0 * l - q;
    let hue = |mut t: f32| -> f32 {
        t = t.rem_euclid(1.0);
        if t < 1.0 / 6.0 {
            p + (q - p) * 6.0 * t
        } else if t < 0.5 {
            q
        } else if t < 2.0 / 3.0 {
            p + (q - p) * (2.0 / 3.0 - t) * 6.0
        } else {
            p
        }
    };
    (hue(h + 1.0 / 3.0), hue(h), hue(h - 1.0 / 3.0))
}

/// YCbCr (each 0..1, Cb/Cr centered at 0.5) -> RGB (each 0..1).
fn ycbcr_to_rgb(y: f32, cb: f32, cr: f32) -> (f32, f32, f32) {
    let (cb, cr) = (cb - 0.5, cr - 0.5);
    (y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb)
}

/// Combine three grayscale sources (each read as its luma) into one
/// image, interpreting the trio in the chosen color model. Output size is
/// the first input's.
pub fn combine_channels(a: &Buffer, b: &Buffer, c: &Buffer, mode: JoinMode) -> Buffer {
    let (w, h) = (a.width, a.height);
    let sample = |src: &Buffer, x: u32, y: u32| -> f32 {
        if src.width == 0 || src.height == 0 {
            return 0.0;
        }
        let sx = ((x as u64 * src.width as u64) / w.max(1) as u64).min(src.width as u64 - 1) as u32;
        let sy = ((y as u64 * src.height as u64) / h.max(1) as u64).min(src.height as u64 - 1) as u32;
        let p = ((sy * src.width + sx) * 4) as usize;
        luma(
            src.pixels[p] as f32 / 255.0,
            src.pixels[p + 1] as f32 / 255.0,
            src.pixels[p + 2] as f32 / 255.0,
        )
    };
    par_build_u8(w, h, |x, y| {
        let (va, vb, vc) = (sample(a, x, y), sample(b, x, y), sample(c, x, y));
        let (r, g, bl) = match mode {
            JoinMode::Rgb => (va, vb, vc),
            JoinMode::Hsv => hsv_to_rgb(va, vb, vc),
            JoinMode::Hsl => hsl_to_rgb(va, vb, vc),
            JoinMode::YCbCr => ycbcr_to_rgb(va, vb, vc),
            JoinMode::Cmy => (1.0 - va, 1.0 - vb, 1.0 - vc),
        };
        [
            (r.clamp(0.0, 1.0) * 255.0).round() as u8,
            (g.clamp(0.0, 1.0) * 255.0).round() as u8,
            (bl.clamp(0.0, 1.0) * 255.0).round() as u8,
            255,
        ]
    })
}

/// Four-plane CMYK halftone: separates the image into Cyan/Magenta/
/// Yellow/Black, screens each as an angled dot grid at the classic
/// process angles (C 15°, M 75°, Y 0°, K 45°), and recombines
/// subtractively -- the rosette print look. `cell` is the screen
/// spacing.
pub fn cmyk_halftone(buf: &Buffer, cell: u32) -> Buffer {
    cmyk_halftone_ex(buf, cell, 0.0, 0.0, 0)
}

/// `cmyk_halftone` with print misregistration: each plate is shifted by up
/// to `offset` px and its screen angle is off by up to `angle_err` degrees.
pub fn cmyk_halftone_ex(buf: &Buffer, cell: u32, offset: f32, angle_err: f32, seed: u32) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    if w == 0 || h == 0 {
        return buf.clone();
    }
    let cell = (cell.max(2)) as f32;
    // Per-pixel CMYK separation (parallel), stored as one [c, m, y, k]
    // quad per pixel.
    let planes: Vec<[f32; 4]> = buf
        .pixels
        .par_chunks_exact(4)
        .map(|px| {
            let (r, g, b) = (px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
            let kk = 1.0 - r.max(g).max(b);
            let denom = (1.0 - kk).max(1e-4);
            [
                ((1.0 - r - kk) / denom).clamp(0.0, 1.0),
                ((1.0 - g - kk) / denom).clamp(0.0, 1.0),
                ((1.0 - b - kk) / denom).clamp(0.0, 1.0),
                kk.clamp(0.0, 1.0),
            ]
        })
        .collect();
    let max_r = cell * 0.5 * std::f32::consts::SQRT_2;
    // Screen angles C 15°, M 75°, Y 0°, K 45° -- sin/cos hoisted out of
    // the per-pixel loop.
    let rnd = |k: i64| crate::dither::signals::hash01(k, seed) * 2.0 - 1.0;
    let mut screens: [(f32, f32); 4] = [(0.0, 0.0); 4];
    let mut shifts: [(f32, f32); 4] = [(0.0, 0.0); 4];
    for (i, d) in [15.0f32, 75.0, 0.0, 45.0].into_iter().enumerate() {
        let a = (d + rnd(i as i64 * 3) * angle_err).to_radians();
        screens[i] = (a.cos(), a.sin());
        shifts[i] = (rnd(i as i64 * 3 + 1) * offset, rnd(i as i64 * 3 + 2) * offset);
    }
    let ink = |plane: usize, (ca, sa): (f32, f32), x: u32, y: u32| -> bool {
        let (fx, fy) = (x as f32 - shifts[plane].0, y as f32 - shifts[plane].1);
        let rx = fx * ca - fy * sa;
        let ry = fx * sa + fy * ca;
        let cxs = (rx / cell).floor() * cell + cell * 0.5;
        let cys = (ry / cell).floor() * cell + cell * 0.5;
        let sx = (cxs * ca + cys * sa).round().clamp(0.0, (w - 1) as f32) as u32;
        let sy = (-cxs * sa + cys * ca).round().clamp(0.0, (h - 1) as f32) as u32;
        let d = planes[(sy * w + sx) as usize][plane];
        let r = d.sqrt() * max_r;
        let dist = ((rx - cxs).powi(2) + (ry - cys).powi(2)).sqrt();
        dist <= r
    };
    par_build_u8(w, h, |x, y| {
        let ci = ink(0, screens[0], x, y);
        let mi = ink(1, screens[1], x, y);
        let yi = ink(2, screens[2], x, y);
        let ki = ink(3, screens[3], x, y);
        [
            if ci || ki { 0 } else { 255 },
            if mi || ki { 0 } else { 255 },
            if yi || ki { 0 } else { 255 },
            buf.pixels[((y * w + x) * 4 + 3) as usize],
        ]
    })
}

/// A 5x7 bitmap font for the ASCII density ramp (index 0 = lightest).
/// Each row's low 5 bits are the columns (leftmost = bit 4).
const ASCII_FONT: [[u8; 7]; 8] = [
    [0, 0, 0, 0, 0, 0, 0],                                          // ' '
    [0, 0, 0, 0, 0, 0b00100, 0b00100],                              // '.'
    [0, 0b00100, 0, 0, 0b00100, 0, 0],                              // ':'
    [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],            // '+'
    [0, 0b01110, 0b10001, 0b10001, 0b10001, 0b01110, 0],            // 'o'
    [0b00100, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0b00100],// '*'
    [0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010],// '#'
    [0b01110, 0b11111, 0b11011, 0b10101, 0b11011, 0b11111, 0b01110],// '@'
];

/// ASCII / character dithering: divide the image into `cell`-sized cells
/// and stamp a character (from a light->dark ramp) into each based on the
/// cell's average darkness. `invert` swaps ink/paper.
pub fn ascii_dither(buf: &Buffer, cell: u32, invert: bool) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    if w == 0 || h == 0 {
        return buf.clone();
    }
    let gray = buf.to_grayscale_f32();
    let cell = cell.max(4);
    let (bg, fg) = if invert { (0u8, 255u8) } else { (255u8, 0u8) };
    let mut out = Buffer::new(w, h);
    for p in out.pixels.chunks_exact_mut(4) {
        p[0] = bg;
        p[1] = bg;
        p[2] = bg;
        p[3] = 255;
    }
    let (gw, gh) = (5u32, 7u32);
    let mut cy = 0;
    while cy < h {
        let mut cx = 0;
        while cx < w {
            let mut sum = 0.0;
            let mut cnt = 0.0;
            for yy in cy..(cy + cell).min(h) {
                for xx in cx..(cx + cell).min(w) {
                    sum += 1.0 - gray[(yy * w + xx) as usize];
                    cnt += 1.0;
                }
            }
            let dark = if cnt > 0.0 { sum / cnt } else { 0.0 };
            let glyph = &ASCII_FONT[((dark * 8.0) as usize).min(7)];
            for yy in 0..cell {
                for xx in 0..cell {
                    let (px, py) = (cx + xx, cy + yy);
                    if px >= w || py >= h {
                        continue;
                    }
                    let gxp = (xx * gw / cell).min(gw - 1);
                    let gyp = (yy * gh / cell).min(gh - 1);
                    if (glyph[gyp as usize] >> (gw - 1 - gxp)) & 1 == 1 {
                        let o = ((py * w + px) * 4) as usize;
                        out.pixels[o] = fg;
                        out.pixels[o + 1] = fg;
                        out.pixels[o + 2] = fg;
                    }
                }
            }
            cx += cell;
        }
        cy += cell;
    }
    out
}

/// Flow-field / streamline dithering: at points on a grid, draw a short
/// dark stroke oriented ALONG the image's contours (perpendicular to the
/// local luminance gradient), with length growing with local darkness --
/// an engraving / topographic hatching look.
pub fn flow_field(buf: &Buffer, spacing: u32, length: f32, invert: bool) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    if w == 0 || h == 0 {
        return buf.clone();
    }
    let gray = buf.to_grayscale_f32();
    let sp = spacing.max(2);
    let (bg, fg) = if invert { (0u8, 255u8) } else { (255u8, 0u8) };
    let mut out = Buffer::new(w, h);
    for p in out.pixels.chunks_exact_mut(4) {
        p[0] = bg;
        p[1] = bg;
        p[2] = bg;
        p[3] = 255;
    }
    let get = |x: i32, y: i32| -> f32 {
        let xx = x.clamp(0, w as i32 - 1) as u32;
        let yy = y.clamp(0, h as i32 - 1) as u32;
        gray[(yy * w + xx) as usize]
    };
    let mut y = 0u32;
    while y < h {
        let mut x = 0u32;
        while x < w {
            let darkness = 1.0 - gray[(y * w + x) as usize];
            if darkness > 0.05 {
                let gx = get(x as i32 + 1, y as i32) - get(x as i32 - 1, y as i32);
                let gy = get(x as i32, y as i32 + 1) - get(x as i32, y as i32 - 1);
                let (dx, dy) = (-gy, gx);
                let mag = (dx * dx + dy * dy).sqrt().max(1e-4);
                let (ux, uy) = (dx / mag, dy / mag);
                let steps = (darkness * length).max(1.0) as i32;
                for s in -steps..=steps {
                    let px = (x as f32 + ux * s as f32).round() as i32;
                    let py = (y as f32 + uy * s as f32).round() as i32;
                    if px >= 0 && px < w as i32 && py >= 0 && py < h as i32 {
                        let o = ((py as u32 * w + px as u32) * 4) as usize;
                        out.pixels[o] = fg;
                        out.pixels[o + 1] = fg;
                        out.pixels[o + 2] = fg;
                    }
                }
            }
            x += sp;
        }
        y += sp;
    }
    out
}

/// Gradient map: remap luminance through a color ramp (the palette,
/// interpolated). The clean way to get duotone/tritone looks -- feed a
/// Built-in Palette or an extracted one.
pub fn gradient_map(buf: &Buffer, palette: &[[f32; 4]]) -> Buffer {
    if palette.is_empty() {
        return buf.clone();
    }
    let n = palette.len();
    let mut out = buf.clone();
    out.pixels.par_chunks_exact_mut(4).zip(buf.pixels.par_chunks_exact(4)).for_each(|(o, p)| {
        let l = luma(p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0);
        let pos = l * (n as f32 - 1.0);
        let i = pos.floor() as usize;
        let f = pos - i as f32;
        let a = palette[i.min(n - 1)];
        let b = palette[(i + 1).min(n - 1)];
        for c in 0..3 {
            o[c] = ((a[c] * (1.0 - f) + b[c] * f).clamp(0.0, 1.0) * 255.0) as u8;
        }
    });
    out
}

/// JPEG-style glitch. The base look is the original block-compression
/// artifact: each 8x8 block is subdivided into `sub x sub` cells whose
/// pixels are averaged and posterized to `levels` -- blocky and banded,
/// and (as before) it plays nicely when you pull the brightness down
/// first. `quality` 0..1 drives both `sub` and `levels`: low quality is
/// coarser/more banded.
///
/// On top of that base, two OPTIONAL datamosh effects, both off at their
/// defaults so the node behaves exactly like the classic version until
/// you dial them in:
/// - `corruption` (0..1): fraction of blocks that get torn/corrupted.
/// - `block_shift` (px): how far a corrupted block's rows slide sideways
///   (with an occasional R/B channel swap for color tearing).
/// `seed` chooses the random pattern.
pub fn jpeg_glitch(buf: &Buffer, quality: f32, block_shift: u32, corruption: f32, seed: u32) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    if w == 0 || h == 0 {
        return buf.clone();
    }
    let q = quality.clamp(0.0, 1.0);
    let block = 8u32;
    let sub = (1 + (q * 6.0) as u32).clamp(1, 8);
    let levels = (2 + (q * 30.0) as u32).max(2);
    let corruption = corruption.clamp(0.0, 1.0);
    let post = |v: f32| -> u8 {
        let lv = levels as f32;
        (((v / 255.0 * (lv - 1.0)).round() / (lv - 1.0)).clamp(0.0, 1.0) * 255.0) as u8
    };

    // ---- Base pass: the classic block-average + posterize look. ----
    let mut base = Buffer::new(w, h);
    let mut by = 0;
    while by < h {
        let mut bx = 0;
        while bx < w {
            let bw = (bx + block).min(w) - bx;
            let bh = (by + block).min(h) - by;
            for sy in 0..sub {
                for sx in 0..sub {
                    let x0 = bx + sx * bw / sub;
                    let x1 = bx + (sx + 1) * bw / sub;
                    let y0 = by + sy * bh / sub;
                    let y1 = by + (sy + 1) * bh / sub;
                    if x0 >= x1 || y0 >= y1 {
                        continue;
                    }
                    let mut acc = [0f32; 4];
                    let mut cnt = 0.0f32;
                    for yy in y0..y1 {
                        for xx in x0..x1 {
                            let o = ((yy * w + xx) * 4) as usize;
                            for c in 0..4 {
                                acc[c] += buf.pixels[o + c] as f32;
                            }
                            cnt += 1.0;
                        }
                    }
                    let cnt = cnt.max(1.0);
                    for yy in y0..y1 {
                        for xx in x0..x1 {
                            let o = ((yy * w + xx) * 4) as usize;
                            base.pixels[o] = post(acc[0] / cnt);
                            base.pixels[o + 1] = post(acc[1] / cnt);
                            base.pixels[o + 2] = post(acc[2] / cnt);
                            base.pixels[o + 3] = (acc[3] / cnt) as u8;
                        }
                    }
                }
            }
            bx += block;
        }
        by += block;
    }

    // ---- Optional datamosh overlay (skipped entirely at defaults). ----
    if corruption <= 0.0 || block_shift == 0 {
        return base;
    }
    let hash = |x: u32, y: u32| -> u32 {
        let mut n = x
            .wrapping_mul(374761393)
            .wrapping_add(y.wrapping_mul(668265263))
            .wrapping_add(seed.wrapping_mul(69069));
        n = (n ^ (n >> 13)).wrapping_mul(1274126177);
        n ^ (n >> 16)
    };
    let mut out = base.clone();
    let mut by = 0;
    while by < h {
        let mut bx = 0;
        while bx < w {
            let hv = hash(bx / block, by / block);
            if ((hv & 0xffff) as f32 / 65535.0) < corruption {
                let shift = ((hv >> 16) % (2 * block_shift + 1)) as i32 - block_shift as i32;
                let swap = (hv & 0x8) != 0;
                let bw = (bx + block).min(w) - bx;
                let bh = (by + block).min(h) - by;
                for yy in by..by + bh {
                    for xx in bx..bx + bw {
                        let sxx = ((xx as i32 + shift).rem_euclid(w as i32)) as u32;
                        let so = ((yy * w + sxx) * 4) as usize;
                        let o = ((yy * w + xx) * 4) as usize;
                        for c in 0..4 {
                            out.pixels[o + c] = base.pixels[so + c];
                        }
                        if swap {
                            out.pixels.swap(o, o + 2);
                        }
                    }
                }
            }
            bx += block;
        }
        by += block;
    }
    out
}



/// Line-contour ("melting scanlines"): lay down straight lines -- either
/// horizontal or vertical -- then push each line off its straight path by
/// the local luminance, so the lines bend to hug the image's features and
/// read as flowing iso-lines / topographic contours. `spacing` is the
/// gap between lines (px), `thickness` their width (px), `amount` how far
/// brightness displaces them, `vertical` chooses line orientation,
/// `invert` swaps line/paper color. `dot_spacing` (0 = solid lines)
/// breaks each line into dots at that interval ALONG the line -- the
/// dotted-particle contour look from the reference images; brighter areas
/// keep more of their dots so the figure emerges as a denser field of
/// points. `modulation`, if given, scales `amount` per pixel (standard
/// modulation input).
/// Animated per-line wobble for `line_contour_noisy`: smooth noise along
/// each line (bumps about `length` px long) that pushes the line sideways
/// by up to `amount` px; `spike` 0..1 turns the gentle waves into
/// isolated sharp peaks with flat line in between; `time` (seconds) x
/// `speed` animates it.
#[derive(Clone, Copy, Debug, Default)]
pub struct LineNoise {
    pub amount: f32,
    pub length: f32,
    pub speed: f32,
    pub spike: f32,
    pub time: f32,
    pub seed: u32,
}

/// 32-bit PCG-style hash to 0..1. Kept to 32-bit integer maths so the GPU
/// shader (`dither-app/src/gpu.rs`) produces the identical noise.
pub fn hash32(k: u32, seed: u32) -> f32 {
    let mut v = k ^ seed.wrapping_mul(0x9E37_79B9);
    v = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((v >> ((v >> 28) + 4)) ^ v).wrapping_mul(277_803_737);
    let r = (w >> 22) ^ w;
    (r >> 8) as f32 / 16_777_216.0
}

fn lattice3(ix: i64, iy: i64, it: i64, seed: u32) -> f32 {
    let k = (ix as u32).wrapping_mul(73_856_093) ^ (iy as u32).wrapping_mul(19_349_663) ^ (it as u32).wrapping_mul(83_492_791);
    hash32(k, seed) * 2.0 - 1.0
}

/// Smooth value noise in -1..1 (trilinear, smoothstep-eased).
fn vnoise3(x: f32, y: f32, t: f32, seed: u32) -> f32 {
    let (x0, y0, t0) = (x.floor(), y.floor(), t.floor());
    let s = |v: f32| v * v * (3.0 - 2.0 * v);
    let (fx, fy, ft) = (s(x - x0), s(y - y0), s(t - t0));
    let (ix, iy, it) = (x0 as i64, y0 as i64, t0 as i64);
    let mut acc = [0.0f32; 2];
    for (k, dt) in [0i64, 1].iter().enumerate() {
        let a = lattice3(ix, iy, it + dt, seed);
        let b = lattice3(ix + 1, iy, it + dt, seed);
        let c = lattice3(ix, iy + 1, it + dt, seed);
        let d = lattice3(ix + 1, iy + 1, it + dt, seed);
        let top = a + (b - a) * fx;
        let bot = c + (d - c) * fx;
        acc[k] = top + (bot - top) * fy;
    }
    acc[0] + (acc[1] - acc[0]) * ft
}

#[allow(clippy::too_many_arguments)]
pub fn line_contour(
    buf: &Buffer,
    spacing: u32,
    thickness: u32,
    amount: f32,
    vertical: bool,
    invert: bool,
    dot_spacing: u32,
    modulation: Option<(&[f32], u32, u32)>,
) -> Buffer {
    line_contour_noisy(buf, spacing, thickness, amount, vertical, invert, dot_spacing, modulation, LineNoise::default())
}

/// `line_contour` plus animated per-line wobble (see `LineNoise`).
#[allow(clippy::too_many_arguments)]
pub fn line_contour_noisy(
    buf: &Buffer,
    spacing: u32,
    thickness: u32,
    amount: f32,
    vertical: bool,
    invert: bool,
    dot_spacing: u32,
    modulation: Option<(&[f32], u32, u32)>,
    noise: LineNoise,
) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    if w == 0 || h == 0 {
        return buf.clone();
    }
    let gray = buf.to_grayscale_f32();
    let n_len = noise.length.max(1.0);
    let n_t = noise.time * noise.speed;
    let n_pow = 1.0 + noise.spike.clamp(0.0, 1.0) * 5.0;
    let spacing = spacing.max(2) as f32;
    let thickness = (thickness.max(1) as f32).min(spacing);
    let (bg, fg) = if invert { (0u8, 255u8) } else { (255u8, 0u8) };
    let dot = dot_spacing as f32;
    par_build_u8(w, h, |x, y| {
        let idx = (y * w + x) as usize;
        let l = gray[idx];
        let m = sample_mod(modulation, x, y, w, h);
        let mut disp = (l - 0.5) * amount * m;
        if noise.amount != 0.0 {
            let (along, across) = if vertical { (y as f32, x as f32) } else { (x as f32, y as f32) };
            let n = vnoise3(along / n_len, across / spacing, n_t, noise.seed);
            disp += n.signum() * n.abs().powf(n_pow) * noise.amount * m;
        }
        let coord = if vertical { x as f32 } else { y as f32 } + disp;
        let mut on = coord.rem_euclid(spacing) < thickness;
        // Dotted mode: gate on the along-line axis. The dot's "on"
        // fraction of each cell grows with local brightness, so dark
        // regions thin out to sparse points and bright regions read as
        // near-solid lines -- the particle-field look.
        if on && dot > 1.0 {
            let along = if vertical { y as f32 } else { x as f32 };
            let phase = along.rem_euclid(dot) / dot;
            let on_frac = (0.15 + 0.85 * l).clamp(0.05, 1.0);
            on = phase < on_frac;
        }
        if on {
            [fg, fg, fg, buf.pixels[idx * 4 + 3]]
        } else {
            [bg, bg, bg, 255]
        }
    })
}

/// Which channel(s) a Tone Curve remaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToneChannel {
    /// Remap R, G and B each through the curve.
    Rgb,
    /// Remap luminance, preserving hue (R/G/B scaled together).
    Luma,
    Red,
    Green,
    Blue,
}

impl ToneChannel {
    pub const ALL: [ToneChannel; 5] = [
        ToneChannel::Rgb,
        ToneChannel::Luma,
        ToneChannel::Red,
        ToneChannel::Green,
        ToneChannel::Blue,
    ];
    pub fn label(&self) -> &'static str {
        match self {
            ToneChannel::Rgb => "RGB",
            ToneChannel::Luma => "Luma",
            ToneChannel::Red => "Red",
            ToneChannel::Green => "Green",
            ToneChannel::Blue => "Blue",
        }
    }
}

/// Tone curve: remap pixel values through the editable curve `points`
/// (same `(t, v)` control points the Curve node uses, evaluated here on
/// pixel intensity rather than time). The staple contrast/level-shaping
/// tool -- great just before a dither to push the midtones around.
pub fn tone_curve(buf: &Buffer, points: &[(f32, f32)], channel: ToneChannel) -> Buffer {
    use crate::dither::sensors::curve_eval;
    let map = |v: u8| -> u8 { (curve_eval(points, v as f32 / 255.0).clamp(0.0, 1.0) * 255.0).round() as u8 };
    let mut out = buf.clone();
    out.pixels.par_chunks_exact_mut(4).for_each(|px| {
        match channel {
            ToneChannel::Rgb => {
                px[0] = map(px[0]);
                px[1] = map(px[1]);
                px[2] = map(px[2]);
            }
            ToneChannel::Red => px[0] = map(px[0]),
            ToneChannel::Green => px[1] = map(px[1]),
            ToneChannel::Blue => px[2] = map(px[2]),
            ToneChannel::Luma => {
                let l = luma(px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
                let nl = curve_eval(points, l).clamp(0.0, 1.0);
                if l > 1e-4 {
                    let s = nl / l;
                    for c in 0..3 {
                        px[c] = ((px[c] as f32 * s).clamp(0.0, 255.0)).round() as u8;
                    }
                } else {
                    let g = (nl * 255.0).round() as u8;
                    px[0] = g;
                    px[1] = g;
                    px[2] = g;
                }
            }
        }
    });
    out
}

fn value_hash(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut n = (x as u32)
        .wrapping_mul(374761393)
        .wrapping_add((y as u32).wrapping_mul(668265263))
        .wrapping_add((z as u32).wrapping_mul(2246822519))
        .wrapping_add(seed.wrapping_mul(69069));
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    let n = n ^ (n >> 16);
    n as f32 / u32::MAX as f32
}

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Animated value-noise image source. `scale` is the noise cell size
/// (px), `seed` picks the pattern, and `time` (0..1 through the clip,
/// injected per frame) scrolls the noise through a third dimension so it
/// evolves smoothly frame to frame -- Dither Boy's "temporal variation".
/// Outputs a grayscale image you can dither, use as a Displace map, or
/// overlay. `speed` controls how fast it churns.
/// Retro-screen patterns for `temporal_noise_pattern`.
pub const TEMPORAL_PATTERNS: [&str; 10] = [
    "Smooth noise",
    "Static snow",
    "Blocky noise",
    "Scanline noise",
    "Rolling bar",
    "Interlace flicker",
    "Vertical streaks",
    "Signal dropouts",
    "Film grain",
    "Checker flicker",
];

fn h32(x: u32, y: u32, z: u32, seed: u32) -> f32 {
    hash32(x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ z.wrapping_mul(83_492_791), seed)
}

/// Animated noise in one of `TEMPORAL_PATTERNS` (0 = the original smooth
/// noise). `scale` is the pattern size in px, `speed` how fast it changes.
pub fn temporal_noise_pattern(width: u32, height: u32, scale: u32, seed: u32, speed: f32, time: f32, pattern: u32) -> Buffer {
    if pattern == 0 {
        return temporal_noise(width, height, scale, seed, speed, time);
    }
    let (w, h) = (width.max(1), height.max(1));
    let cell = scale.max(1);
    let fr = (time * speed.max(0.0) * 24.0).floor().max(0.0) as u32;
    let tt = time * speed.max(0.0);
    par_build_u8(w, h, |x, y| {
        let v = match pattern {
            1 => h32(x / cell, y / cell, fr, seed),
            2 => h32(x / (cell * 4), y / (cell * 4), fr / 3, seed),
            3 => {
                let row = h32(0, y / cell, fr, seed);
                row * 0.7 + h32(x / cell, y / cell, fr, seed) * 0.3
            }
            4 => {
                let pos = (tt * 0.3).fract() * h as f32;
                let d = ((y as f32 - pos).abs() / (h as f32 * 0.08)).min(1.0);
                0.35 + 0.5 * (1.0 - d) + (h32(x / cell, y / cell, fr, seed) - 0.5) * 0.25
            }
            5 => {
                let odd = (y / cell + fr) % 2 == 0;
                if odd { 0.75 } else { 0.25 + h32(x / cell, y / cell, fr, seed) * 0.2 }
            }
            6 => h32(x / cell, 0, fr, seed) * 0.8 + h32(x / cell, y / (cell * 16), fr, seed) * 0.2,
            7 => {
                let line = h32(0, y / cell, fr, seed);
                if line > 0.93 {
                    if h32(x / (cell * 8), y / cell, fr, seed ^ 7) > 0.5 { 1.0 } else { 0.0 }
                } else {
                    0.5
                }
            }
            8 => {
                let a = h32(x / cell, y / cell, fr, seed);
                let b = h32(x / cell, y / cell, fr, seed ^ 0x9e37);
                let flicker = 0.9 + 0.1 * h32(0, 0, fr, seed ^ 3);
                ((a + b) * 0.5 * flicker).clamp(0.0, 1.0)
            }
            _ => {
                let c = ((x / cell + y / cell + fr) % 2) as f32;
                0.3 + 0.4 * c
            }
        };
        let g = (v.clamp(0.0, 1.0) * 255.0) as u8;
        [g, g, g, 255]
    })
}

pub fn temporal_noise(width: u32, height: u32, scale: u32, seed: u32, speed: f32, time: f32) -> Buffer {
    let (w, h) = (width.max(1), height.max(1));
    let cell = scale.max(1) as f32;
    let tt = time * speed.max(0.0) * 8.0;
    let iz = tt.floor() as i32;
    let fz = smoothstep(tt - tt.floor());
    par_build_u8(w, h, |x, y| {
        let gx = x as f32 / cell;
        let gy = y as f32 / cell;
        let ix = gx.floor() as i32;
        let iy = gy.floor() as i32;
        let fx = smoothstep(gx - gx.floor());
        let fy = smoothstep(gy - gy.floor());
        let plane = |z: i32| -> f32 {
            let v00 = value_hash(ix, iy, z, seed);
            let v10 = value_hash(ix + 1, iy, z, seed);
            let v01 = value_hash(ix, iy + 1, z, seed);
            let v11 = value_hash(ix + 1, iy + 1, z, seed);
            let a = v00 + (v10 - v00) * fx;
            let b = v01 + (v11 - v01) * fx;
            a + (b - a) * fy
        };
        let v0 = plane(iz);
        let v1 = plane(iz + 1);
        let v = (v0 + (v1 - v0) * fz).clamp(0.0, 1.0);
        let g = (v * 255.0) as u8;
        [g, g, g, 255]
    })
}

/// How a Feedback node mixes the current frame with the decayed previous
/// frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FeedbackMode {
    /// Keep the brighter of the two (glowing light-trails on black).
    Lighten,
    /// Average them (ghosting / motion blur).
    Average,
    /// Draw the current frame over the decayed previous (opaque trails).
    Over,
}

impl FeedbackMode {
    pub const ALL: [FeedbackMode; 3] = [FeedbackMode::Lighten, FeedbackMode::Average, FeedbackMode::Over];
    pub fn label(&self) -> &'static str {
        match self {
            FeedbackMode::Lighten => "Lighten",
            FeedbackMode::Average => "Average",
            FeedbackMode::Over => "Over",
        }
    }
}

/// Feedback / echo: mix the current frame with the previous output frame
/// faded by `decay` (0..1), producing motion trails over video. `prev` is
/// last frame's result (the editor stores and re-feeds it each frame);
/// when it's absent or a different size, the current frame passes through
/// unchanged.
pub fn feedback(cur: &Buffer, prev: Option<&Buffer>, decay: f32, mode: FeedbackMode) -> Buffer {
    let decay = decay.clamp(0.0, 1.0);
    let prev = match prev {
        Some(p) if p.width == cur.width && p.height == cur.height => p,
        _ => return cur.clone(),
    };
    let mut out = cur.clone();
    out.pixels.par_chunks_exact_mut(4).zip(prev.pixels.par_chunks_exact(4)).for_each(|(o, p)| {
        for c in 0..3 {
            let a = o[c] as f32;
            let b = p[c] as f32 * decay;
            let v = match mode {
                FeedbackMode::Lighten => a.max(b),
                FeedbackMode::Average => (a + b) * 0.5,
                FeedbackMode::Over => a + b * (1.0 - a / 255.0),
            };
            o[c] = v.clamp(0.0, 255.0) as u8;
        }
    });
    out
}

// ---------------------------------------------------------------------
// Procedural noise: Perlin (fBm), Ridged, Worley (cellular), Worley edges
// ---------------------------------------------------------------------

/// Which procedural noise the Noise node generates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NoiseKind {
    /// Smooth gradient noise, summed over octaves (fractal Brownian motion).
    Perlin,
    /// Ridged multifractal: sharp crests -- mountain ridges, veins, lightning.
    Ridged,
    /// Cellular: distance to the nearest feature point (soft cells/bubbles).
    Worley,
    /// Cellular borders (F2 - F1): crisp cell walls, crackle, scales.
    WorleyEdges,
}

impl NoiseKind {
    pub const ALL: [NoiseKind; 4] = [NoiseKind::Perlin, NoiseKind::Ridged, NoiseKind::Worley, NoiseKind::WorleyEdges];
    pub fn label(&self) -> &'static str {
        match self {
            NoiseKind::Perlin => "Perlin (fBm)",
            NoiseKind::Ridged => "Ridged",
            NoiseKind::Worley => "Worley (cells)",
            NoiseKind::WorleyEdges => "Worley edges",
        }
    }
}

fn lattice_hash(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut n = (x as u32)
        .wrapping_mul(0x8da6_b343)
        .wrapping_add((y as u32).wrapping_mul(0xd816_3841))
        .wrapping_add((z as u32).wrapping_mul(0xcb1a_b31f))
        .wrapping_add(seed.wrapping_mul(0x9e37_79b9));
    n ^= n >> 15;
    n = n.wrapping_mul(0x2c1b_3c6d);
    n ^= n >> 12;
    n = n.wrapping_mul(0x297a_2d39);
    n ^ (n >> 15)
}

fn perlin_fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn lerpf(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Ken Perlin's 12-direction gradient dot product.
fn perlin_grad(h: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = h & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
}

/// 3D Perlin gradient noise, roughly in `-1..=1`.
fn perlin3(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let (xi, yi, zi) = (x.floor() as i32, y.floor() as i32, z.floor() as i32);
    let (xf, yf, zf) = (x - x.floor(), y - y.floor(), z - z.floor());
    let (u, v, w) = (perlin_fade(xf), perlin_fade(yf), perlin_fade(zf));
    let g = |dx: i32, dy: i32, dz: i32| -> f32 {
        perlin_grad(
            lattice_hash(xi + dx, yi + dy, zi + dz, seed),
            xf - dx as f32,
            yf - dy as f32,
            zf - dz as f32,
        )
    };
    let x00 = lerpf(g(0, 0, 0), g(1, 0, 0), u);
    let x10 = lerpf(g(0, 1, 0), g(1, 1, 0), u);
    let x01 = lerpf(g(0, 0, 1), g(1, 0, 1), u);
    let x11 = lerpf(g(0, 1, 1), g(1, 1, 1), u);
    lerpf(lerpf(x00, x10, v), lerpf(x01, x11, v), w)
}

/// Cellular noise: distances (F1, F2) from `(x, y)` to the nearest and
/// second-nearest feature points, one jittered point per unit cell. The
/// points orbit inside their cells with `phase`, so the cells animate
/// smoothly over time.
fn worley2(x: f32, y: f32, seed: u32, phase: f32) -> (f32, f32) {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let mut f1 = f32::MAX;
    let mut f2 = f32::MAX;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (cx, cy) = (xi + dx, yi + dy);
            let hsh = lattice_hash(cx, cy, 0, seed);
            let jx = (hsh & 0xffff) as f32 / 65535.0;
            let jy = (hsh >> 16) as f32 / 65535.0;
            let tau = std::f32::consts::TAU;
            let px = cx as f32 + 0.5 + 0.45 * (jx * tau + phase).sin();
            let py = cy as f32 + 0.5 + 0.45 * (jy * tau + phase * 1.3).cos();
            let d = ((px - x).powi(2) + (py - y).powi(2)).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    (f1, f2)
}

/// One noise sample in `0..=1` at noise-space `(x, y)` (already divided
/// by the cell scale). `z` animates Perlin/Ridged through a third
/// dimension; `phase` animates the Worley feature points.
pub fn noise_sample(kind: NoiseKind, x: f32, y: f32, octaves: u32, seed: u32, z: f32, phase: f32) -> f32 {
    let oct = octaves.clamp(1, 8);
    let v = match kind {
        NoiseKind::Perlin => {
            let (mut sum, mut amp, mut freq, mut norm) = (0.0f32, 1.0f32, 1.0f32, 0.0f32);
            for o in 0..oct {
                sum += amp * perlin3(x * freq, y * freq, z, seed.wrapping_add(o * 1013));
                norm += amp;
                amp *= 0.5;
                freq *= 2.0;
            }
            0.5 + 0.75 * (sum / norm.max(1e-6))
        }
        NoiseKind::Ridged => {
            let (mut sum, mut amp, mut freq, mut norm) = (0.0f32, 1.0f32, 1.0f32, 0.0f32);
            for o in 0..oct {
                let n = 1.0 - perlin3(x * freq, y * freq, z, seed.wrapping_add(o * 1013)).abs();
                sum += amp * n * n;
                norm += amp;
                amp *= 0.5;
                freq *= 2.0;
            }
            sum / norm.max(1e-6)
        }
        NoiseKind::Worley => worley2(x, y, seed, phase).0,
        NoiseKind::WorleyEdges => {
            let (f1, f2) = worley2(x, y, seed, phase);
            ((f2 - f1) * 2.0).min(1.0)
        }
    };
    v.clamp(0.0, 1.0)
}

/// Procedural noise image source (grayscale). `scale` is the feature size
/// in pixels, `octaves` the fractal detail (Perlin/Ridged), `seed` the
/// pattern, and `time` (0..1 through the clip, injected per frame) times
/// `speed` animates it. Great as a dither source, a Displace map, or a
/// mask.
#[allow(clippy::too_many_arguments)]
pub fn noise_image(
    width: u32,
    height: u32,
    kind: NoiseKind,
    scale: u32,
    octaves: u32,
    seed: u32,
    speed: f32,
    time: f32,
) -> Buffer {
    let (w, h) = (width.max(1), height.max(1));
    let s = scale.max(1) as f32;
    let z = time * speed * 4.0;
    let phase = time * speed * std::f32::consts::TAU;
    par_build_u8(w, h, |x, y| {
        let g = (noise_sample(kind, x as f32 / s, y as f32 / s, octaves, seed, z, phase) * 255.0).round() as u8;
        [g, g, g, 255]
    })
}

// ---------------------------------------------------------------------
// Multi-stop color ramp
// ---------------------------------------------------------------------

/// Sample a sorted list of `(position 0..1, rgba 0..1)` color stops at
/// `t`, linearly interpolating between neighbors. Positions outside the
/// first/last stop clamp to that stop's color.
pub fn ramp_sample(stops: &[(f32, [f32; 4])], t: f32) -> [f32; 4] {
    match stops.len() {
        0 => return [t, t, t, 1.0],
        1 => return stops[0].1,
        _ => {}
    }
    if t <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        let (p0, c0) = w[0];
        let (p1, c1) = w[1];
        if t <= p1 {
            let f = ((t - p0) / (p1 - p0).max(1e-6)).clamp(0.0, 1.0);
            return [
                lerpf(c0[0], c1[0], f),
                lerpf(c0[1], c1[1], f),
                lerpf(c0[2], c1[2], f),
                lerpf(c0[3], c1[3], f),
            ];
        }
    }
    stops[stops.len() - 1].1
}

/// Sort stops by position (what `ramp_sample` expects).
pub fn sorted_stops(stops: &[(f32, [f32; 4])]) -> Vec<(f32, [f32; 4])> {
    let mut s = stops.to_vec();
    s.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    s
}

/// Color ramp / multi-stop gradient map: each pixel's luminance picks a
/// color along the ramp. The flexible big brother of Duotone -- any number
/// of stops, anywhere along 0..1. Source alpha is preserved.
pub fn color_ramp(buf: &Buffer, stops: &[(f32, [f32; 4])]) -> Buffer {
    if stops.is_empty() {
        return buf.clone();
    }
    let s = sorted_stops(stops);
    let mut out = buf.clone();
    out.pixels.par_chunks_exact_mut(4).for_each(|px| {
        let l = luma(px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
        let c = ramp_sample(&s, l);
        px[0] = (c[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        px[1] = (c[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        px[2] = (c[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    });
    out
}

// ---------------------------------------------------------------------
// Linear-light (gamma-correct) dithering support
// ---------------------------------------------------------------------

/// sRGB-encoded `0..1` -> linear light `0..1` (the standard sRGB EOTF).
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert an image's RGB from sRGB encoding to linear light. Placed in
/// front of a black/white dither, this makes the dot *density* match the
/// image's actual light output, so dithered tones read at the correct
/// brightness (plain sRGB dithering renders midtones too bright). Since
/// the dither's output is pure black/white -- identical in both encodings
/// -- no conversion back is needed afterward.
pub fn linearize(buf: &Buffer) -> Buffer {
    let mut lut = [0u8; 256];
    for (i, v) in lut.iter_mut().enumerate() {
        *v = (srgb_to_linear(i as f32 / 255.0) * 255.0).round() as u8;
    }
    let mut out = buf.clone();
    out.pixels.par_chunks_exact_mut(4).for_each(|px| {
        px[0] = lut[px[0] as usize];
        px[1] = lut[px[1] as usize];
        px[2] = lut[px[2] as usize];
    });
    out
}
