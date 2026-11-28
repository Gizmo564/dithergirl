//! Color look-up tables (LUTs): load `.cube` files (1D or 3D) and Hald
//! CLUT images, apply them to an image, and "bake" a color transform back
//! out to a `.cube` file.
//!
//! A 3D LUT is an `n x n x n` grid of output colors indexed by input
//! color; values between grid points are trilinearly interpolated. A 1D
//! LUT is three independent per-channel curves. Both are the standard
//! interchange format for color grades across photo/video tools, so a
//! look built here can be reused elsewhere (and vice versa).

use crate::Buffer;
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct Lut {
    /// Grid points per axis (3D) or entries per curve (1D). Always >= 2.
    pub size: usize,
    pub is_3d: bool,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// Output RGB. 3D: index = r + g*size + b*size*size (red varies
    /// fastest, per the .cube spec). 1D: one entry per curve position.
    pub data: Vec<[f32; 3]>,
}

impl Lut {
    /// Look up (interpolated) the LUT's output for an input color in 0..1.
    pub fn sample(&self, rgb: [f32; 3]) -> [f32; 3] {
        let t = |i: usize| -> f32 {
            let span = (self.domain_max[i] - self.domain_min[i]).max(1e-6);
            ((rgb[i] - self.domain_min[i]) / span).clamp(0.0, 1.0)
        };
        let n = self.size;
        let s = (n - 1) as f32;
        if self.is_3d {
            let (fr, fg, fb) = (t(0) * s, t(1) * s, t(2) * s);
            let (r0, g0, b0) = (fr.floor() as usize, fg.floor() as usize, fb.floor() as usize);
            let (r1, g1, b1) = ((r0 + 1).min(n - 1), (g0 + 1).min(n - 1), (b0 + 1).min(n - 1));
            let (dr, dg, db) = (fr - r0 as f32, fg - g0 as f32, fb - b0 as f32);
            let at = |r: usize, g: usize, b: usize| self.data[r + g * n + b * n * n];
            let lerp = |a: [f32; 3], b: [f32; 3], f: f32| [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
            let c00 = lerp(at(r0, g0, b0), at(r1, g0, b0), dr);
            let c10 = lerp(at(r0, g1, b0), at(r1, g1, b0), dr);
            let c01 = lerp(at(r0, g0, b1), at(r1, g0, b1), dr);
            let c11 = lerp(at(r0, g1, b1), at(r1, g1, b1), dr);
            lerp(lerp(c00, c10, dg), lerp(c01, c11, dg), db)
        } else {
            let mut out = [0.0f32; 3];
            for (c, o) in out.iter_mut().enumerate() {
                let f = t(c) * s;
                let i0 = f.floor() as usize;
                let i1 = (i0 + 1).min(n - 1);
                let d = f - i0 as f32;
                *o = self.data[i0][c] + (self.data[i1][c] - self.data[i0][c]) * d;
            }
            out
        }
    }
}

fn parse3<'a>(mut parts: impl Iterator<Item = &'a str>, what: &str) -> Result<[f32; 3], String> {
    let mut v = [0.0f32; 3];
    for x in v.iter_mut() {
        *x = parts
            .next()
            .and_then(|p| p.parse::<f32>().ok())
            .ok_or_else(|| format!("bad {what} line"))?;
    }
    Ok(v)
}

/// Parse an Adobe/Resolve-style `.cube` file (3D or 1D).
pub fn parse_cube(text: &str) -> Result<Lut, String> {
    let mut size3: Option<usize> = None;
    let mut size1: Option<usize> = None;
    let mut dmin = [0.0f32; 3];
    let mut dmax = [1.0f32; 3];
    let mut data: Vec<[f32; 3]> = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let mut parts = l.split_whitespace();
        let Some(first) = parts.next() else { continue };
        match first.to_ascii_uppercase().as_str() {
            "TITLE" => {}
            "LUT_3D_SIZE" => size3 = parts.next().and_then(|v| v.parse().ok()),
            "LUT_1D_SIZE" => size1 = parts.next().and_then(|v| v.parse().ok()),
            "DOMAIN_MIN" => dmin = parse3(parts, "DOMAIN_MIN")?,
            "DOMAIN_MAX" => dmax = parse3(parts, "DOMAIN_MAX")?,
            "LUT_3D_INPUT_RANGE" | "LUT_1D_INPUT_RANGE" => {
                let lo: f32 = parts.next().and_then(|v| v.parse().ok()).ok_or("bad INPUT_RANGE line")?;
                let hi: f32 = parts.next().and_then(|v| v.parse().ok()).ok_or("bad INPUT_RANGE line")?;
                dmin = [lo; 3];
                dmax = [hi; 3];
            }
            _ => match first.parse::<f32>() {
                Ok(r) => {
                    let g: f32 = parts.next().and_then(|v| v.parse().ok()).ok_or_else(|| format!("bad data line: {l}"))?;
                    let b: f32 = parts.next().and_then(|v| v.parse().ok()).ok_or_else(|| format!("bad data line: {l}"))?;
                    data.push([r, g, b]);
                }
                // Unknown keyword (e.g. vendor extensions): ignore it.
                Err(_) => {}
            },
        }
    }
    match (size3, size1) {
        (Some(n), _) => {
            if n < 2 || data.len() != n * n * n {
                return Err(format!("LUT_3D_SIZE {n} needs {} entries, found {}", n * n * n, data.len()));
            }
            Ok(Lut { size: n, is_3d: true, domain_min: dmin, domain_max: dmax, data })
        }
        (None, Some(n)) => {
            if n < 2 || data.len() != n {
                return Err(format!("LUT_1D_SIZE {n} needs {n} entries, found {}", data.len()));
            }
            Ok(Lut { size: n, is_3d: false, domain_min: dmin, domain_max: dmax, data })
        }
        (None, None) => Err("not a .cube LUT (no LUT_3D_SIZE / LUT_1D_SIZE)".to_owned()),
    }
}

/// Read a Hald CLUT image (a square `L^3 x L^3` image encoding an
/// `L^2`-point 3D LUT, red varying fastest in reading order).
pub fn hald_to_lut(buf: &Buffer) -> Result<Lut, String> {
    let (w, h) = (buf.width as usize, buf.height as usize);
    if w != h || w == 0 {
        return Err(format!("Hald CLUT must be square, got {w}x{h}"));
    }
    let level = (w as f64).cbrt().round() as usize;
    if level * level * level != w || level < 2 {
        return Err(format!("{w}x{h} isn't a Hald CLUT size (8x8 level 4 = 64x64, level 8 = 512x512, ...)"));
    }
    let n = level * level;
    let data: Vec<[f32; 3]> = buf
        .pixels
        .chunks_exact(4)
        .map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0])
        .collect();
    debug_assert_eq!(data.len(), n * n * n);
    Ok(Lut { size: n, is_3d: true, domain_min: [0.0; 3], domain_max: [1.0; 3], data })
}

/// Apply `lut` to every pixel, blended with the original by `mix` (0..1).
/// Alpha is untouched.
pub fn apply_lut(buf: &Buffer, lut: &Lut, mix: f32) -> Buffer {
    let mix = mix.clamp(0.0, 1.0);
    let mut out = buf.clone();
    out.pixels.par_chunks_exact_mut(4).for_each(|px| {
        let src = [px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0];
        let c = lut.sample(src);
        for i in 0..3 {
            let v = src[i] * (1.0 - mix) + c[i] * mix;
            px[i] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    });
    out
}

/// An "identity" color lattice: every grid color of an `n`-point 3D LUT,
/// laid out as an `n*n x n` image (x = r + n*b, y = g). Running this
/// through a chain of per-pixel color nodes and reading it back with
/// [`lattice_to_cube`] captures that chain's color transform as a LUT.
pub fn identity_lattice(n: u32) -> Buffer {
    let n = n.max(2);
    let s = (n - 1) as f32;
    let mut out = Buffer::new(n * n, n);
    out.pixels
        .par_chunks_exact_mut(4)
        .enumerate()
        .for_each(|(i, px)| {
            let i = i as u32;
            let (x, g) = (i % (n * n), i / (n * n));
            let (r, b) = (x % n, x / n);
            px[0] = (r as f32 / s * 255.0).round() as u8;
            px[1] = (g as f32 / s * 255.0).round() as u8;
            px[2] = (b as f32 / s * 255.0).round() as u8;
            px[3] = 255;
        });
    out
}

/// Read a processed [`identity_lattice`] back into `.cube` text. `None` if
/// `buf` isn't the lattice's size (the chain changed the image's
/// dimensions, so there's no per-pixel color mapping to capture).
pub fn lattice_to_cube(buf: &Buffer, n: u32, title: &str) -> Option<String> {
    let n = n.max(2);
    if buf.width != n * n || buf.height != n {
        return None;
    }
    let mut s = String::with_capacity((n * n * n * 27) as usize + 64);
    s.push_str(&format!("TITLE \"{title}\"\nLUT_3D_SIZE {n}\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n"));
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let o = (((g * n * n) + (r + n * b)) * 4) as usize;
                let p = &buf.pixels[o..o + 3];
                s.push_str(&format!(
                    "{:.6} {:.6} {:.6}\n",
                    p[0] as f32 / 255.0,
                    p[1] as f32 / 255.0,
                    p[2] as f32 / 255.0
                ));
            }
        }
    }
    Some(s)
}
