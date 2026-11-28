//! Algorithms for the newer Fx kinds: compression artifacts, Stipple,
//! Depth from Motion, custom kernels / threshold maps and the colour-space
//! "Apply to" recombine. Each takes the image, the node's 8 numbers and
//! (where needed) text / time / previous frames, and returns a new image.

use crate::buffer::Buffer;
use crate::dither::signals::hash01;
use rayon::prelude::*;

fn luma(p: &[u8]) -> f32 {
    (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0
}

fn same_size<'a>(a: &Buffer, b: Option<&'a Buffer>) -> Option<&'a Buffer> {
    b.filter(|b| b.width == a.width && b.height == a.height)
}

fn gray(w: u32, h: u32, v: &[f32]) -> Buffer {
    let mut b = Buffer::new(w, h);
    b.pixels.par_chunks_mut(4).zip(v.par_iter()).for_each(|(p, &x)| {
        let c = (x.clamp(0.0, 1.0) * 255.0).round() as u8;
        p.copy_from_slice(&[c, c, c, 255]);
    });
    b
}

// ---------------------------------------------------------------------
// Colour conversions (0..255 floats).
// ---------------------------------------------------------------------

fn to_ycc(r: f32, g: f32, b: f32) -> [f32; 3] {
    [
        0.299 * r + 0.587 * g + 0.114 * b,
        128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b,
        128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b,
    ]
}

fn from_ycc(y: f32, cb: f32, cr: f32) -> [f32; 3] {
    [
        y + 1.402 * (cr - 128.0),
        y - 0.344_136 * (cb - 128.0) - 0.714_136 * (cr - 128.0),
        y + 1.772 * (cb - 128.0),
    ]
}

/// Split into three f32 planes of Y, Cb, Cr.
fn ycc_planes(img: &Buffer) -> [Vec<f32>; 3] {
    let n = (img.width * img.height) as usize;
    let mut p = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for (i, px) in img.pixels.chunks_exact(4).enumerate() {
        let c = to_ycc(px[0] as f32, px[1] as f32, px[2] as f32);
        p[0][i] = c[0];
        p[1][i] = c[1];
        p[2][i] = c[2];
    }
    p
}

fn from_planes(img: &Buffer, p: &[Vec<f32>; 3]) -> Buffer {
    let mut out = img.clone();
    out.pixels.par_chunks_mut(4).enumerate().for_each(|(i, o)| {
        let c = from_ycc(p[0][i], p[1][i], p[2][i]);
        for k in 0..3 {
            o[k] = c[k].round().clamp(0.0, 255.0) as u8;
        }
    });
    out
}

fn mix(a: &Buffer, b: &Buffer, k: f32) -> Buffer {
    if k >= 0.999 {
        return b.clone();
    }
    let mut out = a.clone();
    out.pixels.par_iter_mut().zip(b.pixels.par_iter()).for_each(|(o, &v)| {
        *o = (*o as f32 * (1.0 - k) + v as f32 * k).round() as u8;
    });
    out
}

// ---------------------------------------------------------------------
// Chroma Subsampling
// ---------------------------------------------------------------------

/// p: mode (0 4:2:2, 1 4:2:0, 2 4:1:1, 3 4:1:0), smooth upsample, chroma
/// shift (px), strength.
pub fn chroma_subsample(img: &Buffer, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width as usize, img.height as usize);
    let (fx, fy) = match p[0].round() as i32 {
        1 => (2usize, 2usize),
        2 => (4, 1),
        3 => (4, 4),
        _ => (2, 1),
    };
    let smooth = p[1] > 0.5;
    let shift = p[2].round() as isize;
    let mut pl = ycc_planes(img);
    let (cw, ch) = (w.div_ceil(fx), h.div_ceil(fy));
    for c in 1..3 {
        // Average each fx*fy block.
        let mut small = vec![0.0f32; cw * ch];
        for (j, s) in small.iter_mut().enumerate() {
            let (bx, by) = (j % cw * fx, j / cw * fy);
            let (mut acc, mut n) = (0.0f32, 0.0f32);
            for y in by..(by + fy).min(h) {
                for x in bx..(bx + fx).min(w) {
                    acc += pl[c][y * w + x];
                    n += 1.0;
                }
            }
            *s = acc / n.max(1.0);
        }
        // Back up to full size (blocky or bilinear), optionally misaligned.
        let src = &small;
        let plane: Vec<f32> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let x = (i % w) as isize - shift;
                let y = i / w;
                let x = x.clamp(0, w as isize - 1) as usize;
                if !smooth {
                    return src[(y / fy).min(ch - 1) * cw + (x / fx).min(cw - 1)];
                }
                let gx = ((x as f32 + 0.5) / fx as f32 - 0.5).max(0.0);
                let gy = ((y as f32 + 0.5) / fy as f32 - 0.5).max(0.0);
                let (x0, y0) = ((gx as usize).min(cw - 1), (gy as usize).min(ch - 1));
                let (x1, y1) = ((x0 + 1).min(cw - 1), (y0 + 1).min(ch - 1));
                let (tx, ty) = (gx - x0 as f32, gy - y0 as f32);
                let top = src[y0 * cw + x0] * (1.0 - tx) + src[y0 * cw + x1] * tx;
                let bot = src[y1 * cw + x0] * (1.0 - tx) + src[y1 * cw + x1] * tx;
                top * (1.0 - ty) + bot * ty
            })
            .collect();
        pl[c] = plane;
    }
    mix(img, &from_planes(img, &pl), p[3].clamp(0.0, 1.0))
}

// ---------------------------------------------------------------------
// DCT Crush: real 8x8 DCT quantisation (the core of JPEG)
// ---------------------------------------------------------------------

const Q_LUMA: [f32; 64] = [
    16., 11., 10., 16., 24., 40., 51., 61., 12., 12., 14., 19., 26., 58., 60., 55., 14., 13., 16., 24., 40., 57., 69., 56., 14., 17., 22., 29., 51., 87., 80., 62.,
    18., 22., 37., 56., 68., 109., 103., 77., 24., 35., 55., 64., 81., 104., 113., 92., 49., 64., 78., 87., 103., 121., 120., 101., 72., 92., 95., 98., 112., 100., 103., 99.,
];
const Q_CHROMA: [f32; 64] = [
    17., 18., 24., 47., 99., 99., 99., 99., 18., 21., 26., 66., 99., 99., 99., 99., 24., 26., 56., 99., 99., 99., 99., 99., 47., 66., 99., 99., 99., 99., 99., 99.,
    99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99., 99.,
];

fn quant_table(base: &[f32; 64], quality: f32) -> [f32; 64] {
    let q = quality.clamp(1.0, 100.0);
    let s = if q < 50.0 { 5000.0 / q } else { 200.0 - 2.0 * q };
    let mut t = [1.0f32; 64];
    for i in 0..64 {
        t[i] = ((base[i] * s + 50.0) / 100.0).floor().clamp(1.0, 255.0);
    }
    t
}

fn cos_table() -> [[f32; 8]; 8] {
    let mut c = [[0.0f32; 8]; 8];
    for (u, row) in c.iter_mut().enumerate() {
        for (x, v) in row.iter_mut().enumerate() {
            let a = if u == 0 { (1.0f32 / 8.0).sqrt() } else { (2.0f32 / 8.0).sqrt() };
            *v = a * (((2 * x + 1) as f32 * u as f32 * std::f32::consts::PI) / 16.0).cos();
        }
    }
    c
}

/// Quantise one plane in 8x8 blocks. `keep` = highest u+v frequency kept.
fn dct_plane(plane: &mut [f32], w: usize, h: usize, table: &[f32; 64], keep: usize) {
    let c = cos_table();
    let bw = w.div_ceil(8);
    let blocks: Vec<(usize, [f32; 64])> = (0..bw * h.div_ceil(8))
        .into_par_iter()
        .map(|b| {
            let (bx, by) = (b % bw * 8, b / bw * 8);
            let mut px = [0.0f32; 64];
            for y in 0..8 {
                for x in 0..8 {
                    let (sx, sy) = ((bx + x).min(w - 1), (by + y).min(h - 1));
                    px[y * 8 + x] = plane[sy * w + sx] - 128.0;
                }
            }
            // Forward DCT (separable).
            let mut tmp = [0.0f32; 64];
            for y in 0..8 {
                for u in 0..8 {
                    tmp[y * 8 + u] = (0..8).map(|x| c[u][x] * px[y * 8 + x]).sum();
                }
            }
            let mut co = [0.0f32; 64];
            for v in 0..8 {
                for u in 0..8 {
                    co[v * 8 + u] = (0..8).map(|y| c[v][y] * tmp[y * 8 + u]).sum();
                }
            }
            // Quantise; drop the highest frequencies.
            for v in 0..8 {
                for u in 0..8 {
                    let i = v * 8 + u;
                    co[i] = if u + v > keep { 0.0 } else { (co[i] / table[i]).round() * table[i] };
                }
            }
            // Inverse.
            for y in 0..8 {
                for u in 0..8 {
                    tmp[y * 8 + u] = (0..8).map(|v| c[v][y] * co[v * 8 + u]).sum();
                }
            }
            for y in 0..8 {
                for x in 0..8 {
                    px[y * 8 + x] = (0..8).map(|u| c[u][x] * tmp[y * 8 + u]).sum::<f32>() + 128.0;
                }
            }
            (b, px)
        })
        .collect();
    for (b, px) in blocks {
        let (bx, by) = (b % bw * 8, b / bw * 8);
        for y in 0..8 {
            for x in 0..8 {
                if bx + x < w && by + y < h {
                    plane[(by + y) * w + bx + x] = px[y * 8 + x];
                }
            }
        }
    }
}

/// p: quality (1..100), chroma quality (0 = same as quality), high-frequency
/// cut (0..1), 4:2:0 chroma (0/1).
pub fn dct_crush(img: &Buffer, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width as usize, img.height as usize);
    let src = if p[3] > 0.5 {
        let mut q = [0.0f32; 8];
        q[0] = 1.0;
        q[3] = 1.0;
        chroma_subsample(img, &q)
    } else {
        img.clone()
    };
    let mut pl = ycc_planes(&src);
    let lq = p[0];
    let cq = if p[1] > 0.5 { p[1] } else { lq };
    let keep = ((1.0 - p[2].clamp(0.0, 1.0)) * 14.0).round() as usize;
    dct_plane(&mut pl[0], w, h, &quant_table(&Q_LUMA, lq), keep);
    let ct = quant_table(&Q_CHROMA, cq);
    dct_plane(&mut pl[1], w, h, &ct, keep);
    dct_plane(&mut pl[2], w, h, &ct, keep);
    from_planes(img, &pl)
}

// ---------------------------------------------------------------------
// Wavelet Crush (Haar, JPEG 2000-style smear)
// ---------------------------------------------------------------------

fn haar(plane: &mut [f32], w: usize, h: usize, levels: usize, step: f32) {
    let (mut sw, mut sh) = (w, h);
    let mut sizes = Vec::new();
    for _ in 0..levels {
        if sw < 2 || sh < 2 {
            break;
        }
        sizes.push((sw, sh));
        let (hw, hh) = (sw / 2, sh / 2);
        let mut tmp = vec![0.0f32; sw.max(sh)];
        for y in 0..sh {
            for x in 0..hw {
                let (a, b) = (plane[y * w + 2 * x], plane[y * w + 2 * x + 1]);
                tmp[x] = (a + b) * 0.5;
                tmp[hw + x] = (a - b) * 0.5;
            }
            plane[y * w..y * w + 2 * hw].copy_from_slice(&tmp[..2 * hw]);
        }
        for x in 0..sw {
            for y in 0..hh {
                let (a, b) = (plane[2 * y * w + x], plane[(2 * y + 1) * w + x]);
                tmp[y] = (a + b) * 0.5;
                tmp[hh + y] = (a - b) * 0.5;
            }
            for y in 0..2 * hh {
                plane[y * w + x] = tmp[y];
            }
        }
        // Quantise this level's detail bands.
        for y in 0..2 * hh {
            for x in 0..2 * hw {
                if x >= hw || y >= hh {
                    let v = &mut plane[y * w + x];
                    *v = if v.abs() < step { 0.0 } else { (*v / step).round() * step };
                }
            }
        }
        sw = hw;
        sh = hh;
    }
    for &(sw, sh) in sizes.iter().rev() {
        let (hw, hh) = (sw / 2, sh / 2);
        let mut tmp = vec![0.0f32; sw.max(sh)];
        for x in 0..sw {
            for y in 0..hh {
                let (s, d) = (plane[y * w + x], plane[(hh + y) * w + x]);
                tmp[2 * y] = s + d;
                tmp[2 * y + 1] = s - d;
            }
            for y in 0..2 * hh {
                plane[y * w + x] = tmp[y];
            }
        }
        for y in 0..sh {
            for x in 0..hw {
                let (s, d) = (plane[y * w + x], plane[y * w + hw + x]);
                tmp[2 * x] = s + d;
                tmp[2 * x + 1] = s - d;
            }
            plane[y * w..y * w + 2 * hw].copy_from_slice(&tmp[..2 * hw]);
        }
    }
}

/// p: levels (1..6), strength (0..1), extra chroma loss (0..1).
pub fn wavelet_crush(img: &Buffer, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width as usize, img.height as usize);
    let levels = p[0].round().clamp(1.0, 8.0) as usize;
    let step = p[1].clamp(0.0, 1.0) * 60.0 + 0.5;
    let cstep = step * (1.0 + p[2].clamp(0.0, 1.0) * 4.0);
    let mut pl = ycc_planes(img);
    let (a, rest) = pl.split_at_mut(1);
    let (b, c) = rest.split_at_mut(1);
    rayon::join(
        || haar(&mut a[0], w, h, levels, step),
        || rayon::join(|| haar(&mut b[0], w, h, levels, cstep), || haar(&mut c[0], w, h, levels, cstep)),
    );
    from_planes(img, &pl)
}

// ---------------------------------------------------------------------
// Stream Damage (macroblocks + packet loss over time)
// ---------------------------------------------------------------------

/// p: block (px), damage (0..1), keyframe every (s), grey (0..1),
/// smear (px), seed.
pub fn stream_damage(img: &Buffer, prev: Option<&Buffer>, p: &[f32; 8], time: f32) -> Buffer {
    let w = img.width as usize;
    let block = p[0].round().clamp(4.0, 128.0) as usize;
    let damage = p[1].clamp(0.0, 1.0);
    let every = p[2].max(0.05);
    let (grey, smear, seed) = (p[3].clamp(0.0, 1.0), p[4].round() as isize, p[5] as u32);
    let epoch = (time / every).floor() as i64;
    let phase = (time / every).fract();
    let frame = (time * 30.0).floor() as i64;
    let prev = same_size(img, prev);
    let bw = w.div_ceil(block);
    let mut out = img.clone();
    out.pixels.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let b = (y / block * bw + x / block) as i64;
            // Damage grows through each keyframe interval, then resets.
            if hash01(b * 7919 + epoch, seed) >= damage * phase.sqrt() {
                continue;
            }
            let kind = hash01(b * 31 + epoch, seed ^ 0xA5);
            let o = x * 4;
            let px: [u8; 4] = if kind < grey {
                [128, 128, 128, 255]
            } else if let Some(pv) = prev {
                // Freeze / smear the last frame's pixels for this block.
                let dx = (hash01(b + frame, seed ^ 3) * 2.0 - 1.0) * smear as f32;
                let sx = (x as isize + dx as isize).clamp(0, w as isize - 1) as usize;
                let i = (y * w + sx) * 4;
                [pv.pixels[i], pv.pixels[i + 1], pv.pixels[i + 2], 255]
            } else {
                // No history (a still): repeat the block to the left.
                let sx = x.saturating_sub(block);
                let i = (y * w + sx) * 4;
                [img.pixels[i], img.pixels[i + 1], img.pixels[i + 2], 255]
            };
            row[o..o + 4].copy_from_slice(&px);
        }
    });
    out
}

// ---------------------------------------------------------------------
// Bit Rot (real JPEG bytes with flipped bits)
// ---------------------------------------------------------------------

/// p: quality (5..95), bit flips, seed, new damage every frame (0/1).
pub fn bit_rot(img: &Buffer, prev: Option<&Buffer>, p: &[f32; 8], time: f32) -> Buffer {
    use image::codecs::jpeg::JpegEncoder;
    let (w, h) = (img.width, img.height);
    let rgb: Vec<u8> = img.pixels.chunks_exact(4).flat_map(|c| [c[0], c[1], c[2]]).collect();
    let mut bytes = Vec::new();
    let quality = p[0].round().clamp(1.0, 100.0) as u8;
    if JpegEncoder::new_with_quality(&mut bytes, quality)
        .encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
        .is_err()
    {
        return img.clone();
    }
    // Only touch the entropy-coded data after the start-of-scan marker, so
    // the size and tables survive and something still decodes.
    let start = bytes.windows(2).position(|m| m == [0xFF, 0xDA]).map(|i| i + 20).unwrap_or(bytes.len());
    let end = bytes.len().saturating_sub(2);
    let flips = p[1].round().max(0.0) as i64;
    let salt = if p[3] > 0.5 { (time * 30.0).floor() as i64 } else { 0 };
    if end > start {
        for k in 0..flips {
            let pos = start + (hash01(k * 2 + salt * 100_003, p[2] as u32) * (end - start) as f32) as usize;
            let bit = (hash01(k * 2 + 1 + salt * 100_003, p[2] as u32) * 8.0) as u8 & 7;
            if pos < end && bytes[pos] != 0xFF {
                let v = bytes[pos] ^ (1 << bit);
                // Never create a marker (0xFF) by accident.
                if v != 0xFF {
                    bytes[pos] = v;
                }
            }
        }
    }
    let decoded = std::panic::catch_unwind(|| image::load_from_memory_with_format(&bytes, image::ImageFormat::Jpeg));
    match decoded {
        Ok(Ok(d)) if d.width() == w && d.height() == h => Buffer::from_dynamic_image(&d),
        _ => same_size(img, prev).cloned().unwrap_or_else(|| img.clone()),
    }
}

// ---------------------------------------------------------------------
// Interlace
// ---------------------------------------------------------------------

/// p: mode (0 combing, 1 dropped field, 2 swapped fields, 3 field shift),
/// field (0/1), shift (px), strength.
pub fn interlace(img: &Buffer, prev_src: Option<&Buffer>, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width as usize, img.height as usize);
    let mode = p[0].round() as i32;
    let field = p[1].round() as usize & 1;
    let shift = p[2].round() as isize;
    let other = same_size(img, prev_src).unwrap_or(img);
    let row_px = |b: &Buffer, y: usize, x: usize| -> [u8; 4] {
        let sx = (x as isize - shift).clamp(0, w as isize - 1) as usize;
        let i = (y.min(h - 1) * w + sx) * 4;
        [b.pixels[i], b.pixels[i + 1], b.pixels[i + 2], b.pixels[i + 3]]
    };
    let mut out = img.clone();
    out.pixels.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        if y & 1 != field && mode != 2 {
            return;
        }
        for x in 0..w {
            let px = match mode {
                0 => row_px(other, y, x),
                1 => row_px(img, y.saturating_sub(1), x + shift.max(0) as usize),
                2 => row_px(img, y ^ 1, x + shift.max(0) as usize),
                _ => row_px(img, y, x),
            };
            row[x * 4..x * 4 + 4].copy_from_slice(&px);
        }
    });
    mix(img, &out, p[3].clamp(0.0, 1.0))
}

// ---------------------------------------------------------------------
// Aliasing / moire
// ---------------------------------------------------------------------

/// p: factor, grid angle, phase x, phase y. Point-samples a coarse
/// (optionally rotated) grid with no filtering, so fine detail aliases.
pub fn aliasing(img: &Buffer, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width as usize, img.height as usize);
    let f = p[0].max(1.0);
    let a = p[1].to_radians();
    let (ca, sa) = (a.cos(), a.sin());
    let (px, py) = (p[2] * f, p[3] * f);
    let mut out = img.clone();
    out.pixels.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let (fx, fy) = (x as f32, y as f32);
            let (u, v) = (fx * ca + fy * sa, -fx * sa + fy * ca);
            let (cu, cv) = (((u - px) / f).floor() * f + px, ((v - py) / f).floor() * f + py);
            let sx = (cu * ca - cv * sa).round().clamp(0.0, (w - 1) as f32) as usize;
            let sy = (cu * sa + cv * ca).round().clamp(0.0, (h - 1) as f32) as usize;
            let i = (sy * w + sx) * 4;
            row[x * 4..x * 4 + 4].copy_from_slice(&img.pixels[i..i + 4]);
        }
    });
    out
}

// ---------------------------------------------------------------------
// Stipple
// ---------------------------------------------------------------------

/// p: spacing (px), dot size (px), contrast, seed, white dots on black (0/1),
/// keep colour (0/1). Points follow the R2 low-discrepancy sequence, which
/// spreads evenly (blue-noise-like) with no clumps.
pub fn stipple(img: &Buffer, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width as usize, img.height as usize);
    let spacing = p[0].max(1.0);
    let r = p[1].max(0.3);
    let contrast = p[2].max(0.05);
    let seed = p[3] as u32;
    let invert = p[4] > 0.5;
    let colour = p[5] > 0.5;
    let (bg, ink) = if invert { (0u8, 255u8) } else { (255u8, 0u8) };
    let mut out = Buffer::new(w as u32, h as u32);
    for px in out.pixels.chunks_exact_mut(4) {
        px.copy_from_slice(&[bg, bg, bg, 255]);
    }
    let count = ((w * h) as f32 / (spacing * spacing) * 2.0) as i64;
    let (a1, a2) = (0.754_877_7_f64, 0.569_840_3_f64);
    let off = hash01(1, seed) as f64;
    let ri = r.ceil() as isize;
    for i in 0..count {
        let fx = ((off + a1 * i as f64).fract() * w as f64) as usize;
        let fy = ((off * 0.37 + a2 * i as f64).fract() * h as f64) as usize;
        let s = (fy * w + fx) * 4;
        let l = luma(&img.pixels[s..s + 4]);
        let dark = if invert { l } else { 1.0 - l };
        let prob = ((dark - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
        if hash01(i, seed) >= prob {
            continue;
        }
        let c = if colour { [img.pixels[s], img.pixels[s + 1], img.pixels[s + 2]] } else { [ink, ink, ink] };
        for dy in -ri..=ri {
            for dx in -ri..=ri {
                if (dx * dx + dy * dy) as f32 > r * r {
                    continue;
                }
                let (x, y) = (fx as isize + dx, fy as isize + dy);
                if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
                    continue;
                }
                let o = (y as usize * w + x as usize) * 4;
                out.pixels[o..o + 3].copy_from_slice(&c);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------
// Depth from Motion
// ---------------------------------------------------------------------

/// p: memory (0..0.99), blur (px), gain, invert. Areas that move a lot
/// read as "near" (white). A guess from motion, not real depth.
pub fn depth_from_motion(
    img: &Buffer,
    prev_src: Option<&Buffer>,
    prev: Option<&Buffer>,
    p: &[f32; 8],
    blur: &dyn Fn(&Buffer, u32) -> Buffer,
) -> Buffer {
    let (w, h) = (img.width, img.height);
    let (memory, radius, gain, invert) = (p[0].clamp(0.0, 0.99), p[1].max(0.0) as u32, p[2], p[3] > 0.5);
    let Some(ps) = same_size(img, prev_src) else {
        return same_size(img, prev).cloned().unwrap_or_else(|| gray(w, h, &vec![0.0; (w * h) as usize]));
    };
    let diff: Vec<f32> = img
        .pixels
        .par_chunks(4)
        .zip(ps.pixels.par_chunks(4))
        .map(|(a, b)| ((luma(a) - luma(b)).abs() * gain).min(1.0))
        .collect();
    let mut d = gray(w, h, &diff);
    if radius > 0 {
        d = blur(&blur(&d, radius), radius);
    }
    // Blend with last frame's depth (un-inverting it first if needed).
    let last = same_size(img, prev);
    let out: Vec<f32> = d
        .pixels
        .par_chunks(4)
        .enumerate()
        .map(|(i, px)| {
            let now = px[0] as f32 / 255.0;
            let old = last
                .map(|b| {
                    let v = b.pixels[i * 4] as f32 / 255.0;
                    if invert {
                        1.0 - v
                    } else {
                        v
                    }
                })
                .unwrap_or(now);
            let v = old * memory + now * (1.0 - memory);
            if invert {
                1.0 - v
            } else {
                v
            }
        })
        .collect();
    gray(w, h, &out)
}

// ---------------------------------------------------------------------
// Custom Kernel (error diffusion or convolution) and Threshold Map
// ---------------------------------------------------------------------

/// Parse rows of numbers ("/" or new lines between rows). `*` marks the
/// current pixel. Returns (grid, origin row, origin col).
pub fn parse_grid(text: &str) -> (Vec<Vec<f32>>, usize, usize) {
    let mut rows = Vec::new();
    let mut origin = None;
    for line in text.split(['\n', '/']) {
        let mut row = Vec::new();
        for tok in line.split(|c: char| c.is_whitespace() || c == ',').filter(|t| !t.is_empty()) {
            if tok == "*" || tok == "X" || tok == "x" {
                origin = Some((rows.len(), row.len()));
                row.push(0.0);
            } else if let Ok(v) = tok.parse::<f32>() {
                row.push(v);
            }
        }
        if !row.is_empty() {
            rows.push(row);
        }
    }
    let (or, oc) = origin.unwrap_or((rows.len() / 2, rows.first().map(|r| r.len() / 2).unwrap_or(0)));
    (rows, or, oc)
}

pub const DEFAULT_KERNEL: &str = "0 0 * 7 5\n3 5 7 5 3\n1 3 5 3 1";

/// p: mode (0 error diffusion, 1 convolution), levels, serpentine, colour,
/// strength. Text: the kernel.
pub fn custom_kernel(img: &Buffer, text: &str, p: &[f32; 8]) -> Buffer {
    let (w, h) = (img.width as usize, img.height as usize);
    let (grid, or, oc) = parse_grid(text);
    if grid.is_empty() {
        return img.clone();
    }
    let strength = p[4];
    if p[0] > 0.5 {
        // Convolution.
        let sum: f32 = grid.iter().flatten().sum();
        let norm = if sum.abs() > 1e-6 { sum } else { 1.0 };
        let mut out = img.clone();
        out.pixels.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let mut acc = [0.0f32; 3];
                for (gy, r) in grid.iter().enumerate() {
                    for (gx, &k) in r.iter().enumerate() {
                        let sx = (x as isize + gx as isize - oc as isize).clamp(0, w as isize - 1) as usize;
                        let sy = (y as isize + gy as isize - or as isize).clamp(0, h as isize - 1) as usize;
                        let i = (sy * w + sx) * 4;
                        for c in 0..3 {
                            acc[c] += k * img.pixels[i + c] as f32;
                        }
                    }
                }
                let i = (y * w + x) * 4;
                for c in 0..3 {
                    let v = acc[c] / norm;
                    let o = img.pixels[i + c] as f32;
                    row[x * 4 + c] = (o + (v - o) * strength).round().clamp(0.0, 255.0) as u8;
                }
            }
        });
        return out;
    }
    // Error diffusion: weights after the `*` on its row and on rows below.
    let mut taps: Vec<(isize, isize, f32)> = Vec::new();
    for (gy, r) in grid.iter().enumerate() {
        for (gx, &k) in r.iter().enumerate() {
            let (dy, dx) = (gy as isize - or as isize, gx as isize - oc as isize);
            if k != 0.0 && (dy > 0 || (dy == 0 && dx > 0)) {
                taps.push((dx, dy, k));
            }
        }
    }
    let total: f32 = taps.iter().map(|t| t.2).sum::<f32>().max(1e-6);
    let levels = p[1].round().clamp(2.0, 256.0);
    let serp = p[2] > 0.5;
    let colour = p[3] > 0.5;
    let chans = if colour { 3 } else { 1 };
    let mut v: Vec<f32> = Vec::with_capacity(w * h * chans);
    for px in img.pixels.chunks_exact(4) {
        if colour {
            v.extend([px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0]);
        } else {
            v.push(luma(px));
        }
    }
    let q = levels - 1.0;
    let scale = if strength > 0.0 { strength } else { 1.0 };
    for y in 0..h {
        let rev = serp && y % 2 == 1;
        for xi in 0..w {
            let x = if rev { w - 1 - xi } else { xi };
            for c in 0..chans {
                let i = (y * w + x) * chans + c;
                let old = v[i];
                let new = (old * q).round().clamp(0.0, q) / q;
                v[i] = new;
                let e = (old - new) * scale / total;
                for &(dx, dy, k) in &taps {
                    let dx = if rev { -dx } else { dx };
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx >= 0 && nx < w as isize && ny < h as isize {
                        v[(ny as usize * w + nx as usize) * chans + c] += e * k;
                    }
                }
            }
        }
    }
    let mut out = img.clone();
    for (i, o) in out.pixels.chunks_exact_mut(4).enumerate() {
        for c in 0..3 {
            let s = if colour { v[i * 3 + c] } else { v[i] };
            o[c] = (s.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    out
}

pub const DEFAULT_THRESHOLD_MAP: &str = "0 8 2 10\n12 4 14 6\n3 11 1 9\n15 7 13 5";

/// p: levels, scale (px per cell), colour. Text: the tile (any numbers;
/// ranked low to high).
pub fn threshold_map(img: &Buffer, text: &str, p: &[f32; 8]) -> Buffer {
    let (grid, _, _) = parse_grid(text);
    let rows = grid.len();
    let cols = grid.iter().map(|r| r.len()).max().unwrap_or(0);
    if rows == 0 || cols == 0 {
        return img.clone();
    }
    let mut vals: Vec<f32> = grid.iter().flat_map(|r| (0..cols).map(move |c| r.get(c).copied().unwrap_or(0.0))).collect();
    let (lo, hi) = vals.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    let span = (hi - lo).max(1e-6);
    for v in vals.iter_mut() {
        *v = ((*v - lo) / span * (rows * cols - 1) as f32 + 0.5) / (rows * cols) as f32;
    }
    let w = img.width as usize;
    let q = p[0].round().clamp(2.0, 256.0) - 1.0;
    let s = p[1].round().max(1.0) as usize;
    let colour = p[2] > 0.5;
    let mut out = img.clone();
    out.pixels.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let t = vals[(y / s % rows) * cols + (x / s % cols)] - 0.5;
            let o = x * 4;
            let l = luma(&row[o..o + 4]);
            for c in 0..3 {
                let v = if colour { row[o + c] as f32 / 255.0 } else { l };
                row[o + c] = (((v * q + t).round().clamp(0.0, q) / q) * 255.0) as u8;
            }
        }
    });
    out
}

// ---------------------------------------------------------------------
// "Apply to" recombine: keep one component of the processed image.
// ---------------------------------------------------------------------

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.max(0.0).powf(1.0 / 2.4) - 0.055
    }
}

fn to_oklab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let (r, g, b) = (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b));
    let l = (0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_99 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

fn from_oklab(c: [f32; 3]) -> [f32; 3] {
    let l = c[0] + 0.396_337_78 * c[1] + 0.215_803_76 * c[2];
    let m = c[0] - 0.105_561_346 * c[1] - 0.063_854_17 * c[2];
    let s = c[0] - 0.089_484_18 * c[1] - 1.291_485_5 * c[2];
    let (l, m, s) = (l * l * l, m * m * m, s * s * s);
    [
        linear_to_srgb(4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s),
        linear_to_srgb(-1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s),
        linear_to_srgb(-0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s),
    ]
}

fn to_hsv(r: f32, g: f32, b: f32) -> [f32; 3] {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    let h = if d < 1e-6 {
        0.0
    } else if mx == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if mx == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    [h / 6.0, if mx > 1e-6 { d / mx } else { 0.0 }, mx]
}

fn from_hsv(c: [f32; 3]) -> [f32; 3] {
    let (h, s, v) = (c[0].rem_euclid(1.0) * 6.0, c[1], c[2]);
    let i = h.floor();
    let f = h - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    match i as i32 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// Labels for the "Apply to" choice (index = mode).
pub const APPLY_TO: [&str; 5] = [
    "Everything",
    "Brightness only (YCbCr)",
    "Lightness only (OKLab)",
    "Value only (HSV)",
    "Colour only (keep brightness)",
];

/// `processed` is the node's normal output, `original` its input. Keeps
/// the chosen component from `processed` and the rest from `original`.
pub fn recombine(processed: &Buffer, original: &Buffer, mode: u8) -> Buffer {
    if mode == 0 || processed.width != original.width || processed.height != original.height {
        return processed.clone();
    }
    let mut out = processed.clone();
    out.pixels.par_chunks_mut(4).zip(original.pixels.par_chunks(4)).for_each(|(o, s)| {
        let f = |v: u8| v as f32 / 255.0;
        let (pr, pg, pb) = (f(o[0]), f(o[1]), f(o[2]));
        let (sr, sg, sb) = (f(s[0]), f(s[1]), f(s[2]));
        let c = match mode {
            1 | 4 => {
                let p = to_ycc(pr * 255.0, pg * 255.0, pb * 255.0);
                let q = to_ycc(sr * 255.0, sg * 255.0, sb * 255.0);
                let r = if mode == 1 { from_ycc(p[0], q[1], q[2]) } else { from_ycc(q[0], p[1], p[2]) };
                [r[0] / 255.0, r[1] / 255.0, r[2] / 255.0]
            }
            2 => {
                let p = to_oklab(pr, pg, pb);
                let q = to_oklab(sr, sg, sb);
                from_oklab([p[0], q[1], q[2]])
            }
            _ => {
                let p = to_hsv(pr, pg, pb);
                let q = to_hsv(sr, sg, sb);
                from_hsv([q[0], q[1], p[2]])
            }
        };
        for k in 0..3 {
            o[k] = (c[k].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    });
    out
}

/// Error-diffusion working space for a 0..1 grey value:
/// 0 sRGB (as is), 1 linear light, 2 CIE L*, 3 OKLab L.
pub fn tone_space(v: f32, space: u8) -> f32 {
    match space {
        1 => srgb_to_linear(v),
        2 => {
            let y = srgb_to_linear(v);
            let f = if y > 0.008_856 { y.cbrt() } else { 7.787 * y + 16.0 / 116.0 };
            (116.0 * f - 16.0) / 100.0
        }
        3 => srgb_to_linear(v).cbrt(),
        _ => v,
    }
}

// ---------------------------------------------------------------------
// Extensions of existing nodes (used when their extra settings are on).
// ---------------------------------------------------------------------

/// Voronoi Cells with outlines and detail-adaptive cells. `adaptive` (0..1)
/// puts more cells where the picture has detail.
pub fn voronoi_ex(img: &Buffer, cells: u32, seed: u32, outline: f32, adaptive: f32) -> Buffer {
    let (w, h) = (img.width as usize, img.height as usize);
    let n = cells.max(1) as usize;
    // Detail = local brightness change.
    let l: Vec<f32> = img.pixels.chunks_exact(4).map(luma).collect();
    let detail = |x: usize, y: usize| -> f32 {
        let i = y * w + x;
        let dx = (l[i] - l[y * w + (x + 1).min(w - 1)]).abs();
        let dy = (l[i] - l[(y + 1).min(h - 1) * w + x]).abs();
        ((dx + dy) * 6.0).min(1.0)
    };
    let mut seeds: Vec<(f32, f32)> = Vec::with_capacity(n);
    let mut k = 0i64;
    while seeds.len() < n && k < n as i64 * 40 {
        let x = hash01(k * 2, seed) * w as f32;
        let y = hash01(k * 2 + 1, seed) * h as f32;
        k += 1;
        let keep = 1.0 - adaptive.clamp(0.0, 1.0) * (1.0 - detail(x as usize, y as usize));
        if hash01(k * 7 + 3, seed ^ 0x55) < keep {
            seeds.push((x, y));
        }
    }
    if seeds.is_empty() {
        return img.clone();
    }
    // Bin seeds on a grid so each pixel only checks nearby ones.
    let cell = ((w * h) as f32 / seeds.len() as f32).sqrt().max(1.0) * 1.5;
    let (gw, gh) = ((w as f32 / cell).ceil() as usize + 1, (h as f32 / cell).ceil() as usize + 1);
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); gw * gh];
    for (i, &(x, y)) in seeds.iter().enumerate() {
        bins[(y / cell) as usize * gw + (x / cell) as usize].push(i);
    }
    let nearest = |x: usize, y: usize| -> usize {
        let (bx, by) = ((x as f32 / cell) as isize, (y as f32 / cell) as isize);
        let mut best = (f32::MAX, 0usize);
        let mut r = 1isize;
        loop {
            for yy in (by - r).max(0)..=(by + r).min(gh as isize - 1) {
                for xx in (bx - r).max(0)..=(bx + r).min(gw as isize - 1) {
                    for &i in &bins[yy as usize * gw + xx as usize] {
                        let (sx, sy) = seeds[i];
                        let d = (sx - x as f32).powi(2) + (sy - y as f32).powi(2);
                        if d < best.0 {
                            best = (d, i);
                        }
                    }
                }
            }
            if best.0 < f32::MAX || r > gw.max(gh) as isize {
                return best.1;
            }
            r += 1;
        }
    };
    let owner: Vec<usize> = (0..w * h).into_par_iter().map(|i| nearest(i % w, i / w)).collect();
    // Average colour per cell.
    let mut sum = vec![[0.0f32; 4]; seeds.len()];
    for (i, px) in img.pixels.chunks_exact(4).enumerate() {
        let s = &mut sum[owner[i]];
        for c in 0..3 {
            s[c] += px[c] as f32;
        }
        s[3] += 1.0;
    }
    let t = outline.max(0.0).round() as usize;
    let mut out = img.clone();
    out.pixels.par_chunks_mut(4).enumerate().for_each(|(i, o)| {
        let (x, y) = (i % w, i / w);
        let me = owner[i];
        let edge = t > 0
            && (owner[y * w + (x + t).min(w - 1)] != me || owner[(y + t).min(h - 1) * w + x] != me);
        if edge {
            o[0] = 0;
            o[1] = 0;
            o[2] = 0;
        } else {
            let s = sum[me];
            for c in 0..3 {
                o[c] = (s[c] / s[3].max(1.0)).round() as u8;
            }
        }
    });
    out
}

/// Generalised Kuwahara with 8 round sectors, blended by how smooth each
/// sector is: softer and more painterly than the 4-square version.
pub fn kuwahara8(img: &Buffer, radius: u32) -> Buffer {
    let (w, h) = (img.width as i32, img.height as i32);
    let r = radius.max(1) as i32;
    let mut taps: Vec<(i32, i32, usize)> = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy > r * r {
                continue;
            }
            let a = (dy as f32).atan2(dx as f32);
            let sector = (((a + std::f32::consts::PI) / std::f32::consts::TAU * 8.0) as usize).min(7);
            taps.push((dx, dy, sector));
        }
    }
    let mut out = img.clone();
    out.pixels.par_chunks_mut(w as usize * 4).enumerate().for_each(|(y, row)| {
        let y = y as i32;
        for x in 0..w {
            let mut m = [[0.0f32; 3]; 8];
            let mut m2 = [0.0f32; 8];
            let mut n = [0.0f32; 8];
            for &(dx, dy, s) in &taps {
                let sx = (x + dx).clamp(0, w - 1);
                let sy = (y + dy).clamp(0, h - 1);
                let i = ((sy * w + sx) * 4) as usize;
                let px = &img.pixels[i..i + 4];
                for c in 0..3 {
                    m[s][c] += px[c] as f32;
                }
                let l = luma(px) * 255.0;
                m2[s] += l * l;
                n[s] += 1.0;
            }
            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            for s in 0..8 {
                if n[s] == 0.0 {
                    continue;
                }
                let mean = [m[s][0] / n[s], m[s][1] / n[s], m[s][2] / n[s]];
                let ml = 0.299 * mean[0] + 0.587 * mean[1] + 0.114 * mean[2];
                let var = (m2[s] / n[s] - ml * ml).max(0.0);
                let wgt = 1.0 / (1.0 + var / 64.0).powi(4);
                for c in 0..3 {
                    acc[c] += mean[c] * wgt;
                }
                wsum += wgt;
            }
            let o = (x * 4) as usize;
            for c in 0..3 {
                row[o + c] = (acc[c] / wsum.max(1e-6)).round().clamp(0.0, 255.0) as u8;
            }
        }
    });
    out
}

/// ASCII art with your own characters (ordered automatically from light
/// to dark by how much ink each glyph has). `colour` keeps the picture's
/// colour for the characters.
pub fn ascii_custom(img: &Buffer, cell: u32, invert: bool, chars: &str, colour: bool) -> Buffer {
    let (w, h) = (img.width, img.height);
    let cell = cell.max(4);
    let mut ramp: Vec<(u32, &'static [u8; 7])> = chars
        .chars()
        .filter_map(|c| crate::dither::fx::glyph(c))
        .map(|g| (g.iter().map(|r| r.count_ones()).sum::<u32>(), g))
        .collect();
    ramp.sort_by_key(|r| r.0);
    ramp.dedup_by_key(|r| r.1.as_ptr() as usize);
    if ramp.is_empty() {
        return img.clone();
    }
    let (bg, fg) = if invert { (0u8, 255u8) } else { (255u8, 0u8) };
    let mut out = Buffer::new(w, h);
    for p in out.pixels.chunks_exact_mut(4) {
        p.copy_from_slice(&[bg, bg, bg, 255]);
    }
    let mut cy = 0;
    while cy < h {
        let mut cx = 0;
        while cx < w {
            let (mut dark, mut n, mut col) = (0.0f32, 0.0f32, [0.0f32; 3]);
            for yy in cy..(cy + cell).min(h) {
                for xx in cx..(cx + cell).min(w) {
                    let i = ((yy * w + xx) * 4) as usize;
                    dark += 1.0 - luma(&img.pixels[i..i + 4]);
                    for c in 0..3 {
                        col[c] += img.pixels[i + c] as f32;
                    }
                    n += 1.0;
                }
            }
            let mut dark = dark / n.max(1.0);
            if invert {
                dark = 1.0 - dark;
            }
            let g = ramp[((dark * ramp.len() as f32) as usize).min(ramp.len() - 1)].1;
            let ink = if colour { col.map(|v| (v / n.max(1.0)) as u8) } else { [fg, fg, fg] };
            for yy in 0..cell {
                for xx in 0..cell {
                    let (px, py) = (cx + xx, cy + yy);
                    if px >= w || py >= h {
                        continue;
                    }
                    let (gx, gy) = ((xx * 5 / cell).min(4), (yy * 7 / cell).min(6));
                    if (g[gy as usize] >> (4 - gx)) & 1 == 1 {
                        let o = ((py * w + px) * 4) as usize;
                        out.pixels[o..o + 3].copy_from_slice(&ink);
                    }
                }
            }
            cx += cell;
        }
        cy += cell;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(w: u32, h: u32) -> Buffer {
        let mut b = Buffer::new(w, h);
        for (i, p) in b.pixels.chunks_mut(4).enumerate() {
            let x = (i % w as usize) as u8;
            let y = (i / w as usize) as u8;
            p.copy_from_slice(&[x.wrapping_mul(7), y.wrapping_mul(5), x ^ y, 255]);
        }
        b
    }

    #[test]
    fn dct_at_max_quality_is_close() {
        let img = ramp(24, 16);
        let mut p = [0.0f32; 8];
        p[0] = 100.0;
        let out = dct_crush(&img, &p);
        let err: i32 = img.pixels.iter().zip(&out.pixels).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap();
        assert!(err <= 6, "max error {err}");
    }

    #[test]
    fn haar_without_quantisation_is_lossless() {
        let img = ramp(32, 16);
        let mut pl = ycc_planes(&img);
        let before = pl[0].clone();
        haar(&mut pl[0], 32, 16, 3, 1e-9);
        let err = before.iter().zip(&pl[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 0.01, "{err}");
    }

    #[test]
    fn floyd_steinberg_kernel_parses() {
        let (g, r, c) = parse_grid("* 7 / 3 5 1");
        assert_eq!((r, c), (0, 0));
        assert_eq!(g.len(), 2);
    }

    #[test]
    fn recombine_everything_is_processed() {
        let a = ramp(8, 8);
        let b = Buffer::new(8, 8);
        assert_eq!(recombine(&a, &b, 0).pixels, a.pixels);
    }

    #[test]
    fn all_extra_effects_keep_size() {
        let img = ramp(40, 30);
        let p = [2.0, 0.5, 2.0, 0.5, 3.0, 1.0, 1.0, 0.0];
        for out in [
            chroma_subsample(&img, &p),
            dct_crush(&img, &[30.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0, 0.0]),
            wavelet_crush(&img, &p),
            stream_damage(&img, Some(&img), &[8.0, 0.9, 1.0, 0.3, 4.0, 1.0, 0.0, 0.0], 0.7),
            bit_rot(&img, None, &[40.0, 20.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0),
            interlace(&img, Some(&img), &[0.0, 1.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            aliasing(&img, &[4.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            stipple(&img, &[4.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            custom_kernel(&img, DEFAULT_KERNEL, &[0.0, 2.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            custom_kernel(&img, "1 1 1\n1 1 1\n1 1 1", &[1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            threshold_map(&img, DEFAULT_THRESHOLD_MAP, &[2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            voronoi_ex(&img, 20, 3, 1.0, 0.5),
            kuwahara8(&img, 3),
            ascii_custom(&img, 6, false, " .:-=+*#%@", true),
        ] {
            assert_eq!((out.width, out.height), (40, 30));
        }
    }
}
