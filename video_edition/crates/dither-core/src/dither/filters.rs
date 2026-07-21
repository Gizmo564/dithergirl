//! General-purpose image filters, as opposed to the dithering/quantizing
//! algorithms elsewhere in this module. These exist so the node graph
//! can do useful non-dithering work in the same chain -- blur before a
//! dither step to cut down noise, edge-detect to drive a Duotone mask,
//! adjust brightness/contrast/gamma/hue before quantizing, etc. All
//! operate on full RGBA `Buffer`s (not the grayscale-only signal the
//! dither algorithms use) so they can sit anywhere in a graph.
//!
//! Every function here is a plain per-pixel or small-neighborhood loop,
//! same style as `glitch.rs` and `color.rs` -- no new dependencies,
//! nothing that needs verifying against an unfamiliar crate API.

use crate::Buffer;
use serde::{Deserialize, Serialize};

fn get_px(buf: &Buffer, x: i32, y: i32) -> [f32; 4] {
    let x = x.clamp(0, buf.width as i32 - 1) as u32;
    let y = y.clamp(0, buf.height as i32 - 1) as u32;
    let o = ((y * buf.width + x) * 4) as usize;
    [
        buf.pixels[o] as f32 / 255.0,
        buf.pixels[o + 1] as f32 / 255.0,
        buf.pixels[o + 2] as f32 / 255.0,
        buf.pixels[o + 3] as f32 / 255.0,
    ]
}

fn set_px(buf: &mut Buffer, x: u32, y: u32, c: [f32; 4]) {
    let o = ((y * buf.width + x) * 4) as usize;
    buf.pixels[o] = (c[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    buf.pixels[o + 1] = (c[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    buf.pixels[o + 2] = (c[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    buf.pixels[o + 3] = (c[3].clamp(0.0, 1.0) * 255.0).round() as u8;
}

/// Separable box blur, `radius` pixels in each direction (radius 2
/// averages a 5x5 neighborhood). Two 1D passes rather than one 2D pass:
/// O(w*h*radius) instead of O(w*h*radius^2).
pub fn box_blur(buf: &Buffer, radius: u32) -> Buffer {
    if radius == 0 {
        return buf.clone();
    }
    let (w, h) = (buf.width, buf.height);
    let r = radius as i32;
    let n = (2 * r + 1) as f32;

    let mut mid = Buffer::new(w, h);
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let mut sum = [0.0f32; 4];
            for dx in -r..=r {
                let p = get_px(buf, x + dx, y);
                for c in 0..4 {
                    sum[c] += p[c];
                }
            }
            set_px(&mut mid, x as u32, y as u32, [sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n]);
        }
    }

    let mut out = Buffer::new(w, h);
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let mut sum = [0.0f32; 4];
            for dy in -r..=r {
                let p = get_px(&mid, x, y + dy);
                for c in 0..4 {
                    sum[c] += p[c];
                }
            }
            set_px(&mut out, x as u32, y as u32, [sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n]);
        }
    }
    out
}

/// Unsharp-mask sharpen: `out = orig + amount * (orig - blurred)`.
pub fn sharpen(buf: &Buffer, amount: f32, radius: u32, mod_amount: Modulation) -> Buffer {
    let blurred = box_blur(buf, radius.max(1));
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let o = get_px(buf, x as i32, y as i32);
            let b = get_px(&blurred, x as i32, y as i32);
            let local_amount = match mod_amount {
                Some((m, mw, mh)) => amount * sample_modulation(m, mw, mh, x, y, w, h),
                None => amount,
            };
            let mut c = [0.0f32; 4];
            for i in 0..3 {
                c[i] = o[i] + local_amount * (o[i] - b[i]);
            }
            c[3] = o[3];
            set_px(&mut out, x, y, c);
        }
    }
    out
}

/// Sobel edge-magnitude detector, output as a grayscale image (white =
/// strong edge, black = flat area). A common pre-step for dithering just
/// the outlines of an image, or for driving a Duotone mask.
pub fn edge_detect(buf: &Buffer) -> Buffer {
    let gray = buf.to_grayscale_f32();
    let (w, h) = (buf.width, buf.height);
    let get = |x: i32, y: i32| -> f32 {
        let x = x.clamp(0, w as i32 - 1) as u32;
        let y = y.clamp(0, h as i32 - 1) as u32;
        gray[(y * w + x) as usize]
    };
    let mut out = vec![0.0f32; (w * h) as usize];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let gx = -get(x - 1, y - 1) - 2.0 * get(x - 1, y) - get(x - 1, y + 1) + get(x + 1, y - 1)
                + 2.0 * get(x + 1, y)
                + get(x + 1, y + 1);
            let gy = -get(x - 1, y - 1) - 2.0 * get(x, y - 1) - get(x + 1, y - 1) + get(x - 1, y + 1)
                + 2.0 * get(x, y + 1)
                + get(x + 1, y + 1);
            let mag = (gx * gx + gy * gy).sqrt().clamp(0.0, 1.0);
            out[(y * w as i32 + x) as usize] = mag;
        }
    }
    Buffer::from_luma_f32(w, h, &out)
}

type Modulation<'a> = Option<(&'a [f32], u32, u32)>;

/// Brightness (additive, roughly `-1.0..=1.0`) and contrast
/// (multiplicative around mid-gray, `1.0` = no change) in one pass.
/// `mod_brightness`/`mod_contrast` are optional per-pixel modulation
/// fields (see `sample_modulation`) that each scale their own
/// parameter; `None` reproduces the exact old uniform behavior.
pub fn brightness_contrast(buf: &Buffer, brightness: f32, contrast: f32, mod_brightness: Modulation, mod_contrast: Modulation) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = get_px(buf, x as i32, y as i32);
            let local_brightness = match mod_brightness {
                Some((m, mw, mh)) => brightness * sample_modulation(m, mw, mh, x, y, w, h),
                None => brightness,
            };
            let local_contrast = match mod_contrast {
                Some((m, mw, mh)) => contrast * sample_modulation(m, mw, mh, x, y, w, h),
                None => contrast,
            };
            let mut c = [0.0f32; 4];
            for i in 0..3 {
                c[i] = (p[i] - 0.5) * local_contrast + 0.5 + local_brightness;
            }
            c[3] = p[3];
            set_px(&mut out, x, y, c);
        }
    }
    out
}

/// Per-channel gamma correction: `out = in ^ (1 / gamma)`. `modulation`
/// is an optional per-pixel field that scales `gamma_value`; `None`
/// reproduces the exact old uniform behavior.
pub fn gamma(buf: &Buffer, gamma_value: f32, modulation: Modulation) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let local_gamma = match modulation {
                Some((m, mw, mh)) => gamma_value * sample_modulation(m, mw, mh, x, y, w, h),
                None => gamma_value,
            };
            let inv = 1.0 / local_gamma.max(0.01);
            let p = get_px(buf, x as i32, y as i32);
            let mut c = [0.0f32; 4];
            for i in 0..3 {
                c[i] = p[i].max(0.0).powf(inv);
            }
            c[3] = p[3];
            set_px(&mut out, x, y, c);
        }
    }
    out
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let h = if delta.abs() < 1e-6 {
        0.0
    } else if max == r {
        60.0 * (((g - b) / delta).rem_euclid(6.0))
    } else if max == g {
        60.0 * ((b - r) / delta + 2.0)
    } else {
        60.0 * ((r - g) / delta + 4.0)
    };
    let s = if max <= 0.0 { 0.0 } else { delta / max };
    (h, s, max)
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let h = h.rem_euclid(360.0);
    let c = v * s;
    let hp = h / 60.0;
    let x = c * (1.0 - (hp.rem_euclid(2.0) - 1.0).abs());
    let (r1, g1, b1) = match hp as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = v - c;
    (r1 + m, g1 + m, b1 + m)
}

/// Adjust hue (degrees offset), saturation (multiplier), and
/// value/brightness (multiplier) in HSV space.
pub fn hsv_adjust(
    buf: &Buffer,
    hue_shift: f32,
    sat_mul: f32,
    val_mul: f32,
    mod_hue: Modulation,
    mod_sat: Modulation,
    mod_val: Modulation,
) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = get_px(buf, x as i32, y as i32);
            let (hh, s, v) = rgb_to_hsv(p[0], p[1], p[2]);
            let local_hue = match mod_hue {
                Some((m, mw, mh)) => hue_shift * sample_modulation(m, mw, mh, x, y, w, h),
                None => hue_shift,
            };
            let local_sat = match mod_sat {
                Some((m, mw, mh)) => sat_mul * sample_modulation(m, mw, mh, x, y, w, h),
                None => sat_mul,
            };
            let local_val = match mod_val {
                Some((m, mw, mh)) => val_mul * sample_modulation(m, mw, mh, x, y, w, h),
                None => val_mul,
            };
            let (r, g, b) = hsv_to_rgb(hh + local_hue, (s * local_sat).clamp(0.0, 1.0), (v * local_val).clamp(0.0, 1.0));
            set_px(&mut out, x, y, [r, g, b, p[3]]);
        }
    }
    out
}

/// Multiplicative radial vignette: pixels darken toward the corners.
/// `strength` (roughly `0.0..=1.0`) controls how dark the corners get;
/// `radius` (roughly `0.0..=1.0`) controls how far out the falloff
/// starts, as a fraction of the distance from center to corner.
pub fn vignette(buf: &Buffer, strength: f32, radius: f32) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let cx = w as f32 / 2.0;
    let cy = h as f32 / 2.0;
    let max_dist = (cx * cx + cy * cy).sqrt().max(1.0);
    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = get_px(buf, x as i32, y as i32);
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt() / max_dist;
            let falloff = ((dist - radius).max(0.0) * strength * 3.0).clamp(0.0, 1.0);
            let mul = 1.0 - falloff;
            set_px(&mut out, x, y, [p[0] * mul, p[1] * mul, p[2] * mul, p[3]]);
        }
    }
    out
}

/// Ripples/distorts an image by sampling it back from a sine-displaced
/// coordinate -- feed a Checkerboard or Gradient generator through this
/// for a wavy/deformed version instead of a rigid one, or use it on a
/// photo for a heat-shimmer-ish look. `amount` is the displacement in
/// pixels, `scale` controls the ripple frequency (higher = tighter
/// waves).
pub fn domain_warp(buf: &Buffer, amount: f32, scale: f32, mod_amount: Modulation) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let local_amount = match mod_amount {
                Some((m, mw, mh)) => amount * sample_modulation(m, mw, mh, x, y, w, h),
                None => amount,
            };
            let fx = x as f32 + local_amount * (y as f32 * scale).sin();
            let fy = y as f32 + local_amount * (x as f32 * scale).sin();
            set_px(&mut out, x, y, get_px(buf, fx.round() as i32, fy.round() as i32));
        }
    }
    out
}

/// Literal CRT-style scanlines: darkens every `spacing`-th row (or
/// column, if `vertical`) by `strength` (`0..=1`).
/// `spacing` is the distance (in px) between the *start* of one line and
/// the start of the next; `thickness` is how many of those pixels are
/// actually darkened. Previously `thickness` didn't exist -- every line
/// was hardcoded to exactly 1px wide (`coord % spacing == 0`), which on
/// anything but a tiny/zoomed-in image reads as barely-there speckling
/// rather than a scanline look. `thickness` is clamped to `spacing` so
/// lines can't overlap into a solid fill.
pub fn scanlines(buf: &Buffer, spacing: u32, thickness: u32, strength: f32, vertical: bool, mod_strength: Modulation) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let spacing = spacing.max(1);
    let thickness = thickness.max(1).min(spacing);
    let mut out = buf.clone();
    for y in 0..h {
        for x in 0..w {
            let coord = if vertical { x } else { y };
            let on_line = coord % spacing < thickness;
            if on_line {
                let p = get_px(buf, x as i32, y as i32);
                let local_strength = match mod_strength {
                    Some((m, mw, mh)) => strength * sample_modulation(m, mw, mh, x, y, w, h),
                    None => strength,
                };
                let mul = (1.0 - local_strength).clamp(0.0, 1.0);
                set_px(&mut out, x, y, [p[0] * mul, p[1] * mul, p[2] * mul, p[3]]);
            }
        }
    }
    out
}

/// Displaces `buf` using a second image (`map`) as a displacement map --
/// the classic Photoshop-style "Displace" filter. `map`'s red channel
/// drives horizontal displacement and its green channel drives vertical
/// displacement, each centered on mid-gray (0.5 = no displacement, 0.0
/// pushes one way, 1.0 pushes the other) so a flat gray map is a no-op
/// and a bright/dark map pushes pixels apart or together depending on
/// sign. `map` is resampled (nearest) to `buf`'s resolution if the sizes
/// differ, so any image or a Pattern-rendered-to-image (via Pattern
/// Preview / Image-to-Pattern's inverse) can drive it. `x_strength`/
/// `y_strength` are in pixels at map value 0.0 or 1.0.
///
/// This reads as "warping by brightness" the way the user asked for:
/// a smoothly varying map bends regions apart/together (a gradient in
/// the map's own values, felt as the map's *slope*, not just its raw
/// level, is what makes neighboring source pixels spread out or bunch
/// up -- i.e. what reads as "thicken/thin").
pub fn displace(buf: &Buffer, map: &Buffer, x_strength: f32, y_strength: f32) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = buf.clone();
    for y in 0..h {
        for x in 0..w {
            let mx = if w > 0 { (x as u64 * map.width.max(1) as u64 / w.max(1) as u64) as i32 } else { 0 };
            let my = if h > 0 { (y as u64 * map.height.max(1) as u64 / h.max(1) as u64) as i32 } else { 0 };
            let m = get_px(map, mx, my);
            let dx = (m[0] - 0.5) * 2.0 * x_strength;
            let dy = (m[1] - 0.5) * 2.0 * y_strength;
            let src = get_px(buf, (x as f32 + dx).round() as i32, (y as f32 + dy).round() as i32);
            set_px(&mut out, x, y, src);
        }
    }
    out
}

/// Flip and/or rotate (in 90-degree steps) a buffer. Rotations swap
/// width/height in the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlipRotateMode {
    None,
    FlipHorizontal,
    FlipVertical,
    Rotate90,
    Rotate180,
    Rotate270,
}

pub fn flip_rotate(buf: &Buffer, mode: FlipRotateMode) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    match mode {
        FlipRotateMode::None => buf.clone(),
        FlipRotateMode::FlipHorizontal => {
            let mut out = Buffer::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    set_px(&mut out, x, y, get_px(buf, (w - 1 - x) as i32, y as i32));
                }
            }
            out
        }
        FlipRotateMode::FlipVertical => {
            let mut out = Buffer::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    set_px(&mut out, x, y, get_px(buf, x as i32, (h - 1 - y) as i32));
                }
            }
            out
        }
        FlipRotateMode::Rotate180 => {
            let mut out = Buffer::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    set_px(&mut out, x, y, get_px(buf, (w - 1 - x) as i32, (h - 1 - y) as i32));
                }
            }
            out
        }
        FlipRotateMode::Rotate90 => {
            let mut out = Buffer::new(h, w);
            for y in 0..w {
                for x in 0..h {
                    set_px(&mut out, x, y, get_px(buf, y as i32, (w as i32 - 1 - x as i32).max(0)));
                }
            }
            out
        }
        FlipRotateMode::Rotate270 => {
            let mut out = Buffer::new(h, w);
            for y in 0..w {
                for x in 0..h {
                    set_px(&mut out, x, y, get_px(buf, (h as i32 - 1 - y as i32).max(0), x as i32));
                }
            }
            out
        }
    }
}

/// Rotates every pixel's hue by a fixed angle (in degrees) -- distinct
/// from `hsv_adjust`'s hue *shift toward a target*, this just spins the
/// color wheel. Reuses the same `rgb_to_hsv`/`hsv_to_rgb` round-trip.
/// `modulation` is an optional per-pixel field that scales `degrees`;
/// `None` reproduces the exact old uniform behavior.
pub fn hue_rotate(buf: &Buffer, degrees: f32, modulation: Modulation) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let local_degrees = match modulation {
                Some((m, mw, mh)) => degrees * sample_modulation(m, mw, mh, x, y, w, h),
                None => degrees,
            };
            let p = get_px(buf, x as i32, y as i32);
            let (hh, s, v) = rgb_to_hsv(p[0], p[1], p[2]);
            let (r, g, b) = hsv_to_rgb(hh + local_degrees, s, v);
            set_px(&mut out, x, y, [r, g, b, p[3]]);
        }
    }
    out
}

/// Classic shadows/midtones/highlights color grading: each pixel's
/// existing luminance determines how much of `shadows`/`midtones`/
/// `highlights` (each roughly `-1.0..=1.0`) gets added to all three RGB
/// channels equally, via smooth luminance-based weights that sum to 1
/// (a dark pixel is mostly "shadow" weight, a bright one mostly
/// "highlight", midtones peak around 0.5 luminance). Deliberately global
/// (same shift on R/G/B) rather than the 9-knob per-channel-per-range
/// version some photo editors offer, to keep this to 3 sliders.
/// `mod_shadows`/`mod_midtones`/`mod_highlights` are optional per-pixel
/// fields, each scaling their own parameter; `None` reproduces the
/// exact old uniform behavior.
pub fn color_balance(
    buf: &Buffer,
    shadows: f32,
    midtones: f32,
    highlights: f32,
    mod_shadows: Modulation,
    mod_midtones: Modulation,
    mod_highlights: Modulation,
) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = get_px(buf, x as i32, y as i32);
            let luma = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            let w_shadow = (1.0 - luma * 2.0).clamp(0.0, 1.0);
            let w_highlight = (luma * 2.0 - 1.0).clamp(0.0, 1.0);
            let w_mid = (1.0 - w_shadow - w_highlight).clamp(0.0, 1.0);
            let local_shadows = match mod_shadows {
                Some((m, mw, mh)) => shadows * sample_modulation(m, mw, mh, x, y, w, h),
                None => shadows,
            };
            let local_midtones = match mod_midtones {
                Some((m, mw, mh)) => midtones * sample_modulation(m, mw, mh, x, y, w, h),
                None => midtones,
            };
            let local_highlights = match mod_highlights {
                Some((m, mw, mh)) => highlights * sample_modulation(m, mw, mh, x, y, w, h),
                None => highlights,
            };
            let shift = local_shadows * w_shadow + local_midtones * w_mid + local_highlights * w_highlight;
            set_px(&mut out, x, y, [p[0] + shift, p[1] + shift, p[2] + shift, p[3]]);
        }
    }
    out
}

/// Fills every `cell_size x cell_size` block with its own average color
/// -- flat color blocks at the *original* resolution, distinct from
/// Downscale+Upscale's blockiness (which also loses resolution along
/// the way; this keeps every output pixel).
pub fn mosaic(buf: &Buffer, cell_size: u32) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let cell = cell_size.max(1);
    let mut out = Buffer::new(w, h);
    let mut cy = 0;
    while cy < h {
        let y1 = (cy + cell).min(h);
        let mut cx = 0;
        while cx < w {
            let x1 = (cx + cell).min(w);
            let mut sum = [0.0f32; 4];
            let mut count = 0.0f32;
            for y in cy..y1 {
                for x in cx..x1 {
                    let p = get_px(buf, x as i32, y as i32);
                    for c in 0..4 {
                        sum[c] += p[c];
                    }
                    count += 1.0;
                }
            }
            let avg = if count > 0.0 {
                [sum[0] / count, sum[1] / count, sum[2] / count, sum[3] / count]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            };
            for y in cy..y1 {
                for x in cx..x1 {
                    set_px(&mut out, x, y, avg);
                }
            }
            cx = x1;
        }
        cy = y1;
    }
    out
}

/// Kuwahara filter: an edge-preserving smoothing filter, distinct from
/// `box_blur` in that it flattens noise/detail *within* regions while
/// keeping edges sharp, giving a painterly-abstraction look (a real,
/// widely used technique -- Blender's compositor added one for the same
/// reason). For each pixel, considers the four `(radius+1)`-square
/// quadrants sharing that pixel as a corner, and outputs whichever
/// quadrant's mean color has the lowest variance (the "most uniform"
/// neighborhood, i.e. the one least likely to straddle an edge).
pub fn kuwahara(buf: &Buffer, radius: u32) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let r = radius.max(1) as i32;
    let mut out = Buffer::new(w, h);

    // Quadrant offsets relative to the center pixel: (dx range, dy range).
    let quadrants: [(i32, i32, i32, i32); 4] = [
        (-r, 0, -r, 0), // top-left
        (0, r, -r, 0),  // top-right
        (-r, 0, 0, r),  // bottom-left
        (0, r, 0, r),   // bottom-right
    ];

    for y in 0..h {
        for x in 0..w {
            let mut best_mean = [0.0f32; 3];
            let mut best_var = f32::MAX;
            for &(x0, x1, y0, y1) in &quadrants {
                let mut sum = [0.0f32; 3];
                let mut sum_sq = [0.0f32; 3];
                let mut count = 0.0f32;
                for dy in y0..=y1 {
                    for dx in x0..=x1 {
                        let p = get_px(buf, x as i32 + dx, y as i32 + dy);
                        for c in 0..3 {
                            sum[c] += p[c];
                            sum_sq[c] += p[c] * p[c];
                        }
                        count += 1.0;
                    }
                }
                let mean = [sum[0] / count, sum[1] / count, sum[2] / count];
                let variance: f32 = (0..3)
                    .map(|c| (sum_sq[c] / count - mean[c] * mean[c]).max(0.0))
                    .sum();
                if variance < best_var {
                    best_var = variance;
                    best_mean = mean;
                }
            }
            let alpha = get_px(buf, x as i32, y as i32)[3];
            set_px(&mut out, x, y, [best_mean[0], best_mean[1], best_mean[2], alpha]);
        }
    }
    out
}

/// Nearest-sampled lookup into a `mw x mh` per-pixel modulation buffer
/// (grayscale luminance, typically a Brightness Sensor's output) at a
/// `w x h`-space coordinate -- shared by every warp that takes an
/// optional modulation input (`pinch_bulge`, `ripple`), so a modulation
/// map fed in at a different resolution than the image being warped
/// still lines up proportionally, same resampling approach
/// `color::mask_blend` already uses for its mask input.
fn sample_modulation(map: &[f32], mw: u32, mh: u32, x: u32, y: u32, w: u32, h: u32) -> f32 {
    if mw == 0 || mh == 0 || w == 0 || h == 0 {
        return 1.0;
    }
    let mx = (x * mw / w).min(mw - 1);
    let my = (y * mh / h).min(mh - 1);
    map[(my * mw + mx) as usize]
}

/// Radial lens-style distortion around normalized center `(cx, cy)`,
/// within `radius` (normalized, relative to the image's shorter side).
/// Positive `strength` bulges/magnifies the area near the center;
/// negative pinches/shrinks it. No map input needed (unlike Displace
/// Image/Pattern) -- just a center, strength, and radius, the classic
/// "pinch or bulge" lens warp.
///
/// `modulation`, if given (as `(buffer, width, height)`), scales
/// `strength` per output pixel -- `effective_strength = strength *
/// modulation_value_at(x, y)` -- so e.g. a Brightness Sensor's output
/// (optionally reshaped by Sensor Adjust) can make the pinch/bulge
/// stronger in bright areas and weaker in dark ones, or any other
/// per-pixel variation a wired-in Image expresses. `None` behaves
/// exactly as before this parameter existed (uniform `strength`
/// everywhere), so every existing caller/saved project is unaffected.
pub fn pinch_bulge(
    buf: &Buffer,
    strength: f32,
    radius: f32,
    cx: f32,
    cy: f32,
    modulation: Option<(&[f32], u32, u32)>,
) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    let center_x = cx * w as f32;
    let center_y = cy * h as f32;
    let radius_px = (radius.max(0.001)) * w.min(h) as f32;

    for y in 0..h {
        for x in 0..w {
            let local_strength = match modulation {
                Some((map, mw, mh)) => strength * sample_modulation(map, mw, mh, x, y, w, h),
                None => strength,
            };
            let dx = x as f32 - center_x;
            let dy = y as f32 - center_y;
            let dist = (dx * dx + dy * dy).sqrt();
            let (src_x, src_y) = if dist < radius_px && dist > 0.0001 {
                let norm = dist / radius_px;
                let new_norm = norm.powf(1.0 + local_strength);
                let factor = new_norm / norm;
                (center_x + dx * factor, center_y + dy * factor)
            } else {
                (x as f32, y as f32)
            };
            let p = get_px(buf, src_x.round() as i32, src_y.round() as i32);
            set_px(&mut out, x, y, p);
        }
    }
    out
}

/// Concentric circular waves radiating from normalized center `(cx,
/// cy)` -- distinct from Domain Warp's diagonal sine grid and Modulated
/// Diffuse's scanline-shaped waves, this pushes pixels radially
/// (toward/away from center) by `amplitude * sin(distance / wavelength)`.
///
/// `modulation` works exactly as it does on `pinch_bulge`: scales
/// `amplitude` per output pixel when given, `None` reproduces the
/// original uniform-amplitude behavior.
pub fn ripple(
    buf: &Buffer,
    amplitude: f32,
    wavelength: f32,
    cx: f32,
    cy: f32,
    modulation: Option<(&[f32], u32, u32)>,
) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    let center_x = cx * w as f32;
    let center_y = cy * h as f32;
    let wl = wavelength.max(1.0);

    for y in 0..h {
        for x in 0..w {
            let local_amplitude = match modulation {
                Some((map, mw, mh)) => amplitude * sample_modulation(map, mw, mh, x, y, w, h),
                None => amplitude,
            };
            let dx = x as f32 - center_x;
            let dy = y as f32 - center_y;
            let dist = (dx * dx + dy * dy).sqrt();
            let (src_x, src_y) = if dist > 0.0001 {
                let offset = local_amplitude * (dist / wl * std::f32::consts::TAU).sin();
                let (ux, uy) = (dx / dist, dy / dist);
                (x as f32 + ux * offset, y as f32 + uy * offset)
            } else {
                (x as f32, y as f32)
            };
            let p = get_px(buf, src_x.round() as i32, src_y.round() as i32);
            set_px(&mut out, x, y, p);
        }
    }
    out
}

/// A simplified single-parameter "keystone" perspective skew: shifts
/// each row horizontally by an amount that increases linearly from top
/// to bottom (or the reverse for negative `skew`), faking a surface-
/// perspective look before dithering. Deliberately not a full 4-corner
/// arbitrary perspective transform (8 parameters) to keep this to one
/// slider.
pub fn perspective_skew(buf: &Buffer, skew: f32) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    for y in 0..h {
        let t = if h > 1 { y as f32 / (h - 1) as f32 - 0.5 } else { 0.0 };
        let shift = skew * w as f32 * t;
        for x in 0..w {
            let p = get_px(buf, (x as f32 - shift).round() as i32, y as i32);
            set_px(&mut out, x, y, p);
        }
    }
    out
}

/// Cuts the image into horizontal bands roughly `slice_height` rows
/// tall and offsets each band left/right by an independent random
/// amount (up to `max_offset` pixels, seeded by `seed` plus the band's
/// own index so every band gets a different, reproducible offset) --
/// the classic "slice glitch" look, distinct from Block Displace's 2D
/// block jitter.
pub fn slice_glitch(buf: &Buffer, slice_height: u32, max_offset: u32, seed: u32) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let slice = slice_height.max(1);
    let mut out = Buffer::new(w, h);
    let mut band_start = 0u32;
    let mut band_index = 0u32;
    while band_start < h {
        let band_end = (band_start + slice).min(h);
        let mut state = seed.wrapping_add(band_index.wrapping_mul(2_654_435_761)).max(1);
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let unit = (state as f32) / (u32::MAX as f32); // 0..1
        let offset = ((unit * 2.0 - 1.0) * max_offset as f32).round() as i32;
        for y in band_start..band_end {
            for x in 0..w {
                let p = get_px(buf, x as i32 - offset, y as i32);
                set_px(&mut out, x, y, p);
            }
        }
        band_start = band_end;
        band_index += 1;
    }
    out
}

/// Reduces color depth by literal bit-masking (keeping only the top
/// `bits` bits of each channel, zeroing the rest) rather than the even
/// tonal redistribution `Quantize`/`Color Dither` use -- produces the
/// harsher, unevenly-spaced color-banding look of old/broken hardware
/// or a deliberately lossy format, instead of a smooth posterization.
pub fn bit_crush(buf: &Buffer, bits: u32, mod_bits: Modulation) -> Buffer {
    let base_bits = bits.clamp(1, 8);
    let (w, h) = (buf.width, buf.height);
    let mut out = buf.clone();
    for (i, px) in out.pixels.chunks_exact_mut(4).enumerate() {
        let x = i as u32 % w;
        let y = i as u32 / w;
        // Modulation scales the kept-bit count per pixel (still clamped
        // to 1..=8), so a field can make some regions coarser/blockier
        // than others. `None` keeps the uniform `bits` exactly.
        let local_bits = match mod_bits {
            Some((m, mw, mh)) => ((base_bits as f32 * sample_modulation(m, mw, mh, x, y, w, h)).round() as u32).clamp(1, 8),
            None => base_bits,
        };
        let shift = 8 - local_bits;
        for c in 0..3 {
            px[c] = (px[c] >> shift) << shift;
        }
    }
    out
}

/// Scatters `cell_count` random seed points (seeded by `seed`) across
/// the image, then fills every pixel with the source color sampled at
/// its *nearest* seed point -- a stained-glass/crystallized mosaic look
/// via genuine nearest-neighbor Voronoi cells, distinct from `mosaic`'s
/// regular grid. Brute-force nearest-seed search, so cost scales with
/// `width * height * cell_count`; kept practical by the node's UI
/// capping `cell_count` to a reasonable range.
pub fn voronoi_cells(buf: &Buffer, cell_count: u32, seed: u32) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let n = cell_count.max(1) as usize;
    let mut state = seed.max(1);
    let mut next = move || -> f32 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state as f32) / (u32::MAX as f32)
    };
    let seeds: Vec<(f32, f32)> = (0..n)
        .map(|_| (next() * w.max(1) as f32, next() * h.max(1) as f32))
        .collect();

    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut best_idx = 0;
            let mut best_dist = f32::MAX;
            for (i, &(sx, sy)) in seeds.iter().enumerate() {
                let dx = x as f32 - sx;
                let dy = y as f32 - sy;
                let d = dx * dx + dy * dy;
                if d < best_dist {
                    best_dist = d;
                    best_idx = i;
                }
            }
            let (sx, sy) = seeds[best_idx];
            let p = get_px(buf, sx.round() as i32, sy.round() as i32);
            set_px(&mut out, x, y, p);
        }
    }
    out
}

/// Crops to a normalized `(x0, y0)..(x1, y1)` rectangle (each
/// `0.0..=1.0`, values swapped if given out of order) -- there was
/// previously no way to work on a sub-region of an image at all.
/// Returns at least a 1x1 buffer even if the rectangle collapses.
pub fn crop(buf: &Buffer, x0: f32, y0: f32, x1: f32, y1: f32) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let (mut ax, mut bx) = (x0.clamp(0.0, 1.0), x1.clamp(0.0, 1.0));
    let (mut ay, mut by) = (y0.clamp(0.0, 1.0), y1.clamp(0.0, 1.0));
    if ax > bx {
        std::mem::swap(&mut ax, &mut bx);
    }
    if ay > by {
        std::mem::swap(&mut ay, &mut by);
    }
    let px0 = (ax * w as f32).round() as i32;
    let px1 = ((bx * w as f32).round() as i32).max(px0 + 1);
    let py0 = (ay * h as f32).round() as i32;
    let py1 = ((by * h as f32).round() as i32).max(py0 + 1);
    let out_w = (px1 - px0).max(1) as u32;
    let out_h = (py1 - py0).max(1) as u32;
    let mut out = Buffer::new(out_w, out_h);
    for y in 0..out_h {
        for x in 0..out_w {
            let p = get_px(buf, px0 + x as i32, py0 + y as i32);
            set_px(&mut out, x, y, p);
        }
    }
    out
}

/// Repeats the image `repeat_x` times horizontally and `repeat_y` times
/// vertically, growing the output canvas rather than shrinking cells --
/// useful for previewing whether a Pattern-derived dither (or any
/// tileable generator output) actually tiles cleanly at full scale.
pub fn tile(buf: &Buffer, repeat_x: u32, repeat_y: u32) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let rx = repeat_x.max(1);
    let ry = repeat_y.max(1);
    let out_w = w.saturating_mul(rx).max(1);
    let out_h = h.saturating_mul(ry).max(1);
    let mut out = Buffer::new(out_w, out_h);
    for y in 0..out_h {
        let sy = y % h.max(1);
        for x in 0..out_w {
            let sx = x % w.max(1);
            let p = get_px(buf, sx as i32, sy as i32);
            set_px(&mut out, x, y, p);
        }
    }
    out
}

/// The standard photo-editor "Levels" remap: `black_point`/`white_point`
/// (each `0.0..=1.0`) set new black/white cutoffs (anything at or below
/// `black_point` becomes 0, at or above `white_point` becomes 1, with a
/// linear ramp between), then `gamma` applies a power-curve midtone
/// adjustment on top -- applied identically to R/G/B (a global Levels
/// adjustment, not the per-channel version some editors also offer),
/// more flexible than the existing single-value Brightness/Contrast/
/// Gamma nodes since it has independent black and white cutoffs.
/// `mod_black`/`mod_white`/`mod_gamma` are optional per-pixel fields,
/// each scaling their own parameter; `None` reproduces the exact old
/// uniform behavior.
pub fn levels(
    buf: &Buffer,
    black_point: f32,
    white_point: f32,
    gamma: f32,
    mod_black: Modulation,
    mod_white: Modulation,
    mod_gamma: Modulation,
) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let local_black_point = match mod_black {
                Some((m, mw, mh)) => black_point * sample_modulation(m, mw, mh, x, y, w, h),
                None => black_point,
            };
            let local_white_point = match mod_white {
                Some((m, mw, mh)) => white_point * sample_modulation(m, mw, mh, x, y, w, h),
                None => white_point,
            };
            let local_gamma = match mod_gamma {
                Some((m, mw, mh)) => gamma * sample_modulation(m, mw, mh, x, y, w, h),
                None => gamma,
            };
            let black = local_black_point.min(local_white_point - 0.001);
            let white = local_white_point.max(black + 0.001);
            let inv_gamma = 1.0 / local_gamma.max(0.01);
            let p = get_px(buf, x as i32, y as i32);
            let mut out_px = [0.0f32; 4];
            for c in 0..3 {
                let normalized = ((p[c] - black) / (white - black)).clamp(0.0, 1.0);
                out_px[c] = normalized.powf(inv_gamma);
            }
            out_px[3] = p[3];
            set_px(&mut out, x, y, out_px);
        }
    }
    out
}

/// A plain hard black/white cutoff at luminance `threshold` -- no
/// dithering at all, useful on its own or as a mask generator (e.g.
/// feeding Composite). `modulation` is an optional per-pixel field that
/// scales `threshold`; `None` reproduces the exact old uniform
/// behavior.
pub fn threshold_hard(buf: &Buffer, threshold: f32, modulation: Modulation) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let local_threshold = match modulation {
                Some((m, mw, mh)) => threshold * sample_modulation(m, mw, mh, x, y, w, h),
                None => threshold,
            };
            let p = get_px(buf, x as i32, y as i32);
            let luma = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            let v = if luma >= local_threshold { 1.0 } else { 0.0 };
            set_px(&mut out, x, y, [v, v, v, p[3]]);
        }
    }
    out
}

/// Directional edge-relief filter: for each pixel, compares luminance
/// at `+offset` and `-offset` (offset direction set by `angle_deg`) and
/// maps the difference to a mid-gray-centered output -- the classic
/// "carved relief" look, distinct from Sobel Edge Detect's non-
/// directional magnitude-only output (Edge Detect can't be pointed in a
/// direction; this can).
pub fn emboss(buf: &Buffer, strength: f32, angle_deg: f32, mod_strength: Modulation) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let mut out = Buffer::new(w, h);
    let angle = angle_deg.to_radians();
    let (ox, oy) = (angle.cos().round() as i32, angle.sin().round() as i32);
    let (ox, oy) = if ox == 0 && oy == 0 { (1, 0) } else { (ox, oy) };

    for y in 0..h {
        for x in 0..w {
            let a = get_px(buf, x as i32 + ox, y as i32 + oy);
            let b = get_px(buf, x as i32 - ox, y as i32 - oy);
            let la = 0.299 * a[0] + 0.587 * a[1] + 0.114 * a[2];
            let lb = 0.299 * b[0] + 0.587 * b[1] + 0.114 * b[2];
            let local_strength = match mod_strength {
                Some((m, mw, mh)) => strength * sample_modulation(m, mw, mh, x, y, w, h),
                None => strength,
            };
            let diff = (la - lb) * local_strength;
            let v = (0.5 + diff).clamp(0.0, 1.0);
            let alpha = get_px(buf, x as i32, y as i32)[3];
            set_px(&mut out, x, y, [v, v, v, alpha]);
        }
    }
    out
}
