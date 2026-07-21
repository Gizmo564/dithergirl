//! Pattern generators that need no input image at all -- like
//! `SolidColor`, these are graph sources rather than filters, useful for
//! testing a chain in isolation or as a compositing layer (e.g.
//! Checkerboard fed into `Composite` in Multiply mode).

use crate::Buffer;

fn set_px(buf: &mut Buffer, x: u32, y: u32, c: [f32; 4]) {
    let o = ((y * buf.width + x) * 4) as usize;
    buf.pixels[o] = (c[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    buf.pixels[o + 1] = (c[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    buf.pixels[o + 2] = (c[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    buf.pixels[o + 3] = (c[3].clamp(0.0, 1.0) * 255.0).round() as u8;
}

/// A checkerboard of `cell_size`-pixel squares alternating between two
/// colors.
pub fn checkerboard(width: u32, height: u32, cell_size: u32, color_a: [f32; 4], color_b: [f32; 4]) -> Buffer {
    let cell = cell_size.max(1);
    let mut out = Buffer::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let checker = ((x / cell) + (y / cell)) % 2 == 0;
            set_px(&mut out, x, y, if checker { color_a } else { color_b });
        }
    }
    out
}

/// A single flat color filling the whole canvas -- the Color -> Image
/// conversion's building block (also handy standalone, e.g. as a
/// Composite layer).
pub fn solid_fill(width: u32, height: u32, color: [f32; 4]) -> Buffer {
    let mut out = Buffer::new(width, height);
    for y in 0..height {
        for x in 0..width {
            set_px(&mut out, x, y, color);
        }
    }
    out
}

/// Signed distance from `pos` (assumed in `[0, period)`) to the nearest
/// edge of the "on" interval `[0, band)`, wrapping at `period` --
/// positive while inside the band (magnitude = distance to the nearest
/// edge), negative while outside (magnitude = distance to the nearest
/// edge, including wrapping back around to the `0` edge). Used to turn
/// a hard step into a soft-edged ramp of a chosen pixel width without
/// separate-case code for the "wrap" edge vs. the "interior" edge.
fn signed_dist_to_band(pos: f32, band: f32, period: f32) -> f32 {
    if pos <= band {
        pos.min(band - pos)
    } else {
        -(pos - band).min(period - pos)
    }
}

/// Solid black/white (or any two colors) bars rasterized directly at
/// full image resolution, at any angle -- unlike Stripes Pattern (a
/// small tileable threshold *matrix* meant for Ordered Dither, capped
/// at a modest grid size and then resampled/tiled to fill the canvas,
/// which is what produces a segmented/aliased look at fine spacing or
/// odd angles), this evaluates every output pixel directly against the
/// full `width x height` canvas. `spacing`/`thickness` are therefore
/// exact pixel counts with no upper limit and no tiling seam -- clean
/// solid bars at any spacing/thickness the canvas can fit.
///
/// `softness` (in pixels, `0.0` for a pure hard edge) anti-aliases each
/// bar edge over that many pixels, which matters mainly at non-0/90
/// angles where a hard per-pixel step would otherwise stair-step.
pub fn bars(
    width: u32,
    height: u32,
    angle_deg: f32,
    spacing: u32,
    thickness: u32,
    softness: f32,
    color_a: [f32; 4],
    color_b: [f32; 4],
) -> Buffer {
    let mut out = Buffer::new(width, height);
    let angle = angle_deg.to_radians();
    let (dx, dy) = (angle.cos(), angle.sin());
    let period = spacing.max(1) as f32;
    let band = (thickness.max(1) as f32).min(period);
    let soft = softness.max(0.0);
    for y in 0..height {
        for x in 0..width {
            let proj = x as f32 * dx + y as f32 * dy;
            let pos = proj.rem_euclid(period);
            let cov = if soft <= 0.0 {
                if pos < band {
                    1.0
                } else {
                    0.0
                }
            } else {
                let d = signed_dist_to_band(pos, band, period);
                (d / soft * 0.5 + 0.5).clamp(0.0, 1.0)
            };
            let mut c = [0.0f32; 4];
            for i in 0..4 {
                c[i] = color_b[i] + (color_a[i] - color_b[i]) * cov;
            }
            set_px(&mut out, x, y, c);
        }
    }
    out
}

/// A linear gradient between two colors, either horizontal or vertical.
pub fn gradient(width: u32, height: u32, vertical: bool, color_a: [f32; 4], color_b: [f32; 4]) -> Buffer {
    let mut out = Buffer::new(width, height);
    let denom = if vertical { (height.max(2) - 1) as f32 } else { (width.max(2) - 1) as f32 };
    for y in 0..height {
        for x in 0..width {
            let t = if vertical { y as f32 / denom } else { x as f32 / denom };
            let mut c = [0.0f32; 4];
            for i in 0..4 {
                c[i] = color_a[i] + (color_b[i] - color_a[i]) * t;
            }
            set_px(&mut out, x, y, c);
        }
    }
    out
}
