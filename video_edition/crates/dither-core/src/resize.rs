//! Generic image resizing, deliberately separate from `dither/` -- these
//! functions don't dither anything, they just change resolution. They
//! exist to back two related features: the Node Editor's `Downscale` /
//! `UpscaleNearest` nodes (see `dither-graph`), and the main window's
//! "Pattern scale" slider (built by chaining those same two nodes around
//! a preset's algorithm node -- see `dither-app`'s `NodeEditorScreen`).
//!
//! Both directions matter for that use case: `downscale_box` shrinks the
//! image *before* dithering (fewer, larger source samples), and
//! `upscale_nearest` blows the dithered result back up afterward without
//! smoothing -- nearest-neighbor keeps the blocky look that reads as
//! "this dither pattern is coarser" rather than blurring it away.

use crate::buffer::Buffer;

/// Downscale by an integer factor using box-filter averaging (each output
/// pixel is the average of the `factor x factor` block of source pixels
/// it covers). `factor <= 1` is a no-op clone.
///
/// Output size is `ceil(width / factor) x ceil(height / factor)`, with a
/// minimum of `1x1` -- the last row/column of blocks may be smaller than
/// `factor x factor` if `width`/`height` don't divide evenly, and is
/// still averaged correctly over however many source pixels it actually
/// covers.
pub fn downscale_box(buf: &Buffer, factor: u32) -> Buffer {
    if factor <= 1 {
        return buf.clone();
    }

    let src_w = buf.width;
    let src_h = buf.height;
    // `div_ceil` avoided here to not depend on a specific MSRV -- this is
    // the same computation.
    let out_w = ((src_w + factor - 1) / factor).max(1);
    let out_h = ((src_h + factor - 1) / factor).max(1);

    let mut pixels = vec![0u8; (out_w * out_h * 4) as usize];

    for oy in 0..out_h {
        let y0 = oy * factor;
        let y1 = (y0 + factor).min(src_h);
        for ox in 0..out_w {
            let x0 = ox * factor;
            let x1 = (x0 + factor).min(src_w);

            let mut sum = [0u32; 4];
            let mut count = 0u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = ((y * src_w + x) * 4) as usize;
                    sum[0] += buf.pixels[i] as u32;
                    sum[1] += buf.pixels[i + 1] as u32;
                    sum[2] += buf.pixels[i + 2] as u32;
                    sum[3] += buf.pixels[i + 3] as u32;
                    count += 1;
                }
            }

            let count = count.max(1);
            let o = ((oy * out_w + ox) * 4) as usize;
            pixels[o] = (sum[0] / count) as u8;
            pixels[o + 1] = (sum[1] / count) as u8;
            pixels[o + 2] = (sum[2] / count) as u8;
            pixels[o + 3] = (sum[3] / count) as u8;
        }
    }

    Buffer {
        width: out_w,
        height: out_h,
        pixels,
    }
}

/// Upscale (or resize generally) to an explicit target size using
/// nearest-neighbor sampling -- no interpolation, so a blocky source
/// stays blocky rather than being smoothed into a blur. This is the
/// deliberate choice for reversing `downscale_box` on a dithered image:
/// smoothing would destroy the dither pattern.
///
/// Works for any target size, not just exact multiples of the source
/// size, by mapping each output pixel back to the nearest source pixel
/// proportionally -- so a coarsen/re-expand round trip always lands back
/// on the exact original dimensions even when they don't divide evenly
/// by the scale factor.
pub fn upscale_nearest(buf: &Buffer, target_width: u32, target_height: u32) -> Buffer {
    let target_width = target_width.max(1);
    let target_height = target_height.max(1);

    if buf.width == target_width && buf.height == target_height {
        return buf.clone();
    }

    let src_w = buf.width.max(1);
    let src_h = buf.height.max(1);
    let mut pixels = vec![0u8; (target_width * target_height * 4) as usize];

    for oy in 0..target_height {
        let sy = (oy * src_h / target_height).min(src_h - 1);
        for ox in 0..target_width {
            let sx = (ox * src_w / target_width).min(src_w - 1);
            let si = ((sy * src_w + sx) * 4) as usize;
            let oi = ((oy * target_width + ox) * 4) as usize;
            pixels[oi] = buf.pixels[si];
            pixels[oi + 1] = buf.pixels[si + 1];
            pixels[oi + 2] = buf.pixels[si + 2];
            pixels[oi + 3] = buf.pixels[si + 3];
        }
    }

    Buffer {
        width: target_width,
        height: target_height,
        pixels,
    }
}
