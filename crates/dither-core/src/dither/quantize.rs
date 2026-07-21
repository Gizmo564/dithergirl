use super::error_diffusion::Kernel;
use crate::Buffer;

/// Multi-level ("multi-bit"/grayscale) error-diffusion dithering: the
/// same neighbor-error-spreading approach as `error_diffusion::diffuse`,
/// but quantizing each pixel to one of `levels` evenly-spaced gray
/// levels instead of forcing pure black/white. `levels = 2` reproduces
/// plain binary dithering exactly (it's the same math, just a smaller
/// step table); higher values keep visible tonal steps instead of
/// crushing everything to two tones -- what most tools mean by
/// "grayscale" or "N-bit" dithering.
///
/// Returns a `[0.0, 1.0]` buffer of quantized luminance values (evenly
/// spaced multiples of `1.0 / (levels - 1)`), the same shape as
/// `diffuse`'s black/white mask.
pub fn quantize_diffuse(gray: &[f32], width: u32, height: u32, levels: u32, kernel: Kernel) -> Vec<f32> {
    let steps = (levels.max(2) - 1) as f32;
    let w = width as i32;
    let h = height as i32;
    let mut buf = gray.to_vec();
    let mut out = vec![0.0f32; buf.len()];

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let old = buf[idx].clamp(0.0, 1.0);
            let new = (old * steps).round() / steps;
            let err = old - new;
            out[idx] = new;

            for &(dx, dy, weight) in kernel {
                let nx = x + dx;
                let ny = y + dy;
                if nx >= 0 && nx < w && ny >= 0 && ny < h {
                    buf[(ny * w + nx) as usize] += err * weight;
                }
            }
        }
    }

    out
}

/// Real *color* dithering, as opposed to every other dithering node in
/// this project, which reduces to grayscale/luminance first and only
/// re-adds color afterward (via Duotone). This runs `quantize_diffuse`
/// three times independently -- once per R, G, B channel -- each
/// diffusing its own channel's quantization error to its own
/// neighboring pixels. `levels` is the number of tone steps per
/// channel (`2` = each channel pure on/off, giving an 8-color output;
/// higher values keep more in-between shades per channel). Alpha
/// passes through unquantized.
pub fn color_dither(buf: &Buffer, levels: u32, kernel: Kernel) -> Buffer {
    let (w, h) = (buf.width, buf.height);
    let n = (w * h) as usize;
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for (i, px) in buf.pixels.chunks_exact(4).enumerate() {
        r[i] = px[0] as f32 / 255.0;
        g[i] = px[1] as f32 / 255.0;
        b[i] = px[2] as f32 / 255.0;
    }
    let r_out = quantize_diffuse(&r, w, h, levels, kernel);
    let g_out = quantize_diffuse(&g, w, h, levels, kernel);
    let b_out = quantize_diffuse(&b, w, h, levels, kernel);

    let mut out = buf.clone();
    for i in 0..n {
        let o = i * 4;
        out.pixels[o] = (r_out[i].clamp(0.0, 1.0) * 255.0).round() as u8;
        out.pixels[o + 1] = (g_out[i].clamp(0.0, 1.0) * 255.0).round() as u8;
        out.pixels[o + 2] = (b_out[i].clamp(0.0, 1.0) * 255.0).round() as u8;
        // alpha (out.pixels[o + 3]) left as cloned from buf, unquantized.
    }
    out
}
