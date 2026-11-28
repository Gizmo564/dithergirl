use rayon::prelude::*;

/// "Modulated Diffuse" style: horizontal wave-line dithering where each
/// scanline's phase is warped by local luminance, producing the
/// moire/interference-pattern look requested as a reference style
/// (glowing wavy scan lines, seen in tools like Dither Boy's own
/// "Modulated Diffuse" preset). This is an original approximation of
/// that visual effect, not a byte-for-byte port of any other tool's
/// algorithm.
///
/// `line_scale` controls how many pixels tall one wave cycle is
/// (bigger = coarser, more widely spaced lines). `warp_scale` controls
/// how far brighter pixels bulge the wave outward -- this is what gives
/// the pattern its "modulated" look rather than plain flat scanlines.
pub fn modulated_diffuse(
    gray: &[f32],
    width: u32,
    height: u32,
    line_scale: f32,
    warp_scale: f32,
    mod_line: Option<(&[f32], u32, u32)>,
    mod_warp: Option<(&[f32], u32, u32)>,
) -> Vec<f32> {
    let w = width as usize;
    let mut mask = vec![0.0f32; gray.len()];
    if w == 0 {
        return mask;
    }
    mask.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, m) in row.iter_mut().enumerate() {
            let luminance = gray[y * w + x].clamp(0.0, 1.0);
            let local_line = match mod_line {
                Some((mm, mw, mh)) => line_scale * sample_field(mm, mw, mh, x as u32, y as u32, width, height),
                None => line_scale,
            }
            .max(0.5);
            let local_warp = match mod_warp {
                Some((mm, mw, mh)) => warp_scale * sample_field(mm, mw, mh, x as u32, y as u32, width, height),
                None => warp_scale,
            };
            // Warp the line's phase by local luminance so brighter
            // regions push the wave crest outward, and threshold
            // luminance against the wave to decide black/white.
            let phase = (y as f32 / local_line) + luminance * local_warp;
            let wave = 0.5 + 0.5 * (phase * std::f32::consts::TAU).sin();
            *m = if luminance > wave { 1.0 } else { 0.0 };
        }
    });
    mask
}

/// Nearest-sample a `mw x mh` modulation field at the pixel `(x, y)` of a
/// `w x h` target (local copy so `wave.rs` doesn't depend on `filters`'s
/// private `sample_modulation`; same nearest-neighbor mapping).
fn sample_field(map: &[f32], mw: u32, mh: u32, x: u32, y: u32, w: u32, h: u32) -> f32 {
    if map.is_empty() || mw == 0 || mh == 0 || w == 0 || h == 0 {
        return 1.0;
    }
    let sx = ((x as u64 * mw as u64) / w as u64).min(mw as u64 - 1) as usize;
    let sy = ((y as u64 * mh as u64) / h as u64).min(mh as u64 - 1) as usize;
    map[sy * mw as usize + sx]
}
