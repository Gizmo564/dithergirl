/// A "spread error to these not-yet-visited neighbors" kernel: each
/// entry is `(dx, dy, weight)` relative to the current pixel, walking
/// left-to-right / top-to-bottom. Kernel entries must only point at
/// pixels not yet visited by that scan order (dy > 0, or dy == 0 && dx > 0).
///
/// This is exactly the "Kernel Matrix" data type from the planning doc's
/// node system design (section 3) — once the node graph exists, a
/// custom `Error Diffusion` node just takes one of these as an editable
/// input instead of a hardcoded constant.
pub type Kernel = &'static [(i32, i32, f32)];

pub const FLOYD_STEINBERG: Kernel = &[
    (1, 0, 7.0 / 16.0),
    (-1, 1, 3.0 / 16.0),
    (0, 1, 5.0 / 16.0),
    (1, 1, 1.0 / 16.0),
];

pub const ATKINSON: Kernel = &[
    (1, 0, 1.0 / 8.0),
    (2, 0, 1.0 / 8.0),
    (-1, 1, 1.0 / 8.0),
    (0, 1, 1.0 / 8.0),
    (1, 1, 1.0 / 8.0),
    (0, 2, 1.0 / 8.0),
];

pub const JARVIS_JUDICE_NINKE: Kernel = &[
    (1, 0, 7.0 / 48.0),
    (2, 0, 5.0 / 48.0),
    (-2, 1, 3.0 / 48.0),
    (-1, 1, 5.0 / 48.0),
    (0, 1, 7.0 / 48.0),
    (1, 1, 5.0 / 48.0),
    (2, 1, 3.0 / 48.0),
    (-2, 2, 1.0 / 48.0),
    (-1, 2, 3.0 / 48.0),
    (0, 2, 5.0 / 48.0),
    (1, 2, 3.0 / 48.0),
    (2, 2, 1.0 / 48.0),
];

pub const STUCKI: Kernel = &[
    (1, 0, 8.0 / 42.0),
    (2, 0, 4.0 / 42.0),
    (-2, 1, 2.0 / 42.0),
    (-1, 1, 4.0 / 42.0),
    (0, 1, 8.0 / 42.0),
    (1, 1, 4.0 / 42.0),
    (2, 1, 2.0 / 42.0),
    (-2, 2, 1.0 / 42.0),
    (-1, 2, 2.0 / 42.0),
    (0, 2, 4.0 / 42.0),
    (1, 2, 2.0 / 42.0),
    (2, 2, 1.0 / 42.0),
];

pub const SIERRA: Kernel = &[
    (1, 0, 5.0 / 32.0),
    (2, 0, 3.0 / 32.0),
    (-2, 1, 2.0 / 32.0),
    (-1, 1, 4.0 / 32.0),
    (0, 1, 5.0 / 32.0),
    (1, 1, 4.0 / 32.0),
    (2, 1, 2.0 / 32.0),
    (-1, 2, 2.0 / 32.0),
    (0, 2, 3.0 / 32.0),
    (1, 2, 2.0 / 32.0),
];

/// Walk pixels left-to-right, top-to-bottom; threshold each to black/white
/// (`0.0`/`1.0`); spread the quantization error to not-yet-visited
/// neighbors per `kernel`. Returns a mask the same length as `gray`.
pub fn diffuse(gray: &[f32], width: u32, height: u32, kernel: Kernel) -> Vec<f32> {
    let w = width as i32;
    let h = height as i32;
    let mut buf = gray.to_vec();
    let mut mask = vec![0.0f32; buf.len()];

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let old = buf[idx].clamp(0.0, 1.0);
            let new = if old < 0.5 { 0.0 } else { 1.0 };
            let err = old - new;
            mask[idx] = new;

            for &(dx, dy, weight) in kernel {
                let nx = x + dx;
                let ny = y + dy;
                if nx >= 0 && nx < w && ny >= 0 && ny < h {
                    buf[(ny * w + nx) as usize] += err * weight;
                }
            }
        }
    }

    mask
}
