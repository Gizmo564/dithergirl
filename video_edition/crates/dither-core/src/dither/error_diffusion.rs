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

pub const BURKES: Kernel = &[
    (1, 0, 8.0 / 32.0),
    (2, 0, 4.0 / 32.0),
    (-2, 1, 2.0 / 32.0),
    (-1, 1, 4.0 / 32.0),
    (0, 1, 8.0 / 32.0),
    (1, 1, 4.0 / 32.0),
    (2, 1, 2.0 / 32.0),
];

pub const SIERRA_TWO_ROW: Kernel = &[
    (1, 0, 4.0 / 16.0),
    (2, 0, 3.0 / 16.0),
    (-2, 1, 1.0 / 16.0),
    (-1, 1, 2.0 / 16.0),
    (0, 1, 3.0 / 16.0),
    (1, 1, 2.0 / 16.0),
    (2, 1, 1.0 / 16.0),
];

pub const SIERRA_LITE: Kernel = &[(1, 0, 2.0 / 4.0), (-1, 1, 1.0 / 4.0), (0, 1, 1.0 / 4.0)];

pub const STEVENSON_ARCE: Kernel = &[
    (2, 0, 32.0 / 200.0),
    (-3, 1, 12.0 / 200.0),
    (-1, 1, 26.0 / 200.0),
    (1, 1, 30.0 / 200.0),
    (3, 1, 16.0 / 200.0),
    (-2, 2, 12.0 / 200.0),
    (0, 2, 26.0 / 200.0),
    (2, 2, 12.0 / 200.0),
    (-3, 3, 5.0 / 200.0),
    (-1, 3, 12.0 / 200.0),
    (1, 3, 12.0 / 200.0),
    (3, 3, 5.0 / 200.0),
];

/// Walk pixels left-to-right, top-to-bottom; threshold each to black/white
/// (`0.0`/`1.0`); spread the quantization error to not-yet-visited
/// neighbors per `kernel`. Returns a mask the same length as `gray`.
pub fn diffuse(gray: &[f32], width: u32, height: u32, kernel: Kernel) -> Vec<f32> {
    diffuse_ex(gray, width, height, kernel, false)
}

/// Like `diffuse`, but with optional serpentine (boustrophedon) scanning:
/// every other row is processed right-to-left (with the kernel's x-offsets
/// mirrored), which breaks up the diagonal "worm" artifacts of plain
/// left-to-right error diffusion.
pub fn diffuse_ex(gray: &[f32], width: u32, height: u32, kernel: Kernel, serpentine: bool) -> Vec<f32> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return gray.to_vec();
    }
    let mut buf: Vec<f32> = gray.to_vec();
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let rtl = serpentine && (y % 2 == 1);
        for xi in 0..w {
            let x = if rtl { w - 1 - xi } else { xi };
            let idx = y * w + x;
            let old = buf[idx].clamp(0.0, 1.0);
            let new = if old >= 0.5 { 1.0 } else { 0.0 };
            out[idx] = new;
            let err = old - new;
            for &(dx, dy, wgt) in kernel {
                let sdx = if rtl { -dx } else { dx };
                let nx = x as i32 + sdx;
                let ny = y as i32 + dy;
                if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                    buf[ny as usize * w + nx as usize] += err * wgt;
                }
            }
        }
    }
    out
}


/// Riemersma dithering: error diffusion along a Hilbert space-filling
/// curve rather than by scanlines. Because the curve keeps successive
/// pixels spatially close, the error stays local and there's no
/// scanline/diagonal directional artifact -- a distinctive organic
/// texture. Uses a small exponentially-weighted error history.
pub fn riemersma(gray: &[f32], width: u32, height: u32) -> Vec<f32> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return gray.to_vec();
    }
    let mut side = 1u32;
    while side < width.max(height) {
        side <<= 1;
    }
    const N: usize = 16;
    let ratio = 1.0f32 / 16.0;
    let mut weights = [0f32; N];
    for (i, wv) in weights.iter_mut().enumerate() {
        *wv = ratio.powf((N - i) as f32 / N as f32);
    }
    let wsum: f32 = weights.iter().sum::<f32>().max(1e-6);
    let mut hist = [0f32; N];
    let mut hp = 0usize;
    let mut out = vec![0.0f32; w * h];
    let total = side as u64 * side as u64;
    for d in 0..total {
        let (hx, hy) = hilbert_d2xy(side, d as u32);
        if hx >= width || hy >= height {
            continue;
        }
        let idx = hy as usize * w + hx as usize;
        let mut carried = 0.0f32;
        for i in 0..N {
            carried += hist[(hp + i) % N] * weights[i];
        }
        carried /= wsum;
        let val = (gray[idx] + carried).clamp(0.0, 1.0);
        let new = if val >= 0.5 { 1.0 } else { 0.0 };
        out[idx] = new;
        hist[hp] = val - new;
        hp = (hp + 1) % N;
    }
    out
}

/// Hilbert curve distance -> (x, y) on an `n x n` grid (`n` a power of 2).
fn hilbert_d2xy(n: u32, d: u32) -> (u32, u32) {
    let mut t = d;
    let (mut x, mut y) = (0u32, 0u32);
    let mut s = 1u32;
    while s < n {
        let rx = 1 & (t / 2);
        let ry = 1 & (t ^ rx);
        if ry == 0 {
            if rx == 1 {
                x = s.wrapping_sub(1).wrapping_sub(x);
                y = s.wrapping_sub(1).wrapping_sub(y);
            }
            std::mem::swap(&mut x, &mut y);
        }
        x += s * rx;
        y += s * ry;
        t /= 4;
        s <<= 1;
    }
    (x, y)
}

/// "False" Floyd-Steinberg: the cheap 3-neighbour approximation.
pub const FALSE_FLOYD_STEINBERG: Kernel = &[(1, 0, 3.0 / 8.0), (0, 1, 3.0 / 8.0), (1, 1, 2.0 / 8.0)];

/// Zhigang Fan's kernel (reduces FS's worm artefacts).
pub const FAN: Kernel = &[(1, 0, 7.0 / 16.0), (-2, 1, 1.0 / 16.0), (-1, 1, 3.0 / 16.0), (0, 1, 5.0 / 16.0)];

/// Shiau-Fan (4-cell).
pub const SHIAU_FAN: Kernel = &[(1, 0, 4.0 / 8.0), (-2, 1, 1.0 / 8.0), (-1, 1, 1.0 / 8.0), (0, 1, 2.0 / 8.0)];

/// Shiau-Fan 2 (5-cell).
pub const SHIAU_FAN_2: Kernel = &[
    (1, 0, 8.0 / 16.0),
    (-3, 1, 1.0 / 16.0),
    (-2, 1, 1.0 / 16.0),
    (-1, 1, 2.0 / 16.0),
    (0, 1, 4.0 / 16.0),
];

/// One-dimensional: all error to the right (streaky, glitchy look).
pub const HORIZONTAL_1D: Kernel = &[(1, 0, 1.0)];

/// One-dimensional: all error downward (vertical streaks).
pub const VERTICAL_1D: Kernel = &[(0, 1, 1.0)];

/// Atkinson-style partial diffusion but wider and lighter (75% kept).
pub const ATKINSON_WIDE: Kernel = &[
    (1, 0, 1.0 / 8.0),
    (2, 0, 1.0 / 8.0),
    (3, 0, 1.0 / 16.0),
    (-2, 1, 1.0 / 16.0),
    (-1, 1, 1.0 / 8.0),
    (0, 1, 1.0 / 8.0),
    (1, 1, 1.0 / 16.0),
    (0, 2, 1.0 / 8.0),
];
