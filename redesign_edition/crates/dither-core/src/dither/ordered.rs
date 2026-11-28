use rayon::prelude::*;

/// Build a normalized Bayer threshold matrix of size `size x size`
/// (`size` must be a power of two). Values are spaced evenly in
/// `(0.0, 1.0)`. This is the "Pattern" data type from the planning
/// doc's node system design — later exposed as its own node output so
/// it can feed either Ordered Dither or a custom threshold node.
pub fn bayer_matrix(size: u32) -> Vec<Vec<f32>> {
    fn build(order: u32) -> Vec<Vec<u32>> {
        if order <= 1 {
            return vec![vec![0]];
        }
        let prev = build(order / 2);
        let half = prev.len();
        let mut m = vec![vec![0u32; half * 2]; half * 2];
        for y in 0..half {
            for x in 0..half {
                let v = prev[y][x] * 4;
                m[y][x] = v;
                m[y][x + half] = v + 2;
                m[y + half][x] = v + 3;
                m[y + half][x + half] = v + 1;
            }
        }
        m
    }

    let m = build(size);
    let max = (size * size) as f32;
    m.iter()
        .map(|row| row.iter().map(|&v| (v as f32 + 0.5) / max).collect())
        .collect()
}

/// Ordered (matrix) dithering: threshold each pixel against a tiled
/// Bayer matrix instead of diffusing error. Returns a `[0.0, 1.0]` mask.
pub fn ordered_dither(gray: &[f32], width: u32, height: u32, matrix_size: u32) -> Vec<f32> {
    let matrix = bayer_matrix(matrix_size);
    let w = width as usize;
    let m = matrix_size.max(1) as usize;
    let mut mask = vec![0.0f32; gray.len()];
    if w == 0 {
        return mask;
    }
    mask.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = if gray[y * w + x] < matrix[y % m][x % m] { 0.0 } else { 1.0 };
        }
    });
    let _ = height;
    mask
}
