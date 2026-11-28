/// A "clustered-dot" halftone threshold matrix, the other classic family
/// of ordered-dither pattern alongside Bayer's dispersed-dot matrix
/// (`ordered::bayer_matrix`). Where Bayer spreads its threshold values
/// out to avoid neighboring pixels turning on together (a crosshatch
/// look), a clustered-dot matrix grows one blob outward from the
/// matrix's center as the threshold rises -- pixels darken by that one
/// cluster growing, which is what real halftone screens (newsprint,
/// laser printers) look like, and reads very differently from Bayer at
/// the same matrix size even though it's built and used the exact same
/// way (tile it, threshold each pixel's luminance against it).
///
/// Implementation: rank every cell by its distance from the matrix
/// center, ascending, and assign thresholds in that rank order. This is
/// a simplified construction compared to a real angled print halftone
/// screen, but produces the same qualitative "growing dot" look and
/// needs no extra dependencies.
pub fn clustered_dot_matrix(size: u32) -> Vec<Vec<f32>> {
    let size = size.max(2);
    let n = size as usize;
    let center = (size as f32 - 1.0) / 2.0;

    let mut cells: Vec<(usize, usize, f32)> = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            cells.push((x, y, dx * dx + dy * dy));
        }
    }
    // Sort by squared distance (cheaper than sqrt, same ordering).
    // Ties are broken by the stable sort keeping cells' original
    // row-major order, which keeps the generated matrix deterministic
    // rather than depending on sort implementation details.
    cells.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap());

    let mut matrix = vec![vec![0.0f32; n]; n];
    let total = cells.len() as f32;
    for (rank, &(x, y, _)) in cells.iter().enumerate() {
        matrix[y][x] = (rank as f32 + 0.5) / total;
    }
    matrix
}

// Note: no standalone `clustered_dot_dither` function here -- unlike
// Bayer (which has both a direct `ordered_dither` helper and a Pattern
// generator), this matrix only needs to feed the graph's existing
// `OrderedDither` node, which already thresholds against *any* Pattern
// generically. A `ClusteredDotPattern` node producing this matrix slots
// straight into the same `OrderedDither` node `BayerPattern` already
// does.
