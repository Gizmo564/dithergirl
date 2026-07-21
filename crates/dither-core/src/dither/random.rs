use rand::Rng;

/// Per-pixel white-noise threshold dithering. Returns a `[0.0, 1.0]` mask.
pub fn random_threshold(gray: &[f32], _width: u32, _height: u32) -> Vec<f32> {
    let mut rng = rand::thread_rng();
    gray.iter()
        .map(|&v| if v < rng.gen::<f32>() { 0.0 } else { 1.0 })
        .collect()
}
