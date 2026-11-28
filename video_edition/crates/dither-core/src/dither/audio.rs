//! Audio analysis for audio-reactive modulation. Decoding happens in the
//! app (via ffmpeg); this turns mono samples into compact per-band
//! loudness envelopes -- overall level plus bass/mid/treble -- sampled at
//! 60 analysis frames per second and normalized so a typical loud moment
//! reads ~1.0. The Audio Reactive node reads these at the current
//! timeline position to drive any parameter.

use serde::{Deserialize, Serialize};

/// Which part of the spectrum an Audio Reactive node follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioBand {
    /// Overall loudness.
    Level,
    /// Below ~150 Hz: kicks, bass lines.
    Bass,
    /// ~150 Hz - 2 kHz: vocals, snares, most instruments.
    Mid,
    /// Above ~2 kHz: hats, cymbals, sibilance.
    Treble,
}

impl AudioBand {
    pub const ALL: [AudioBand; 4] = [AudioBand::Level, AudioBand::Bass, AudioBand::Mid, AudioBand::Treble];
    pub fn label(&self) -> &'static str {
        match self {
            AudioBand::Level => "Level",
            AudioBand::Bass => "Bass",
            AudioBand::Mid => "Mid",
            AudioBand::Treble => "Treble",
        }
    }
    fn index(&self) -> usize {
        match self {
            AudioBand::Level => 0,
            AudioBand::Bass => 1,
            AudioBand::Mid => 2,
            AudioBand::Treble => 3,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AudioEnvelope {
    /// Analysis frames per second.
    pub fps: f32,
    /// Length of the analyzed audio, in seconds.
    pub duration: f32,
    /// Per-frame envelopes for [Level, Bass, Mid, Treble], ~0..1.
    pub bands: [Vec<f32>; 4],
}

impl AudioEnvelope {
    pub fn band(&self, band: AudioBand) -> &[f32] {
        &self.bands[band.index()]
    }

    /// The `band` envelope at `seconds`, averaged over a trailing window
    /// of up to half a second scaled by `smooth` (0 = instant, 1 = 0.5 s)
    /// so flickery material can be tamed.
    pub fn sample(&self, band: AudioBand, seconds: f32, smooth: f32) -> f32 {
        let data = self.band(band);
        if data.is_empty() {
            return 0.0;
        }
        let i = ((seconds * self.fps).round() as isize).clamp(0, data.len() as isize - 1) as usize;
        let k = (smooth.clamp(0.0, 1.0) * self.fps * 0.5).round() as usize;
        let lo = i.saturating_sub(k);
        data[lo..=i].iter().sum::<f32>() / (i - lo + 1) as f32
    }
}

/// One-pole low-pass filter over the whole signal (cutoff `fc` Hz).
fn one_pole_lowpass(samples: &[f32], sample_rate: f32, fc: f32) -> Vec<f32> {
    let a = 1.0 - (-std::f32::consts::TAU * fc / sample_rate).exp();
    let mut y = 0.0f32;
    samples
        .iter()
        .map(|&x| {
            y += a * (x - y);
            y
        })
        .collect()
}

/// Analyze mono `samples` at `sample_rate` into [`AudioEnvelope`]s.
pub fn analyze(samples: &[f32], sample_rate: u32) -> AudioEnvelope {
    let sr = sample_rate.max(1) as f32;
    let fps = 60.0f32;
    let hop = ((sr / fps) as usize).max(1);
    let lp_bass = one_pole_lowpass(samples, sr, 150.0);
    let lp_mid = one_pole_lowpass(samples, sr, 2000.0);
    let n_frames = samples.len().div_ceil(hop).max(1);
    let mut bands: [Vec<f32>; 4] = Default::default();
    for f in 0..n_frames {
        let a = f * hop;
        let b = ((f + 1) * hop).min(samples.len());
        if a >= b {
            for band in bands.iter_mut() {
                band.push(0.0);
            }
            continue;
        }
        let mut acc = [0.0f64; 4];
        for i in a..b {
            let (x, lb, lm) = (samples[i], lp_bass[i], lp_mid[i]);
            acc[0] += (x * x) as f64;
            acc[1] += (lb * lb) as f64;
            acc[2] += ((lm - lb) * (lm - lb)) as f64;
            acc[3] += ((x - lm) * (x - lm)) as f64;
        }
        let n = (b - a) as f64;
        for (band, v) in bands.iter_mut().zip(acc) {
            band.push((v / n).sqrt() as f32);
        }
    }
    // Normalize each band by its 98th percentile, so ~1.0 means "as loud
    // as this band usually gets" regardless of the file's mastering.
    for band in bands.iter_mut() {
        let mut sorted = band.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((sorted.len() as f32 * 0.98) as usize).min(sorted.len().saturating_sub(1));
        let p = sorted.get(idx).copied().unwrap_or(1.0).max(1e-6);
        for v in band.iter_mut() {
            *v = (*v / p).min(1.5);
        }
    }
    AudioEnvelope {
        fps,
        duration: samples.len() as f32 / sr,
        bands,
    }
}

/// Onset ("beat") detection on one band's envelope: times (seconds) where
/// the envelope jumps up sharply relative to its local average.
/// `sensitivity` 0..1 (higher = more beats), `min_gap` seconds between
/// beats.
pub fn detect_beats(env: &AudioEnvelope, band: AudioBand, sensitivity: f32, min_gap: f32) -> Vec<f32> {
    let d = env.band(band);
    let n = d.len();
    if n < 3 || env.fps <= 0.0 {
        return Vec::new();
    }
    let flux: Vec<f32> = (0..n).map(|i| if i == 0 { 0.0 } else { (d[i] - d[i - 1]).max(0.0) }).collect();
    // Prefix sums for a +-0.5 s moving average of the flux.
    let mut pre = vec![0.0f32; n + 1];
    for i in 0..n {
        pre[i + 1] = pre[i] + flux[i];
    }
    let win = (env.fps * 0.5).round().max(1.0) as usize;
    let k = 3.0 - 2.0 * sensitivity.clamp(0.0, 1.0);
    let mut beats = Vec::new();
    let mut last = f32::NEG_INFINITY;
    for i in 1..n - 1 {
        let lo = i.saturating_sub(win);
        let hi = (i + win + 1).min(n);
        let mean = (pre[hi] - pre[lo]) / (hi - lo) as f32;
        // Robust local statistics: median + spread of the window, so one
        // loud hit doesn't raise the bar for its neighbours.
        let mut win_vals: Vec<f32> = flux[lo..hi].to_vec();
        win_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = win_vals[win_vals.len() / 2];
        let thr = (med + (mean - med).abs() * k * 1.5).max(mean * k * 0.6) + 0.01;
        if flux[i] > thr && flux[i] >= flux[i - 1] && flux[i] >= flux[i + 1] {
            let t = i as f32 / env.fps;
            if t - last >= min_gap {
                beats.push(t);
                last = t;
            }
        }
    }
    beats
}

/// Attack/decay envelope following the most recent beat before `t`.
pub fn pulse_since(dt: f32, attack: f32, decay: f32) -> f32 {
    if dt < 0.0 {
        return 0.0;
    }
    let attack = attack.max(0.0);
    if dt < attack {
        dt / attack
    } else {
        (-(dt - attack) / decay.max(1e-3)).exp()
    }
}

/// Pulse value at `t` for sorted beat times.
pub fn pulse_at(beats: &[f32], t: f32, attack: f32, decay: f32) -> f32 {
    let idx = beats.partition_point(|&b| b <= t);
    if idx == 0 {
        return 0.0;
    }
    pulse_since(t - beats[idx - 1], attack, decay)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beats_found_on_spikes_and_pulse_decays() {
        let fps = 60.0;
        let mut band = vec![0.05f32; 600];
        for k in 0..5 {
            band[60 + k * 100] = 1.0; // a hit every 100 frames
        }
        let env = AudioEnvelope { fps, duration: 10.0, bands: [band.clone(), band.clone(), band.clone(), band] };
        let beats = detect_beats(&env, AudioBand::Bass, 0.5, 0.1);
        assert_eq!(beats.len(), 5, "{beats:?}");
        assert!((beats[0] - 1.0).abs() < 0.02);
        let at_hit = pulse_at(&beats, beats[1] + 0.001, 0.0, 0.25);
        let later = pulse_at(&beats, beats[1] + 0.5, 0.0, 0.25);
        assert!(at_hit > 0.9 && later < at_hit);
        assert_eq!(pulse_at(&beats, 0.5, 0.0, 0.25), 0.0);
    }
}
