//! Combine two image buffers into one. This is the "merge two paths
//! into one node" the user asked for -- a single input port can only
//! carry one wire, so joining two branches of a graph needs an explicit
//! node with two image inputs, same as `color::duotone` needed two
//! Color inputs. `Blend` (in `dither-graph`) already covers a plain
//! crossfade; this adds the common paint-program-style blend modes on
//! top.

use crate::Buffer;
use serde::{Deserialize, Serialize};

fn get_px(buf: &Buffer, x: u32, y: u32) -> [f32; 4] {
    let o = ((y * buf.width + x) * 4) as usize;
    [
        buf.pixels[o] as f32 / 255.0,
        buf.pixels[o + 1] as f32 / 255.0,
        buf.pixels[o + 2] as f32 / 255.0,
        buf.pixels[o + 3] as f32 / 255.0,
    ]
}

fn set_px(buf: &mut Buffer, x: u32, y: u32, c: [f32; 4]) {
    let o = ((y * buf.width + x) * 4) as usize;
    buf.pixels[o] = (c[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    buf.pixels[o + 1] = (c[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    buf.pixels[o + 2] = (c[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    buf.pixels[o + 3] = (c[3].clamp(0.0, 1.0) * 255.0).round() as u8;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompositeMode {
    Add,
    Multiply,
    Screen,
    Difference,
    Max,
    Min,
    Average,
}

/// Combine `a` and `b` pixel-by-pixel using `mode`. If the two buffers
/// differ in size, the output is cropped to their overlapping (smaller)
/// region rather than resizing either input -- resizing is its own
/// explicit step (`Downscale`/`UpscaleNearest`) elsewhere in the graph.
pub fn composite(a: &Buffer, b: &Buffer, mode: CompositeMode) -> Buffer {
    let w = a.width.min(b.width);
    let h = a.height.min(b.height);
    let mut out = Buffer::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let pa = get_px(a, x, y);
            let pb = get_px(b, x, y);
            let mut c = [0.0f32; 4];
            for i in 0..3 {
                c[i] = match mode {
                    CompositeMode::Add => pa[i] + pb[i],
                    CompositeMode::Multiply => pa[i] * pb[i],
                    CompositeMode::Screen => 1.0 - (1.0 - pa[i]) * (1.0 - pb[i]),
                    CompositeMode::Difference => (pa[i] - pb[i]).abs(),
                    CompositeMode::Max => pa[i].max(pb[i]),
                    CompositeMode::Min => pa[i].min(pb[i]),
                    CompositeMode::Average => (pa[i] + pb[i]) / 2.0,
                };
            }
            c[3] = (pa[3] + pb[3]) / 2.0;
            set_px(&mut out, x, y, c);
        }
    }
    out
}
