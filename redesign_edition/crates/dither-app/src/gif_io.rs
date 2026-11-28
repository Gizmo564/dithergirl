//! Phase 7 (started): animated GIF decode (loading a multi-frame source
//! image) and encode (exporting a dithered frame sequence back out).
//! Uses the `gif` crate directly rather than going through `image`'s
//! own GIF/`AnimationDecoder` support -- `dither-app`'s existing
//! `image` dependency only enables the png/jpeg/tiff/bmp/webp features
//! (see its `Cargo.toml`), so this keeps GIF as its own small, explicit
//! dependency rather than growing that feature list for one format.

use std::path::Path;

use dither_core::Buffer;

/// One decoded (or about-to-be-encoded) GIF frame plus its display
/// delay, in the GIF format's own native unit -- hundredths of a
/// second -- kept in that unit end to end (rather than converting to
/// milliseconds and back) so re-encoding after dithering reproduces
/// the original timing exactly.
pub type GifFrame = (Buffer, u16);

/// Decodes every frame of an animated (or single-frame) GIF into
/// full-canvas-sized RGBA buffers.
///
/// GIF frames are frequently smaller than the overall canvas and only
/// update part of it on each step; this composites every frame onto a
/// running canvas buffer (starting from the previous frame's pixels)
/// to reconstruct what each frame actually looks like when displayed.
/// What this does *not* do is implement GIF's per-frame disposal
/// methods beyond "leave the previous frame's pixels in place" --
/// `DisposalMethod::Background` (clear to background color) and
/// `::Previous` (revert to the frame before last) are both real GIF
/// features this ignores. The overwhelming majority of GIFs in the
/// wild don't rely on either for their visual effect, so this decodes
/// them pixel-identically; a GIF that specifically does will still
/// decode into *a* valid, playable frame sequence, just not always a
/// pixel-perfect one.
pub fn decode_animated_gif(path: &Path) -> Result<Vec<GifFrame>, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::RGBA);
    let mut decoder = options.read_info(file).map_err(|e| e.to_string())?;

    let width = decoder.width() as u32;
    let height = decoder.height() as u32;
    let mut canvas = vec![0u8; (width as usize) * (height as usize) * 4];
    let mut frames = Vec::new();

    while let Some(frame) = decoder.read_next_frame().map_err(|e| e.to_string())? {
        let (fx, fy) = (frame.left as u32, frame.top as u32);
        let (fw, fh) = (frame.width as u32, frame.height as u32);
        for y in 0..fh {
            let cy = fy + y;
            if cy >= height {
                continue;
            }
            for x in 0..fw {
                let cx = fx + x;
                if cx >= width {
                    continue;
                }
                let src = ((y * fw + x) * 4) as usize;
                let dst = ((cy * width + cx) * 4) as usize;
                if src + 4 <= frame.buffer.len() && dst + 4 <= canvas.len() {
                    canvas[dst..dst + 4].copy_from_slice(&frame.buffer[src..src + 4]);
                }
            }
        }
        frames.push((
            Buffer {
                width,
                height,
                pixels: canvas.clone(),
            },
            frame.delay,
        ));
    }

    if frames.is_empty() {
        return Err("GIF has no frames".to_owned());
    }
    Ok(frames)
}

/// Encodes a frame sequence as an animated GIF. Every frame here is
/// already a complete, full-canvas RGBA image (whatever a graph
/// produced for that frame), so -- unlike decoding -- this needs no
/// disposal-method handling at all: each frame is simply written out
/// with its own delay. The first frame's size becomes the file's
/// overall canvas size; any later frame with a different size is
/// skipped (its pixels dropped) rather than aborting the whole export,
/// so one bad frame doesn't lose the rest.
pub fn encode_animated_gif(path: &Path, frames: &[GifFrame]) -> Result<(), String> {
    let Some((first, _)) = frames.first() else {
        return Err("No frames to encode".to_owned());
    };
    let width = first.width as u16;
    let height = first.height as u16;

    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut encoder = gif::Encoder::new(file, width, height, &[]).map_err(|e| e.to_string())?;
    encoder.set_repeat(gif::Repeat::Infinite).map_err(|e| e.to_string())?;

    for (buf, delay) in frames {
        if buf.width as u16 != width || buf.height as u16 != height {
            continue;
        }
        let mut rgba = buf.pixels.clone();
        // Speed 10: a middling point on the encoder's 1 (best quality,
        // slowest) to 30 (fastest, worst quality) quantization-speed
        // scale -- reasonable default for an export action a person
        // explicitly clicked and is waiting on, not a hot loop.
        let mut frame = gif::Frame::from_rgba_speed(width, height, &mut rgba, 10);
        frame.delay = *delay;
        encoder.write_frame(&frame).map_err(|e| e.to_string())?;
    }

    Ok(())
}
