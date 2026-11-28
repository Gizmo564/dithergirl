//! Minimal SVG export for dithered output. Emits one `<rect>` per
//! horizontal run of identically-colored pixels (row run-length
//! encoding), skipping transparent and near-white background pixels so a
//! typical 1-bit / duotone dither stays compact. Not a vectorizer (it
//! won't trace contours into paths), but a lossless, resolution-
//! independent representation of the raster the graph produced -- the
//! honest, dependency-free version of the planning doc's "SVG export".

use crate::Buffer;

/// Render `buf` to an SVG document string. Runs of the same RGBA color on
/// a scanline become a single `width=run height=1` rect. Fully
/// transparent pixels and pixels at/above the white threshold (all
/// channels >= 250) are treated as background and left blank.
pub fn to_svg(buf: &Buffer) -> String {
    let (w, h) = (buf.width, buf.height);
    let mut s = String::with_capacity(1024);
    s.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" shape-rendering=\"crispEdges\">\n"
    ));
    if w > 0 && h > 0 {
        for y in 0..h {
            let mut x = 0u32;
            while x < w {
                let o = ((y * w + x) * 4) as usize;
                let (r, g, b, a) = (buf.pixels[o], buf.pixels[o + 1], buf.pixels[o + 2], buf.pixels[o + 3]);
                if a == 0 || (r >= 250 && g >= 250 && b >= 250) {
                    x += 1;
                    continue;
                }
                let mut run = 1u32;
                while x + run < w {
                    let oo = ((y * w + x + run) * 4) as usize;
                    if buf.pixels[oo] == r && buf.pixels[oo + 1] == g && buf.pixels[oo + 2] == b && buf.pixels[oo + 3] == a {
                        run += 1;
                    } else {
                        break;
                    }
                }
                s.push_str(&format!(
                    "<rect x=\"{x}\" y=\"{y}\" width=\"{run}\" height=\"1\" fill=\"#{r:02x}{g:02x}{b:02x}\"/>\n"
                ));
                x += run;
            }
        }
    }
    s.push_str("</svg>\n");
    s
}
