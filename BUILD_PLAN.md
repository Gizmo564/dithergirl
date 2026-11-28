# Build Plan: nodes, improvements, advanced nodes, compression artifacts

Status: **approved and built (uncompiled until you build it)**. Target: `redesign_edition` only. Delivered all at once,
pushed with a version bump; public release at the end.

## Decisions so far

| Question | Answer |
| --- | --- |
| Which versions | redesign_edition only (video_edition frozen, web demo unchanged) |
| Advanced nodes | Own "Advanced" library category, visible, collapsed by default |
| Node SDK | Later, as its own build |
| Codec round-trip | A menu of several codecs |
| Custom tab | Saved node presets + saved node groups |
| Sharing | Presets and groups can be exported/imported as files |
| Delivery | All at once |
| Releases | Version bump on push; public release at the end |

## Redundancy review

Checked against the nodes that already exist:

| Idea | Verdict | Why |
| --- | --- | --- |
| Contour / Edge Flow Lines | **Drop** | Flow Field, Edge Trace Lines and Contour Lines already do this. |
| Stipple (blue-noise dots) | **New node** | Particle Scatter is glowing, drifting dots; stipple is evenly spaced ink dots. |
| Voronoi stained glass | **Extend Voronoi Cells** | Add outline width/colour and detail-adaptive cell size. |
| Dither by Region | **Drop** | Every dither node already has an effect-mask input. |
| Palette from Video | **Extend Palette Extract** | Add a "whole clip" mode. |
| Optical Flow Smear | **Extend Motion Smear** | Add a dense (per-pixel) motion mode. |
| Depth from Motion | **New node** | Nothing similar exists. |
| Text / Glyph Fill | **Extend ASCII Dither** | Add a custom character set and font size. |
| Kuwahara+ | **Extend Kuwahara** | Add an oriented (anisotropic) mode. |
| Halftone misregistration | **Extend CMYK Halftone** | Add per-plate offset and rotation error. |
| Banding / posterise | **Drop** | Bit Crush and Quantize already do this. |
| Aliasing / moire | **Template, not a node** | Downscale (no filtering) then Upscale (Nearest) already does it. |
| DCT quantisation | **Extend JPEG Glitch** | Add per-channel quality and frequency dropping. |
| Macroblock corruption + Packet loss | **Merge into one node** | Both are "damaged video stream" over time. |

Two "improvements" turned out to exist already, so they're dropped:
- **Undo on slider drags:** the app already waits until you let go, so a drag is one undo step.
- **Live node thumbnails:** thumbnails already refresh on every preview update, including during drags.

## What gets built

### A. Nodes (3 new, 7 extended)
1. **Stipple** (new): blue-noise ink dots, density from brightness; dot size, spacing, jitter, seed.
2. **Depth from Motion** (new): rough depth mask from how much each area moves between frames.
   Outputs a Mask.
3. **Voronoi Cells**: + outlines, + detail-adaptive cells.
4. **Palette Extract**: + "whole clip" mode (one palette sampled across the video).
5. **Motion Smear**: + dense motion mode.
6. **ASCII Dither**: + custom characters, font size, colour mode.
7. **Kuwahara**: + oriented mode.
8. **CMYK Halftone**: + misregistration per plate.
9. **JPEG Glitch**: + per-channel quality, + high/low frequency drop.
10. **Aliasing / Moire** template.

### B. Improvements
0. **Right-click menu on nodes** (right-click empty canvas still opens Add Node). Holds the
   per-node extras so nodes stay uncluttered:
   - Save preset... / Load preset ▸ / Reset to defaults
   - Effect mask: **Add** / Remove (the "effect mask" input is hidden until added; its
     invert/feather/amount sliders only appear once added; old projects that already use it
     keep it automatically)
   - Process in colour space ▸ (from C5)
   - Bypass, Collapse, Preview (P), Compare (Shift+P)
   - Animate a setting ▸ (opens the existing "Animate settings" panel)
   - Randomise, Lock seed (from C7)
   - Duplicate, Delete, Explain this node
   The Bypass checkbox and "Animate settings" header move off the node into this menu.
   How: the patched node-editor copy reports where each node is on screen (the same way it
   already reports wires), so the app knows which node was right-clicked. Untested until built.
1. **Custom tab + node presets**: "Save preset..." in the right-click menu; a **Custom** library category
   listing your presets and saved groups (drag in, or double-click); export/import as files.
2. **Reroute dots**: tiny pass-through nodes to tidy wires (one per wire type).
3. **Frames / comments**: labelled coloured boxes drawn behind groups of nodes.
4. **A/B snapshots**: store graph state A and B, flip between them with a key.
5. **Batch render queue**: queue several video renders (different files or settings), run unattended.
6. **Proxy video**: edit on a half/quarter-size copy; final render uses the original.
7. **Autosave with images**: crash recovery restores the source pictures too, not only the graph.
8. **Compile checks on GitHub**: a cheap Linux workflow that builds and runs the tests on every push.

### C. Advanced category
1. **Custom Kernel**: type your own error-diffusion weights in a grid (or use it as a convolution).
2. **Custom Threshold Map**: paint/type an ordered-dither tile in the node (Image To Pattern stays).
3. **Shader (WGSL)**: your own per-pixel GPU code. Needs the GPU; shows compile errors on the node;
   does nothing (passes the input through) without a GPU.
4. **Expression on any setting**: type a formula like `sin(t*2)*0.5+0.5` in "Animate settings"
   instead of wiring an LFO.
5. **Process in colour space**: an option on effect nodes to run them on one channel or in
   Lab / OKLab / HSV / YCbCr and convert back.
6. **Error-diffusion colour space**: sRGB, linear, Lab or OKLab for Error Diffusion and Coherent
   Diffusion.
7. **Seeds**: every random node shows its seed; a global "Lock seeds" stops Randomise touching them.
8. **Group knobs, extended**: one knob drives several settings, each with its own range and curve.

### D. Compression artifacts / errors (6 new nodes)
1. **Codec Round-trip**: really encodes with ffmpeg (H.264, HEVC, MPEG-2, MPEG-4 Part 2, MJPEG,
   VP8) at a chosen bitrate/quality, then decodes. Slowest node; runs on the current frame.
2. **Chroma Subsampling**: 4:2:2 / 4:2:0 / 4:1:1 colour bleed, with optional bad upsampling.
3. **Stream Damage**: macroblocks swap, repeat, freeze or go grey, and damage persists until a
   "keyframe" every N frames (packet-loss look).
4. **Bit Rot**: encodes the frame (JPEG or PNG), flips random bits in the bytes, decodes what
   survives; if decoding fails it keeps the last good frame.
5. **Interlace**: field drop, field duplication, swapped field order, combing.
6. **Wavelet Crush**: JPEG 2000-style blur and ringing from discarding wavelet detail.

## Order of work (inside the single drop)
1. Compile checks on GitHub (so later steps are checked automatically).
2. Compression nodes (self-contained, low risk).
3. Node extensions (A3-A10) and the two new nodes.
4. Advanced nodes and options.
5. Improvements (right-click menu first, then presets/Custom tab, reroutes, frames, snapshots,
   queue, proxy, autosave).
6. Help text, README, templates.

## Honest risks
- **I can't compile here.** This drop is large (likely several thousand lines), so expect a few
  rounds of compile errors on your Mac before it builds. The GitHub compile check helps.
- **Frames/comments** need drawing behind nodes; the patched node-editor copy makes this possible,
  but it's the least certain item.
- **Shader node** depends on the GPU driver; behaviour on Linux/Windows GPUs is untested.
- **Codec Round-trip** speed depends on ffmpeg; on video it may be too slow for live playback
  (fine for rendering).
- **Depth from Motion** quality is rough (it's a guess from motion, not real depth).

## What changed while building (corrections to the plan above)
- **JPEG Glitch** turned out not to be a real DCT (it shifts and corrupts blocks), so instead of
  extending it there is a new **DCT Crush** node (real 8x8 DCT with JPEG quant tables, per-channel
  quality, frequency dropping). JPEG Glitch is unchanged.
- **Aliasing**: Downscale uses a box filter (that smooths, it doesn't alias), so the "template" idea
  wouldn't work. It's a small **Aliasing** node instead (point sampling, optional rotation for moire).
- **Kuwahara "oriented"** became an **8-sector** mode (smoother, follows edges better); not a true
  anisotropic Kuwahara.
- **Process in colour space** is "Apply to" in the right-click menu: run the effect, then keep only
  one part of its result (brightness, colour, hue, saturation, R/G/B) and the rest from the input.
- **Group knobs, extended** is a per-driver **curve** setting (each driven setting bends the knob
  its own way) alongside its existing min/max.
- **Autosave with images**: images aren't stored in projects, so autosave writes each node's picture
  as a PNG in the temp folder (only when it changed) and recovery loads them back.
- **Reroute dots** reuse the engine's pass-through (Bypass), which now passes any wire type.
- **Custom tab**: double-click to add (no drag-in yet).
- **Proxy video**: two-image nodes fed by Video B during a full-size render get proxy-size B frames;
  untested whether every two-image node resizes them cleanly.

## Not in this build
Node SDK (planned separately); web demo and video_edition changes.
