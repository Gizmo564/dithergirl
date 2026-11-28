# Dither — Video Edition (experimental fork)

This directory is a **self-contained fork** of the Dither app that adds
video processing. It's kept separate from the stable app in the parent
directory so the experimental video code can't destabilize the version
you know works.

- **Stable app** (parent dir, no video): `cd ..` then
  `cargo run --release -p dither-app`
- **This video edition**: from *inside this `video_edition/` folder*:

```sh
cargo run --release -p dither-app
```

(That builds and runs the copy of the app that lives here, which includes
the Video panel. The two folders are independent Cargo workspaces, so
building one never touches the other.)

## Using the video feature

1. In the Node Editor, find the **Video** section in the right-hand panel.
2. **Load Video...** — pick a clip. Its frames are extracted and the first
   one is loaded as the graph's source image.
3. Drag the **working frame** slider to pick a representative frame, and
   build/tune your node graph on it (live preview as usual).
4. **Render Video...** — pick an output `.mp4`. The app runs your exact
   graph over every frame and re-encodes it (original audio preserved).

## Video-specific nodes (in the Node Library)

- **Video Frame In** (Sources) — outputs the current video frame as an
  image. While editing it's the frame you scrubbed to; during render it's
  each frame in turn. Use it in place of Image Input when working on a
  video (Image Input still works too — the loaded frame feeds both).
- **Video Frame Out** (Output) — behaves exactly like Image Output for
  the live preview (click "Preview This Output" to make it the previewed
  result). When you Render Video, whatever feeds this node becomes each
  written frame.
- **Curve** (Modulation) — keyframing. Outputs a Modulation value that
  follows a shape you draw on a little graph spanning the whole clip.
  Drag the points; double-click empty space to add a point; "Reset"
  restores a straight ramp. **Time** advances as the video plays (and
  follows the working-frame slider while you edit), so the value animates
  across the render. Because a Curve's output is just a Modulation, you
  plug it into any parameter's modulation drawer — and you can combine it
  with a spatial **Field** or **Sensor** via **Mod Math** for effects
  that are *animated over time AND vary by location* (e.g. "ease this up
  over the video, and make it stronger where the image is bright").

A typical video keyframing graph:

```
Video Frame In ─► [your effect nodes] ─► Video Frame Out
                        ▲
        Curve ─► (a parameter's Modulation input)
```

## Per-time (keyframable) modulation on geometric parameters

Some parameters have no "per-location" meaning but *can* change over time
— a blur radius, a mosaic cell size, a perspective skew. These now have a
modulation input too (open the node's "Modulation inputs" drawer): wire a
**Curve** into it and the parameter animates across the video. The field
is reduced to a single value per frame (its average) and scales the
parameter uniformly, so a Curve value of `1.0` = the parameter as set,
`0.5` = half, `0` = none. Currently enabled on **Blur** (radius),
**Mosaic** (cell size), and **Perspective Skew** (skew); more geometric
nodes can be added the same way.

(A spatial Field/Sensor also works here — it just gets averaged to one
number — but the natural driver for these is a Curve.)

## New creative nodes (Dither Boy push, batch 1)

Added to the Node Library:

- **Contour Lines** (Dither) — iso-luminance banding drawn as flowing
  contour lines. The key node for the reference-image look. Params: bands,
  thickness, invert.
- **Halftone** (Dither) — classic angled dot screen; dots grow with local
  darkness. Params: cell size, angle, invert. (Foundation for CMYK later.)
- **Chromatic Aberration** (Glitch) — radial RGB lens fringing.
- **Bloom** (Blur & Stylize) — glow: blurs bright regions and screens them
  back. Params: threshold, radius, intensity.
- **Extract Channel** (Color & Tone) — pull one component out as grayscale
  (Red/Green/Blue/Luma/Hue/Saturation/Value).
- **Combine Channels** (Color & Tone) — merge three grayscale sources into
  one image as R/G/B or H/S/V (inverse of Extract Channel).
- **Video Frame In B** (Sources) — a SECOND video's current frame. Load it
  with **Load Video B** in the Video panel. Feed it into a Displace map to
  warp video A by video B, or into any node that takes an image. Its frames
  advance in lockstep with the primary video (clamped to B's length).

## New creative nodes (Dither Boy push, batch 2)

Palette & dithering:

- **Built-in Palette** (Dither) — a ready-made retro palette source
  (Game Boy, CGA, PICO-8, CMYK, Grayscale-4, Sepia, Teletext, B&W). Feed
  it into **Palette Quantize** or **Palette Dither**.
- **CMYK Halftone** (Dither) — full four-plane process halftone at the
  classic screen angles (C 15° / M 75° / Y 0° / K 45°) — the color
  rosette print look. Param: cell size.
- **Riemersma Dither** (Dither) — error diffusion along a Hilbert
  space-filling curve; organic, no directional artifacts.
- **Error Diffusion** gained four more kernels (Burkes, Sierra Two-Row,
  Sierra Lite, Stevenson-Arce — nine total) and a **Serpentine** toggle
  that alternates scan direction to break up diagonal "worm" artifacts.

## New creative nodes (Dither Boy push, batch 3)

- **Flow Field** (Dither) — engraving/hatching: short dark strokes drawn
  along the image's contours, denser where it's darker. Params: spacing,
  length, invert.
- **ASCII Dither** (Dither) — replaces cells with characters from a
  light-to-dark ramp based on local brightness. Params: cell, invert.
- **Gradient Map** (Color & Tone) — remaps luminance through a color ramp
  (wire a Built-in Palette into its `palette` port) — the clean way to
  duotone/tritone.
- **JPEG Glitch** (Dither) — blocky, banded low-quality-JPEG artifacts
  from 8×8 block averaging and posterization. Param: quality.

**SVG export** (Presets mode → "Export SVG…"): the current result as a
resolution-independent SVG (row run-length rects). Crisp at any zoom —
ideal for 1-bit / duotone dithers headed for print or the web.

## Round: stability, Line Contour, glitch, node maps, autosave

- **Line Contour** (Dither) — lays down straight horizontal or vertical
  lines and deforms them by brightness so they flow like iso-lines /
  topographic contours (the "start straight, melt to the contours" look).
  Params: spacing, thickness, deform amount, vertical, invert; plus a
  **modulation** input that scales the deform amount.
- **JPEG Glitch** overhauled — no longer washes the image out. New params:
  **Corruption** (fraction of 8×8 blocks that tear), **Shift** (how far
  torn rows slide — datamosh scanline tearing), and **Seed**. Quality now
  preserves detail (blends toward the block average instead of replacing
  it) so low quality is blocky/banded rather than flat gray.
- **Crash fix**: preview images larger than the GPU's 8192-px texture
  limit used to hard-crash with a wgpu validation error. The on-screen
  preview is now automatically downsampled to fit; exports are full-res
  and unaffected.
- **Curve node** dragging fixed — the grabbed point is locked for the
  whole drag (no more losing it mid-move) and the graph only re-evaluates
  once, on release, instead of on every sub-pixel move, so it no longer
  freezes/stutters.
- **Node Maps** — "Save Node Map…" writes just the graph (no image) as a
  reusable `.dithergraph` file; "Load Node Map…" applies a saved map to
  whatever image/video is currently open. Save these as reusable "looks."
- **Autosave** — the working graph is written to a crash-recovery file
  every 30 seconds; "Recover Autosave" reloads it after an unexpected exit.

## Round: more creative nodes + library UX

New nodes:

- **Tone Curve** (Color & Tone) — remap the image's brightness through an
  editable curve (RGB / Luma / single channel); reuses the curve editor.
- **Polar Coordinates** (Distort) — wrap the image into a circle or
  unwrap it; turns Stripes/Contour/Line output into radial/circular
  patterns.
- **Kaleidoscope** (Distort) — fold the image into mirrored wedges for
  radial symmetry.
- **Twirl** (Distort) — swirl around a center, falloff to a radius; has a
  modulation input.
- **Temporal Noise** (Sources) — animated value-noise image that evolves
  over the clip (scrub/render to see it move). Dither it, use as a
  Displace map, or overlay it.
- **Feedback / Echo** (Glitch) — mixes each frame with a decayed copy of
  the previous output for motion trails. Advances per rendered frame (and
  as you scrub the working-frame slider); "Reset trail" clears it, and
  each Render Video starts clean. Modes: Lighten (glowing trails),
  Average (ghosting), Over.
- **Halftone** gained a **shape** dropdown: Dot, Line, Square, Diamond,
  Cross.

Node Library UX:

- **Search box** at the top filters nodes by name or description across
  every category — type, then click **Add** or double-click a result.
  This is the reliable way to find and place a node.
- **Category tabs** ("All" + one per category) replace the single long
  scroll, so you can jump straight to Dither, Distort, Glitch, etc.

## Batches 2-7

**New nodes**
- **Noise** (Sources) — Perlin fBm, Ridged, Worley cells, Worley edges;
  scale/octaves/seed, and Speed animates it over a video or animation.
- **Color Ramp** (Color & Tone) — multi-stop gradient map with a visual
  editor: click the bar to add a stop, drag dots, click one to recolor or
  remove; Reverse + presets (Neon, Fire, Ice, Sepia, Game Boy, B&W).
- **Apply LUT** (Color & Tone) — load a `.cube` (1D or 3D) or a Hald CLUT
  image, with a mix slider. **Bake LUT...** (Preview panel) saves your
  graph's color transform as a 33-point `.cube` for other apps.
- **Audio Reactive** (Modulation) — load a song (or any video with audio);
  outputs a Modulation value following its Level / Bass / Mid / Treble
  over the timeline, with gain, smoothing and a floor. Tick **Soundtrack**
  to use that audio in rendered videos/animations.

**Workflow**
- **Linear-light dithering** toggle (Preview panel): gamma-correct
  black/white dithering so midtones read at the right brightness.
- **Undo / Redo** (Cmd/Ctrl+Z, Cmd/Ctrl+Shift+Z or Cmd/Ctrl+Y, and
  toolbar buttons), 100 steps; loaded images survive undo.
- **Delete** selected nodes (Delete/Backspace), **Duplicate** (Cmd/Ctrl+D),
  **Space** or **Shift+A** opens the add-node menu at the cursor. **P** solo-previews the selected node (the per-node Preview button now only appears on selected nodes).
- **Node groups**: Save Group... writes the selected nodes + their wires
  to a `.dithergroup`; Insert Group... drops one into any graph.
- **Cmd/Ctrl+S** save project, **Cmd/Ctrl+O** open, **Cmd/Ctrl+E** export.
- **Scopes** (Preview panel): live histogram (R, G, B, luma) and waveform.
- **Animate the current still**: frames + fps, a time scrubber for stills,
  and Render Animation... to MP4 (with soundtrack) or animated GIF.
- **Batch Folder...**: run every image in a folder through the current
  look.

**Performance**
- Every per-pixel filter, generator and dither (except inherently serial
  error diffusion) now runs across all CPU cores. Box blur (and everything
  built on it: Sharpen, Bloom) is O(1) per pixel regardless of radius.
- The evaluation engine is kept alive between edits: only nodes whose
  parameters, wiring or inputs actually changed are recomputed, everything
  else is served from cache. Tweaking a node near the end of a long chain
  no longer re-runs the whole chain.
- Video/animation renders no longer freeze the app: frames render in
  small slices with a live progress bar, preview and Cancel, and encoding
  runs on a background thread.
- Renders stream frames directly between ffmpeg and the graph (no
  per-frame PNG files written or read), and encoding uses the Mac's
  hardware H.264 encoder (VideoToolbox) when available, falling back to
  software x264 automatically. The status line says which was used.

## Round: usability batch 1

- **Right-click the canvas** to open a searchable "add node" popup that
  drops the chosen node right where you clicked (Escape or click-away to
  dismiss).
- **Solo preview**: every image node now has a "Preview" button that makes
  it the active preview output, so you can inspect any stage of the chain
  without wiring an Image Output.
- **Auto preview quality**: the Preview panel has an **Auto** toggle (on by
  default) that picks Full/Half/Quarter to keep the live preview
  responsive (~30 fps), and shows the current eval time. Exports always
  render at full resolution.

## Exporting your result

- **Export Image… / Export SVG…** live in the top toolbar and now work in
  **both** Presets and Node Editor modes (previously they only appeared in
  Presets mode, so graphs had no image export). In Node Editor mode the
  active output is re-rendered at full resolution on export, even if the
  live preview was downscaled for speed. Pick the Image Output you want as
  the active output first ("Preview This Output" on that node).
- **Video**: load a clip in the Video panel (right side of the Node
  Editor), build your graph on the working frame, then **Render Video…**
  applies the graph to every frame and encodes the result (honoring the
  Output fps override).

## Round: final polish

- **JPEG Glitch** reverted to the classic block-compression look by
  default (the one that shines after you lower brightness first). The
  datamosh row-tearing is now purely optional: **Corruption** and
  **Shift** both default to 0, so out of the box it's the old, useful
  effect.
- **Line Contour** gained a **Dot gap** param: 0 keeps solid lines, any
  positive value breaks the contours into dots/particles (denser in
  bright areas), for the dotted-figure/particle-field look from the
  reference images.
- **Combine Channels** now offers five color models instead of two: RGB,
  HSV, **HSL**, **YCbCr**, and **CMY** — so the three inputs can be
  recombined in whichever space you need.
- **Output fps** field in the Video panel: 0 keeps the source rate;
  set any value to re-encode the export at that frame rate (same
  duration; frames are duplicated/dropped to hit it — e.g. a choppy
  12fps look from a 60fps clip).

For the reference "particle contour figure": Line Contour with a small
Dot gap and a healthy Deform, into Duotone (or Gradient Map) on black,
then Bloom for the glow.

A recipe for the reference "melting contour" look:

```
Video Frame In ─► Levels (crush) ─► Contour Lines ─► Domain Warp ─► Duotone ─► Video Frame Out
                                                          ▲
                              Sensor[Brightness] ─► (Domain Warp mod_amount)
```

## Requirements

Video uses the system **ffmpeg** and **ffprobe** binaries (it shells out
to them; it does not link ffmpeg). Install them first:

```sh
brew install ffmpeg      # macOS
```

If they aren't on your `PATH`, the app will say so in the status line and
the rest of the app still works normally.

## Notes / current limitations

- Rendering runs on the UI thread, so the window is unresponsive while a
  long clip encodes (the status line shows start and finish).
- This fork also carries all the same not-yet-hardened changes as the
  stable app plus the video code, so treat it as experimental. If a build
  error appears, it's most likely in the video wiring or the library
  split (`lib.rs` / `main.rs`) — paste it back and it's a quick fix.

## Datamosh family + two-image nodes

New in this round (Glitch and Combine tabs):

| Node | What it does |
|---|---|
| **Datamosh** | Codec-style mosh: from the *start frame* on, the picture stops refreshing and the held image is dragged by the clip's own block motion vectors. |
| **Datamosh Transition** | At the start frame the picture becomes the `keyframe` input (a still, or Video Frame In B), then it's moved by the main clip's motion -- "A melts into B". |
| **Motion Smear** | Smooth, interpolated vectors with soft sampling -- liquid smear instead of blocks. |
| **Datamosh Bloom** | Captures the first motion after the start frame and repeats it every frame (the swelling repeated-P-frame look). |
| **Motion Transfer** | Motion measured on the `motion` input moves the main input's picture. |
| **Modulated Mix** | Blend B onto A (13 blend modes) with per-pixel amount = amount x mask image x modulation. |
| **Signal Mod (A x B)** | Ring mod, AM, FM (phase shift), interference fringes, heterodyne beats, XOR. |
| **Transfer (B onto A)** | Colour mood, histogram match, brightness from B, colour from B, detail/texture from B. |

Datamosh controls: block size, search range, amplify (>1 exaggerates), residual (0 = pure mosh, 1 = mostly real frame),
heal (slow recovery), **start frame** (frames before it pass through), **Start here** (sets start = current working frame),
and **Reset** (fresh keyframe). State advances when you scrub or render, and is reset at the start of every render.

"Image B drives a parameter of A" already works: Video Frame In B / Image Input -> **Sensor** -> any modulation port.

## Control, time and workflow round

| Node / feature | What it does |
|---|---|
| **LFO** (Modulation) | Sine / triangle / saw / square / stepped random / smooth random between min and max, at a rate in Hz of timeline time. |
| **Beat Pulse** (Modulation) | Jumps to 1 on each beat and decays (attack/decay). Beats come from an audio file (Bass = kicks, Mid = snares, Treble = hats; sensitivity + min gap) or a BPM metronome. |
| **Image Stats** (Modulation) | Brightness, saturation, R/G/B, contrast, edge amount or **motion amount** (change since last frame) of the whole image, x gain. |
| **Time Displace (Slit-scan)** (Glitch) | Each region shows a different past frame (rows, columns, radial, random blocks, or a map image's brightness), up to 64 frames back. Builds as you scrub/render. |
| **VHS / Tape** (Glitch) | Chroma bleed, tracking bands, line wobble, head-switch noise, snow/streaks, faded colour; animates. |
| **Image To Pattern: Equalize** | New checkbox (on for new nodes): spreads the cells evenly so any image works as a custom dither screen with correct tones. |
| **A/B Compare** | Preview panel "Compare: Use selected" (or **Shift+P**) shows another node on the far side of a wipe line; slider + left/right or top/bottom. Display only. |
| **Group** | Select nodes, **Cmd/Ctrl+G** (or toolbar "Group"). Up to two image wires coming in become inputs A/B, the image leaving becomes the output. Four knobs on the group drive **Group Knob** nodes inside. **Ungroup** (button or Cmd/Ctrl+Shift+G) to edit, then regroup. |

Only image wires can cross a group's edge. Groups can be nested (group a selection that already contains groups,
or Open a group and group nodes inside it), and stateful nodes (Feedback, Datamosh, Time Displace, motion stats)
inside groups advance frame-by-frame like anywhere else.

## Gap-fix round

1. **Playback** -- Video panel **Play/Pause** (Shift+Space) with Loop. Plays the video, or the still's animation
   (frames/fps above "Render Animation"). Every frame is stepped (never skipped) so Feedback, Datamosh, Time
   Displace and motion stats behave exactly as in a render; if the graph is slower than the clip, playback just runs
   slower (the achieved fps is shown).
2. **Animate any setting** -- select a node: an **Animate settings** drawer lists every numeric setting that node
   uses. "+ Animate a setting", pick the setting and a modulation source (LFO, Beat Pulse, Curve, Audio Reactive,
   Image Stats, ...), and set the from/to range. Saved with the project. (Applies to top-level nodes, not inside groups.)
3. **Open groups in place** -- Group node **Open** button: edit the inside on the canvas, with its inputs frozen to
   the frame you entered on. **Back to parent** (or Esc) writes the changes back; Cmd/Ctrl+Z undoes the whole edit.
   Saving while inside a group saves the full project. Rendering requires leaving the group first.
4. **Global soundtrack** -- Video panel "Soundtrack: Load...": exported with renders and used by any Audio Reactive /
   Beat Pulse node that has no file of its own. Beat Pulse also gained a "Soundtrack" checkbox. Saved in the project.
5. **Starter graphs** -- toolbar **Starters...**: Datamosh transition, VHS + beat flash, Motion slit-scan,
   LFO-wobbled dither, Liquid motion smear. Uses your current image or loaded video.
6. **Tests** -- `cargo test -p dither-core` runs unit tests for motion estimation, datamosh, mixes, transfer,
   XOR, LFO shapes, image stats, time displacement, VHS and beat detection.
7. **Heavy nodes** -- motion search runs at half resolution above ~1.2 MP and quarter above ~6 MP (vectors scaled
   back up), so HD/4K datamosh is several times faster; Time Displace history is capped at ~1.5 GB.

## Video Frame Picker + trim

* **Video Frame Picker** (Sources): one frame of Video A or B -- a **fixed frame** (freeze-frame; "Use current"
  grabs the working frame; great as a Datamosh Transition keyframe) or an **offset from now** (-10 = ten frames ago,
  for echoes/delays; combine with Modulated Mix). Its frame number can also be animated (Animate settings).
* **Video Frame In** has **Start / End** (seconds, End 0 = to the end, "here" buttons use the working frame).
  Playback loops within that range and Render Video renders only it, with the soundtrack offset to match.

## Templates + zoom fix

* **Templates...** (toolbar) opens a searchable gallery of ready-made looks: Classic Mac 1-bit, Game Boy, PICO-8,
  CGA, Teletext, Newspaper halftone, CMYK print, Risograph duotone, Bayer screen, 90s VHS, 4-level gray. **Use**
  replaces the graph (keeps your image/video and soundtrack; Cmd/Ctrl+Z goes back). Save your own graph as a
  template (name / description / tags) -- they're written to `~/DitherTemplates/*.dithertemplate`, which you can
  share; "Import file..." adds someone else's.
* Template format: JSON with `name`, `description`, `tags`, and a `graph` whose nodes only list `template`, `x`,
  `y` and the settings that differ from defaults (everything else is filled in). Built-ins live in
  `crates/dither-app/templates/`.
* **Zoom**: node settings areas now follow the zoom (they were pinned to the library's fixed 200 px box, so nodes
  kept their width while everything else scaled); fixed-size widgets (curve/gradient editors, audio plot, text
  fields) scale too.

## Reference-look templates + pro features round

**New templates** (Templates... window, listed first): *Neon contour (flowers)*, *Magenta particle figure*,
*Retro 3D palette (90s game)*, *Cyan zigzag scan*, *Hologram scan (video)* -- built from the reference images/clip.

**New nodes / features**
* **Live Camera / Screen** (Sources): webcam or screen via ffmpeg AVFoundation; pick the device, size and fps.
* **Controller (MIDI / OSC)** (Modulation): MIDI CC / notes / pitch bend from every connected device, or OSC on
  UDP port 9000. Press **Learn** and move a control. Wire it anywhere or use it in Animate settings.
* **Shape Mask** and **Paint Mask** (Sources): rectangle / ellipse / gradients with soft edges, or paint directly
  on the preview (tick "Paint on preview", select the node, drag; Erase mode). Feed them into Mask / Modulated Mix.
* **Keyframes on any setting**: in a node's *Animate settings*, set the slider, move the timeline, press
  **Key here**; repeat. Keys interpolate linearly and override the source; a strip shows keys and the playhead.
* **Pixel Script** (Colour/Tone): your own per-pixel effect -- R/G/B expressions using `r g b l x y t`, with examples.
* **Exports**: Render Video / Animation can write **MP4**, **ProRes 4444 .mov (with alpha)**, **GIF** with one
  optimised palette, or a **PNG sequence** (`name_00000.png`...). (Export SVG was already in the top bar.)
* **Packaging**: `sh scripts/make_mac_app.sh` builds `dist/Dither.app` (ad-hoc signed, finds Homebrew ffmpeg).
  First launch shows a **Welcome** guide (reopen with **Help**).

Not done this round: running the whole graph on the GPU (see chat).

## GPU

Toolbar **GPU** checkbox (shows your graphics card). When on, Line Contour (incl. line noise), Blur, Bloom and
Ordered Dither run as wgpu compute shaders; every other node -- and any GPU error -- falls back to the CPU
automatically, with the same output (blur is bit-identical; line contour may differ by a stray edge pixel).
Line Contour also gained **Line noise** (smooth animated per-line bumps) and there's a **Scan Jitter** node.

## Line-art & general Fx nodes, Settings

New nodes (all share one generic engine node, `dither-core/src/dither/fx.rs`; every setting can be animated):
Line Taper / Fade, Particle Scatter, Edge Trace Lines, Chromatic Line Split, Afterglow (Phosphor), Depth from
Image, Subject Isolation, Glow Streaks, Text / HUD (built-in 5x7 pixel font, typewriter + cursor), Halftone Lines
(Engraving). Pixel-sized settings follow the preview resolution like the other nodes.

**Settings** (toolbar) now holds the view/zoom/pan controls, **Use the GPU** (remembered between launches in
`~/DitherTemplates/settings.json`; when off the GPU isn't even started), auto preview resolution, Save/Insert node
groups, and the getting-started guide.

Reference templates were rebuilt with Subject Isolation, Line Taper, Particle Scatter, Afterglow and the HUD text.

## Pro-parity round

* **More algorithms**: Error Diffusion gained False Floyd-Steinberg, Fan, Shiau-Fan, Shiau-Fan 2, Atkinson Wide and
  1D horizontal/vertical (16 kernels, step with < >). New **Dither Lab** node: 30 threshold-pattern dithers (white /
  interleaved-gradient / R2 noise, arithmetic add & xor, Bayer 2-16, dispersed & clustered matrices, halftone, Euclidean,
  diamond, cross and hex dots, rings, spiral, lines, crosshatch, waves, checker, bricks, triangles, random cells, grain)
  with 2-16 levels, per-channel colour, pattern size and angle. Together with the existing dithers: 60+ algorithms.
* **Palette Editor** node: grab the picture's colours ("From picture" or live), presets, .hex/.gpl import & export,
  edit any swatch, lock swatches and Shuffle the rest, sort, bits-per-channel colour depth.
* **Randomise**: per-node "Randomise settings" with per-setting locks; toolbar Randomise / Shift+R for all selected.
* **Keyframe easing**: Linear, Ease in, Ease out, Ease in-out, Hold.
* **Preview updates on release** (Settings) for heavy graphs / slow machines.
* **Playback cache** (Video panel "Cache"): frames are kept after the first loop so playback runs at full speed.
* **Temporal Noise patterns**: smooth, static snow, blocky, scanline, rolling bar, interlace flicker, vertical
  streaks, signal dropouts, film grain, checker flicker.

## Pre-render, arrows, pause, GPU expansion, template thumbnails

* Video panel: **Pre-render** renders every frame into the playback cache (progress bar, Stop) so Play runs at
  full speed; **Pause preview** holds updates while you make several changes.
* **Left/Right arrows** step the selected node's algorithm (Error Diffusion kernel, Dither Lab pattern, Temporal
  Noise pattern).
* **GPU** (Settings > Use the GPU, CPU fallback always): now also Sharpen, Edge Trace Lines, Depth from Image,
  Subject Isolation (their blurs) and the **datamosh motion search** (all five datamosh nodes), on top of Line
  Contour, Blur, Bloom and Ordered Dither.
* **Templates window shows thumbnails** of every template rendered on your current picture (made in the background
  one per frame; refreshed when the picture changes).

## Experimental round (no generative AI, no ML look-matching)

New nodes: **Reaction-Diffusion**, **Cellular Automata** (Life / HighLife / Seeds / Day & Night), **Particle Flow**
(particles stream along contours with trails), **Coherent Diffusion** (error diffusion with frame-to-frame memory:
calm or deliberately boiling), **Scope Lines** (oscilloscope traces; animate amplitude from audio for audio-to-image).
Smarter beat detection (median-based adaptive threshold). **Plotter SVG** export (Preview panel). **Performance mode**
(Settings): full-screen preview window for a projector + scene slots (Shift+1..9 save, 1..9 recall).
**Accent colour menu** in Settings (8 accents). Still to come: optical-flow datamosh, depth from motion, classic
graph-cut subject masks, variations grid.

## Polish round: Help, per-mask effects, brand drop-in, speed

- **Help menu** (toolbar): keyboard shortcuts (`?`), user guide (`F1`), searchable node reference,
  explain selected node (`Shift+F1`), welcome screen, system check (ffmpeg / ffprobe / GPU / settings folder),
  open settings folder, copy diagnostics, About.
- **Subject / Background** node (Combine): per-mask effects. Wire a subject chain, a background chain and a
  mask, or leave the mask empty and wire the original picture to `source` for an automatic cut-out. Feather,
  choke (grow/shrink), invert, background level, and a view switch (result / mask / subject / background).
  New template: *Subject vs background*.
- **Brand drop-in**: name, wordmark, tagline and links live in `crates/dither-app/src/brand.rs`; drop
  `icon.png` / `logo.png` into `brand/` (see `brand/README.md`). The packaging script picks up the name,
  bundle id, version and icon automatically.
- **Faster engine**: images now travel between nodes as shared buffers, so caching and fan-out no longer copy
  whole frames (about 8 MB per copy at 1080p); sources downscale without a full-size copy first; node
  thumbnails only regenerate for nodes whose output changed; dirty-marking is linear instead of quadratic;
  group signatures are memoised; Blend runs in parallel.
- Number keys: `1` / `3` toggle the library / preview panels; in Performance mode they recall scenes instead.
- Clean-up: removed the retired `dither-video` crate and duplicate helper functions; dependencies are
  optimised in debug builds.

## Masks everywhere

- Every effect node now has an **effect mask** input. Wire any mask into it and that node's effect only
  appears where the mask is white; invert, feather and amount controls appear on the node once it's wired.
  Stack several nodes with different masks to build up regions as finely as you like.
- New **Masks** category in the library: Shape Mask, Paint Mask, Subject Isolation, Mask, plus
  **Key Mask** (luma / hue / saturation / channel key) and **Mask Math** (add, intersect, subtract,
  difference, multiply, then black/white point, grow/shrink, feather, invert).
- "Subject / Background" is now **Mask Merge** (inputs: inside, outside, mask, source) with an amount setting.

## Clean-up pass 2

- Motion search (datamosh) now keeps refining at each step size until it stops improving, on CPU and GPU.
  The old one-move-per-step search often landed a pixel or two off, which is what the failing test caught.
- Hidden from the library, finder and add menu (old projects still load and work): Temporal Noise (use
  Noise with Speed), Random Threshold (Dither Lab: White noise), Mask (Mask Merge or any node's effect mask).
- Removed dead code (`apply_theme`, a legacy error-diffusion routine) and a duplicated GPU lookup.
- Keyboard shortcuts audited: no clashes (Esc closes the add menu first, then leaves a group).
