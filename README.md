<p align="center"><img src="logo.png" width="180" alt="dithergirl logo"></p>

<h1 align="center">dithergirl</h1>

<p align="center">A free, open-source, node-based dithering, glitch and video-look tool.<br>
An open alternative to Dither Boy, written in Rust.</p>

> **Not affiliated with Dither Boy or Studio AAA.** "Dither Girl" is an independent hobby project.

## What it does

Build looks by wiring nodes together and see the result live: 150+ nodes covering dithering (error
diffusion, ordered, 30-pattern Dither Lab, halftones, palettes), colour, stylize, distortion, glitch
(datamosh, pixel sort, VHS, slit-scan), patterns (noise, reaction-diffusion, cellular automata),
masks (every effect node has an *effect mask* input), and modulation (LFO, beat detection, audio,
MIDI/OSC). Works on stills, video (via ffmpeg) and a live camera, with optional GPU acceleration.
Exports PNG/JPEG/SVG, plotter SVG, 3D LUTs, GIF, image sequences and video (MP4, ProRes with alpha).

## Folders

| Folder | What it is |
| --- | --- |
| [`redesign_edition/`](redesign_edition) | **The current app.** Menu bar, Cmd+K command palette, thumbnail library, track timeline, custom wires. Start here. |
| [`web_demo/`](web_demo) | A 17-node version that runs in the browser. Just open `index.html`. |
| [`video_edition/`](video_edition) | The previous version of the desktop app (same features, older toolbar layout). |
| `crates/` | The original stills-only app this grew from. |

## Build the desktop app (macOS; Linux/Windows untested)

Needs [Rust](https://rustup.rs). Video features need `ffmpeg` and `ffprobe` (`brew install ffmpeg`,
or put static builds in `redesign_edition/vendor/`).

```sh
cd redesign_edition
cargo run --release
```

The patched node-editor library for the custom wires is already in `redesign_edition/third_party/`.
`sh scripts/make_mac_app.sh` packages a double-clickable `.app` in `dist/`.
See [`redesign_edition/REDESIGN.md`](redesign_edition/REDESIGN.md) and
[`redesign_edition/README-VIDEO.md`](redesign_edition/README-VIDEO.md) for details.

## Web demo

Open [`web_demo/index.html`](web_demo/index.html) in any browser. It's one self-contained file, so you
can host it on GitHub Pages too (Settings > Pages > deploy from branch, then visit
`/web_demo/`).

## Licence

GPL-3.0, see [LICENSE](LICENSE). ffmpeg/ffprobe are not included in this repository; they're
separate programs with their own licences.
