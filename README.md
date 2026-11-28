<p align="center"><img src="logo.png" width="180" alt="dithergirl logo"></p>

<h1 align="center">dithergirl</h1>

<p align="center">A free, open-source, node-based dithering, glitch and video-look tool.<br>
An open alternative to Dither Boy, written in Rust.</p>

> **Not affiliated with Dither Boy or Studio AAA.** "Dither Girl" is an independent hobby project.

## What it does

Build looks by wiring nodes together and see the result live: 150+ nodes covering dithering (error
diffusion, ordered, 30-pattern Dither Lab, halftones, palettes), colour, stylize, distortion, glitch
(datamosh, pixel sort, VHS, slit-scan), patterns (noise, reaction-diffusion, cellular automata),
masks (any effect node can take an *effect mask*), compression artifacts (DCT, wavelet, chroma
subsampling, bit rot, stream damage, interlace, a real ffmpeg codec round-trip), an Advanced section
(custom kernels, threshold maps, WGSL shaders, formula drivers), and modulation (LFO, beat detection,
audio, MIDI/OSC). Works on stills, video (via ffmpeg, with proxy editing and a render queue) and a
live camera, with optional GPU acceleration. Right-click a node for presets, masks, framing and more.
Exports PNG/JPEG/SVG, plotter SVG, 3D LUTs, GIF, image sequences and video (MP4, ProRes with alpha).

## Download

Get the latest version from the [Releases page](https://github.com/gizmo564/dithergirl/releases):

- **Windows**: `DitherGirl-x.y.z-windows-setup.exe` (installer) or the portable `.zip`. Windows may show
  "Windows protected your PC" because the app isn't code-signed: click **More info > Run anyway**.
- **macOS**: `DitherGirl-x.y.z-macOS.dmg`. Drag the app to Applications, then the first time
  **right-click it > Open** (it isn't notarised by Apple). If macOS says it's damaged, run
  `xattr -dr com.apple.quarantine "/Applications/Dither Girl.app"`.
- **Linux**: `.AppImage` (any distro: `chmod +x` it and run), `.deb` for Ubuntu/Debian
  (`sudo apt install ./dithergirl_x.y.z_amd64.deb`), or the portable `.tar.gz`.

Windows, Linux and the portable builds include ffmpeg; the `.deb` installs it as a dependency.

## Making a release (maintainer)

1. `sh push.sh "what changed"` - bumps the patch version, commits, pushes and tags `vX.Y.Z`.
   GitHub Actions then builds Windows + Linux and attaches them to the release.
2. On your Mac: `cd redesign_edition && sh scripts/release_mac.sh vX.Y.Z` - builds the `.dmg` and
   uploads it to the same release (needs `brew install gh && gh auth login` once).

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

Try it online at **[dithergirl.0801564.xyz](https://dithergirl.0801564.xyz)**, or open
[`web_demo/index.html`](web_demo/index.html) locally. It's one self-contained file.

## Licence

GPL-3.0, see [LICENSE](LICENSE). ffmpeg/ffprobe are not included in this repository; they're
separate programs with their own licences.
