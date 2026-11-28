# Dither Girl: redesign edition

This folder is a full copy of `video_edition` with the new interface from the combo mockup. The original
folder is untouched, so if anything here misbehaves you can keep using `video_edition`.

## Build

```
cd ~/dither_app/redesign_edition
cargo build --release
sh scripts/setup_node_editor_fork.sh
cargo build --release && cargo run --release
```

The first build compiles everything from scratch (this folder has its own `target`), so expect a few
minutes. The middle step is a one-time setup for the new wires (see below); you can skip it and the app
still works with plain wires.

## What changed

- **Menu bar** replaces both toolbars: the wordmark, then File / Edit / Graph / View / Render / Help,
  and on the right a search box (Cmd+K), a status pill (size, GPU/CPU, ms per frame), the Render
  button (shows progress while rendering) and the Accent menu.
- **Command palette (Cmd+K)**: search nodes, actions, templates and recent projects in one box.
  Enter adds a node right after the selected one and wires it in. Prefixes: `>` actions only,
  `#` templates, `@` jump to a node already in the graph.
- **Library**: collapsible categories (click a header), two-column tiles with a live thumbnail of what
  each node does, all rendered from the same sample photo. Drag a tile onto the canvas or
  double-click it.
- **Right panel**: the preview on top, then the project controls (video, soundtrack, animation,
  preview quality, compare, scopes). Each node keeps its settings on the node itself.
- **Timeline** across the bottom: transport (start, play, loop, timecode, frame / fps), pre-render
  and cache, then tracks: the source, the soundtrack with detected beats, and one track per animated
  setting with its curve and keyframe diamonds. Drag a diamond to move a keyframe; click or drag
  anywhere else to scrub.
- **Wires** (after the setup script): coloured by data type, drawn under the nodes. Wires touching
  the selected node glow in the accent colour and carry moving perforations (View > Animated wires
  turns the motion off).
- **Look**: Graphite theme by default, roomier spacing, monospace numbers on sliders and values.
- **Presets screen** is still there: View > Classic Presets Screen (and "Back to the editor").
- **Right-click a node** for its menu: save / load preset, reset, add or remove the effect mask,
  Apply to (one part of the colour), bypass, collapse, preview, compare, animate & randomise, lock
  seed, put in a frame, duplicate, delete, explain. Right-click empty canvas still adds a node.
- **Custom** section at the top of the library: your saved presets and groups (import / export as
  files). **Reroute** dots and **frames** (labelled boxes behind nodes) for tidying.
- **A/B snapshots** (Graph > Store as A / B, then `\` to flip), a **render queue** (Render > Render
  Queue), **proxy video** (File > Load Video as Proxy) and autosave that also keeps loaded pictures.

## Sample photo for thumbnails

Thumbnails use `brand/sample.jpg` if it exists, otherwise a painted stand-in. To use the CC0 photo
from the mockup, download it from
https://wordpress.org/photos/photo/1856939686/ (Small, 768x512) and save it as `brand/sample.jpg`.

## The wire setup script

`scripts/setup_node_editor_fork.sh` copies the node-editor library (egui_node_editor 0.10.0) out of
your Cargo cache into `third_party/`, changes about 15 lines so it hands its wire list to the app
instead of drawing plain wires, and adds a `[patch.crates-io]` line to `Cargo.toml`. To undo it,
delete `third_party/` and those two lines at the end of `Cargo.toml`.
