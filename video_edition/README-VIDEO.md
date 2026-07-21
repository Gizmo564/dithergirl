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
