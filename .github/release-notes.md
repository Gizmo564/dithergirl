**dithergirl** is a free, open-source alternative to Dither Boy for dithering, glitch art and stylised video. Build a look by wiring nodes together and see the result update live. It works on still images, video and a live camera.

> dithergirl is an independent project and is **not affiliated with, endorsed by or connected to Dither Boy or Studio AAA**.

### Highlights

- **150+ nodes**: error diffusion, ordered and Bayer dithering, a 30-pattern Dither Lab, halftones, palettes, colour grading, distortion, glitch (datamosh, pixel sort, VHS, slit-scan), reaction-diffusion, cellular automata, particles and more.
- **Masks everywhere**: every effect node has an *effect mask* input, so any effect can be limited to part of the image. Masks come from brightness (Luma Mask), colour keys, shapes, painting or automatic subject isolation.
- **Animation and audio**: animate any setting with keyframes, LFOs, beat detection, audio levels or MIDI/OSC controllers, with a track timeline to edit them.
- **Video**: load clips, scrub, pre-render for smooth playback and render in the background while you keep working.
- **Export**: PNG, JPEG, SVG, plotter/laser SVG, 3D LUT (.cube), animated GIF, image sequences, MP4 and ProRes 4444 with alpha.
- **Fast**: optional GPU acceleration, with an automatic CPU fallback.
- **Try it first**: a lightweight [web demo](https://gizmo564.github.io/dithergirl/web_demo/) runs right in your browser.

### Downloads

| Platform | File | Notes |
| --- | --- | --- |
| **Windows** (64-bit) | `DitherGirl-*-windows-setup.exe` | Installer with Start-menu shortcut. A portable `.zip` is also available. |
| **macOS** | `DitherGirl-*-macOS.dmg` | Open the disk image and drag dithergirl to Applications. |
| **Linux** | `DitherGirl-*-linux-x86_64.AppImage` | Runs on most distributions: `chmod +x` and run. |
| **Ubuntu / Debian** | `dithergirl_*_amd64.deb` | `sudo apt install ./dithergirl_*_amd64.deb` |
| **Linux (portable)** | `DitherGirl-*-linux-x86_64.tar.gz` | Unpack and run `./dithergirl`. |

Video features use ffmpeg. It's included in the Windows, macOS, AppImage and portable builds, and the `.deb` installs it automatically.

### First launch

These builds aren't code-signed yet, so your system will warn you the first time:

- **Windows**: if SmartScreen says "Windows protected your PC", click **More info → Run anyway**.
- **macOS**: right-click the app and choose **Open**, then **Open** again. If macOS says the app is damaged, run
  `xattr -dr com.apple.quarantine "/Applications/Dither Girl.app"` in Terminal.

### Feedback

Found a bug or have an idea? Please [open an issue](https://github.com/gizmo564/dithergirl/issues).

---

Free software under the [GPL-3.0 licence](https://github.com/gizmo564/dithergirl/blob/main/LICENSE). ffmpeg is distributed under its own licence ([ffmpeg.org](https://ffmpeg.org)). Dither Boy is a product of Studio AAA; its name is used here only to describe what dithergirl is an alternative to.
