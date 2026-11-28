Drop static macOS builds of `ffmpeg` and `ffprobe` here (single self-contained
binaries -- Homebrew's are NOT self-contained, they depend on other Homebrew
libraries). Then:

    sh scripts/make_mac_app.sh

bundles them inside dist/Dither.app, so the app runs on Macs without ffmpeg
installed. `cargo run` also finds them here.

Licensing: ffmpeg is LGPL/GPL. Bundling the binary next to the app is fine for
personal use and open-source distribution; if you ever sell the app, use an
LGPL build and include ffmpeg's licence + source link.
