# Brand drop-in

Three steps to rename and re-logo the app.

1. **Name:** open `crates/dither-app/src/brand.rs` and edit `APP_NAME`, `WORDMARK` (lowercase text logo),
   `BUNDLE_ID`, `TAGLINE` and the optional links. Nothing else in the code hard-codes the name.
2. **Images:** put these files in this folder (all optional, PNG):
   - `icon.png`: app icon, square, 1024 x 1024, transparent background. Used for the window/Dock icon
     and turned into the macOS `.icns` by the packaging script.
   - `logo.png`: the wordmark/logo shown on the welcome screen and in About. Any width, ideally
     about 4:1 and at least 160 px tall, transparent background. If it's missing, the text `WORDMARK`
     with an accent-coloured dot is drawn instead.
3. **Rebuild:** `cargo build --release`, then `sh scripts/make_mac_app.sh` for the .app.

Don't change `DATA_DIR_NAME` once people use the app (their templates and settings live in that folder).

Optional: `sample.jpg` (or .png) here is the photo every library thumbnail is rendered from. Without it a
painted stand-in is used.
