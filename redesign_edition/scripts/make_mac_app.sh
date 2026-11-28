#!/bin/sh
# Build a double-clickable Dither.app (ad-hoc signed) into ./dist.
#   cd ~/dither_app/video_edition && sh scripts/make_mac_app.sh
# ffmpeg: put self-contained (static) `ffmpeg` and `ffprobe` binaries in
# ./vendor/ and they're bundled inside the app, so it needs nothing
# installed. Without them the app falls back to Homebrew's ffmpeg.
set -e
cd "$(dirname "$0")/.."
# Name and bundle id come from crates/dither-app/src/brand.rs.
BRAND=crates/dither-app/src/brand.rs
NAME=$(sed -n 's/^pub const APP_NAME: &str = "\(.*\)";/\1/p' "$BRAND")
BUNDLE_ID=$(sed -n 's/^pub const BUNDLE_ID: &str = "\(.*\)";/\1/p' "$BRAND")
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' crates/dither-app/Cargo.toml | head -n 1)
[ -n "$NAME" ] || NAME=Dither
[ -n "$BUNDLE_ID" ] || BUNDLE_ID=app.dither.desktop
[ -n "$SKIP_BUILD" ] || cargo build --release
BIN=$(find target/release -maxdepth 1 -type f -perm -111 -name 'dither*' ! -name '*.d' | head -n 1)
[ -n "$BIN" ] || { echo "release binary not found in target/release"; exit 1; }
APP="dist/$NAME.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/$NAME"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>$NAME</string>
  <key>CFBundleDisplayName</key><string>$NAME</string>
  <key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleExecutable</key><string>$NAME</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSCameraUsageDescription</key><string>Live Camera input node.</string>
  <key>NSMicrophoneUsageDescription</key><string>Not used; required by the capture framework.</string>
</dict>
</plist>
PLIST
# Apps launched from Finder don't see Homebrew's PATH; add it for ffmpeg.
mv "$APP/Contents/MacOS/$NAME" "$APP/Contents/MacOS/dither-bin"
cat > "$APP/Contents/MacOS/$NAME" <<'SH'
#!/bin/sh
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
exec "$(dirname "$0")/dither-bin" "$@"
SH
chmod +x "$APP/Contents/MacOS/$NAME"
for t in ffmpeg ffprobe; do
  if [ -f "vendor/$t" ]; then
    xattr -d com.apple.quarantine "vendor/$t" 2>/dev/null || true
    cp "vendor/$t" "$APP/Contents/MacOS/$t" && chmod +x "$APP/Contents/MacOS/$t"
    echo "Bundled vendor/$t"
  else
    echo "Note: vendor/$t not found -- the app will use Homebrew's $t if installed."
  fi
done
# Brand images: copy brand/ into Resources, and build the .icns icon.
if [ -d brand ]; then
  mkdir -p "$APP/Contents/Resources/brand"
  cp brand/*.png "$APP/Contents/Resources/brand/" 2>/dev/null || true
fi
if [ -f brand/icon.png ]; then
  SET=$(mktemp -d)/AppIcon.iconset
  mkdir -p "$SET"
  for s in 16 32 128 256 512; do
    sips -z $s $s brand/icon.png --out "$SET/icon_${s}x${s}.png" >/dev/null
    sips -z $((s*2)) $((s*2)) brand/icon.png --out "$SET/icon_${s}x${s}@2x.png" >/dev/null
  done
  iconutil -c icns "$SET" -o "$APP/Contents/Resources/AppIcon.icns" && echo "Built app icon from brand/icon.png"
else
  echo "Note: brand/icon.png not found -- using the default icon."
fi
codesign --force --deep -s - "$APP" 2>/dev/null || echo "(codesign skipped)"
echo "Built $APP -- drag it into /Applications."
