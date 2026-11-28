#!/bin/sh
# Build the macOS app on this Mac, wrap it in a .dmg and upload it to the
# GitHub release for a tag (the Windows/Linux builds come from GitHub Actions).
#
#   cd ~/dither_app/redesign_edition
#   sh scripts/release_mac.sh v0.2.0            # this Mac's architecture
#   UNIVERSAL=1 sh scripts/release_mac.sh v0.2.0  # Apple Silicon + Intel in one app
#
# Needs the GitHub CLI, signed in once:  brew install gh && gh auth login
set -e
cd "$(dirname "$0")/.."
TAG="${1:?usage: sh scripts/release_mac.sh v0.2.0}"
VERSION="${TAG#v}"
command -v gh >/dev/null || { echo "Install the GitHub CLI first: brew install gh && gh auth login"; exit 1; }

if [ -n "$UNIVERSAL" ]; then
  rustup target add aarch64-apple-darwin x86_64-apple-darwin
  cargo build --release --target aarch64-apple-darwin
  cargo build --release --target x86_64-apple-darwin
  mkdir -p target/release
  lipo -create -output target/release/dither-app \
    target/aarch64-apple-darwin/release/dither-app target/x86_64-apple-darwin/release/dither-app
  echo "Note: a bundled vendor/ffmpeg only runs on its own architecture; other Macs fall back to Homebrew's ffmpeg."
else
  cargo build --release
fi
SKIP_BUILD=1 sh scripts/make_mac_app.sh

NAME=$(sed -n 's/^pub const APP_NAME: &str = "\(.*\)";/\1/p' crates/dither-app/src/brand.rs)
APP="dist/$NAME.app"
DMG="dist/DitherGirl-$VERSION-macOS.dmg"
STAGE=$(mktemp -d)
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
rm -f "$DMG"
hdiutil create -volname "$NAME" -srcfolder "$STAGE" -ov -format UDZO "$DMG" > /dev/null
rm -rf "$STAGE"
echo "Built $DMG"

gh release view "$TAG" > /dev/null 2>&1 || gh release create "$TAG" --title "Dither Girl $TAG" --notes "Not affiliated with Dither Boy or Studio AAA."
gh release upload "$TAG" "$DMG" --clobber
echo "Uploaded $DMG to release $TAG"
