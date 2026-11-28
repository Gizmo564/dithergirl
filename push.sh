#!/bin/sh
# Bump the patch version, commit everything, push, and tag the release.
#   sh push.sh "what changed"
# The new vX.Y.Z tag starts the Windows/Linux release build on GitHub.
set -e
cd "$(dirname "$0")"
MSG="${1:?usage: sh push.sh \"what changed\"}"
TOML=redesign_edition/crates/dither-app/Cargo.toml

OLD=$(sed -n 's/^version = "\(.*\)"/\1/p' "$TOML" | head -n 1)
NEW=$(echo "$OLD" | awk -F. '{print $1"."$2"."$3+1}')
sed -i '' "s/^version = \"$OLD\"/version = \"$NEW\"/" "$TOML"

git pull --rebase --autostash origin main
git add -A
git commit -m "v$NEW: $MSG"
git push origin main
git tag -m "v$NEW: $MSG" "v$NEW"
git push origin "v$NEW"
echo "Pushed v$NEW"
