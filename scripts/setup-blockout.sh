#!/usr/bin/env bash
# Blockout (Sam Wasserman, Apache-2.0): grey-box 3D previs, built from source beside the Studio on Linux, so the
# Import tab can open it and take its shot exports in (app/blockout.py). Pinned by commit; run it again to update
# to the pin. Blockout's own guide for Linux: docs/INSTALL-linux.md in its repository.
set -euo pipefail
DIR="${BLOCKOUT_DIR:-$HOME/Projects/blockout}"
REPO="https://github.com/wassermanproductions/blockout.git"
REV="3f2d0564fd575f70fc28e9bfaa7e94b05e3955d9"

case "$(uname -s)" in
  Linux) ;;
  *) echo "On macOS and Windows install Blockout's own release: https://github.com/wassermanproductions/blockout/releases" >&2; exit 2 ;;
esac
for tool in git node npm ffmpeg; do
  command -v "$tool" >/dev/null || { echo "$tool is needed (Blockout builds with Node.js 22.12 or newer and exports through ffmpeg)" >&2; exit 2; }
done
node -e 'const [a,b]=process.versions.node.split(".").map(Number); process.exit(a>22||(a===22&&b>=12)?0:1)' \
  || { echo "Node.js $(node -v) is too old: Blockout needs 22.12 or newer" >&2; exit 2; }

if [ ! -d "$DIR/.git" ]; then
  if [ -e "$DIR" ] && [ -n "$(ls -A "$DIR" 2>/dev/null)" ]; then
    echo "$DIR exists and is not a Blockout checkout: set BLOCKOUT_DIR to another folder" >&2; exit 2
  fi
  mkdir -p "$(dirname "$DIR")"
  git clone --filter=blob:none "$REPO" "$DIR"
fi
cd "$DIR"
git fetch --quiet origin
git -c advice.detachedHead=false checkout --quiet "$REV"
npm ci --no-audit --no-fund
# npm may skip Electron's own download (Blockout's guide, step 4)
[ -x node_modules/electron/dist/electron ] || node node_modules/electron/install.js
npm run build
echo "Blockout $(git rev-parse --short HEAD) is ready in $DIR. Open it from the Studio: Apps → Blockout, or Import → Blockout."
