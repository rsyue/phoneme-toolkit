#!/usr/bin/env bash
# Package install-phoneme-toolkit.sh and brand icons into a self-extracting Linux installer.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${1:-$ROOT_DIR/dist/installers}"
if ! command -v python3 >/dev/null 2>&1 || ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "Error: Python 3.11+ (with stdlib tomllib) is required to read pyproject.toml." >&2
  exit 1
fi
VERSION="$(python3 -c 'import tomllib, pathlib, sys; print(tomllib.loads(pathlib.Path(sys.argv[1]).read_text())["project"]["version"])' "$ROOT_DIR/pyproject.toml")"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

PAYLOAD_DIR="$WORK_DIR/payload"
mkdir -p "$PAYLOAD_DIR" "$OUT_DIR"
cp "$ROOT_DIR/installers/linux/install-phoneme-toolkit.sh" "$PAYLOAD_DIR/"
cp "$ROOT_DIR/docs/images/logo.png" "$PAYLOAD_DIR/logo.png"
cp "$ROOT_DIR/src/phoneme_toolkit/static/favicon.png" "$PAYLOAD_DIR/favicon.png"
chmod +x "$PAYLOAD_DIR/install-phoneme-toolkit.sh"

ARCHIVE_PATH="$WORK_DIR/payload.tar.gz"
tar -C "$PAYLOAD_DIR" -czf "$ARCHIVE_PATH" .

OUT_FILE="$OUT_DIR/phoneme-toolkit-${VERSION}-linux-installer.sh"
cat > "$OUT_FILE" <<'HEADER'
#!/usr/bin/env bash
set -euo pipefail
EXTRACT_DIR="$(mktemp -d)"
trap 'rm -rf "$EXTRACT_DIR"' EXIT
LINE_NO="$(awk '/^__ARCHIVE_BELOW__$/ { print NR + 1; exit 0; }' "$0")"
tail -n +"$LINE_NO" "$0" | base64 -d | tar -xz -C "$EXTRACT_DIR"
PHONEME_TOOLKIT_ASSET_DIR="$EXTRACT_DIR" bash "$EXTRACT_DIR/install-phoneme-toolkit.sh" "$@"
__ARCHIVE_BELOW__
HEADER
base64 < "$ARCHIVE_PATH" >> "$OUT_FILE"
chmod +x "$OUT_FILE"
echo "Built $OUT_FILE"
