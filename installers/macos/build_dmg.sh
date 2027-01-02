#!/usr/bin/env bash
# Build a standalone macOS .dmg containing the native Phoneme Toolkit GUI installer .app.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${1:-$ROOT_DIR/dist/installers}"
LOGO_PNG="$ROOT_DIR/docs/images/logo.png"
SCRIPT_SRC="$ROOT_DIR/installers/macos/install_app.applescript"
if ! command -v python3 >/dev/null 2>&1 || ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "Error: Python 3.11+ (with stdlib tomllib) is required to read pyproject.toml." >&2
  exit 1
fi
VERSION="$(python3 -c 'import tomllib, pathlib, sys; print(tomllib.loads(pathlib.Path(sys.argv[1]).read_text())["project"]["version"])' "$ROOT_DIR/pyproject.toml")"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: build_dmg.sh must be run on macOS (requires sips, iconutil, osacompile, hdiutil)." >&2
  exit 1
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

ICONSET_DIR="$WORK_DIR/PhonemeToolkit.iconset"
mkdir -p "$ICONSET_DIR" "$OUT_DIR"
for size in 16 32 128 256 512; do
  sips -z "$size" "$size" "$LOGO_PNG" --out "$ICONSET_DIR/icon_${size}x${size}.png" >/dev/null
  double=$((size * 2))
  sips -z "$double" "$double" "$LOGO_PNG" --out "$ICONSET_DIR/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET_DIR" -o "$WORK_DIR/PhonemeToolkit.icns"

STAGING_DIR="$WORK_DIR/staging"
APP_DIR="$STAGING_DIR/Install Phoneme Toolkit.app"
mkdir -p "$STAGING_DIR"
osacompile -o "$APP_DIR" "$SCRIPT_SRC"
rm -f "$APP_DIR/Contents/Resources/Assets.car" "$APP_DIR/Contents/Resources/applet.icns"
mkdir -p "$APP_DIR/Contents/Resources"
cp "$WORK_DIR/PhonemeToolkit.icns" "$APP_DIR/Contents/Resources/PhonemeToolkit.icns"
cp "$WORK_DIR/PhonemeToolkit.icns" "$APP_DIR/Contents/Resources/applet.icns"
cp "$LOGO_PNG" "$APP_DIR/Contents/Resources/logo.png"

PLIST="$APP_DIR/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Delete :CFBundleIconName" "$PLIST" 2>/dev/null || true
/usr/libexec/PlistBuddy -c "Set :CFBundleIconFile PhonemeToolkit" "$PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Add :CFBundleIconFile string PhonemeToolkit" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleName Phoneme Toolkit Installer" "$PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Add :CFBundleName string Phoneme Toolkit Installer" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier io.github.rsyue.phoneme-toolkit.installer" "$PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Add :CFBundleIdentifier string io.github.rsyue.phoneme-toolkit.installer" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $VERSION" "$PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Add :CFBundleShortVersionString string $VERSION" "$PLIST"
codesign --force --sign - "$APP_DIR" >/dev/null 2>&1
touch "$APP_DIR"

# Embed the custom volume icon inside the DMG filesystem so mounted volumes show the brand icon.
cp "$WORK_DIR/PhonemeToolkit.icns" "$STAGING_DIR/.VolumeIcon.icns"
xattr -wx com.apple.FinderInfo "0000000000000000040000000000000000000000000000000000000000000000" "$STAGING_DIR"

DMG_PATH="$OUT_DIR/phoneme-toolkit-${VERSION}-macos.dmg"
rm -f "$DMG_PATH"
if diskutil image create from --help >/dev/null 2>&1; then
  diskutil image create from --format UDZO --volumeName "Phoneme Toolkit Installer" "$STAGING_DIR" "$DMG_PATH" >/dev/null
else
  hdiutil create -volname "Phoneme Toolkit Installer" -srcfolder "$STAGING_DIR" -ov -format UDZO "$DMG_PATH" >/dev/null
fi

# Apply a custom Finder icon to the .dmg file itself when AppKit is available.
osascript -l JavaScript -e '
ObjC.import("AppKit");
function run(argv) {
  var img = $.NSImage.alloc.initWithContentsOfFile(argv[0]);
  if (img && !img.isNil()) {
    $.NSWorkspace.sharedWorkspace.setIconForFileOptions(img, argv[1], 0);
  }
}
' "$WORK_DIR/PhonemeToolkit.icns" "$DMG_PATH" >/dev/null 2>&1 || true

echo "Built $DMG_PATH"
