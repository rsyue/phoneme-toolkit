#!/usr/bin/env bash
# Guided Linux installer for Phoneme Toolkit using native zenity/kdialog (or TTY fallback).
set -euo pipefail

TITLE="Phoneme Toolkit Installer"
DEFAULT_DIR="$HOME/phoneme-toolkit"
ASSET_DIR="${PHONEME_TOOLKIT_ASSET_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
ICON_PATH="$ASSET_DIR/favicon.png"
LOGO_PATH="$ASSET_DIR/logo.png"

detect_ui() {
  if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    if command -v zenity >/dev/null 2>&1; then
      echo "zenity"
      return
    fi
    if command -v kdialog >/dev/null 2>&1; then
      echo "kdialog"
      return
    fi
  fi
  echo "tty"
}

UI_MODE="$(detect_ui)"

ui_info() {
  local msg="$1"
  case "$UI_MODE" in
    zenity) zenity --info --title="$TITLE" --window-icon="$ICON_PATH" --text="$msg" ;;
    kdialog) kdialog --title "$TITLE" --icon "$ICON_PATH" --msgbox "$msg" ;;
    *) printf '\n%s\n' "$msg" ;;
  esac
}

ui_error() {
  local msg="$1"
  case "$UI_MODE" in
    zenity) zenity --error --title="$TITLE" --window-icon="$ICON_PATH" --text="$msg" ;;
    kdialog) kdialog --title "$TITLE" --icon "$ICON_PATH" --error "$msg" ;;
    *) printf '\nError: %s\n' "$msg" >&2 ;;
  esac
}

ui_confirm() {
  local msg="$1"
  case "$UI_MODE" in
    zenity) zenity --question --title="$TITLE" --window-icon="$ICON_PATH" --text="$msg" ;;
    kdialog) kdialog --title "$TITLE" --icon "$ICON_PATH" --yesno "$msg" ;;
    *)
      printf '%s [y/N]: ' "$msg"
      read -r reply
      [[ "$reply" =~ ^[Yy]$ ]]
      ;;
  esac
}

ui_choose_dir() {
  local chosen=""
  case "$UI_MODE" in
    zenity)
      chosen="$(zenity --file-selection --directory --title="$TITLE — Choose Install Folder" --window-icon="$ICON_PATH" --filename="$DEFAULT_DIR/" || true)"
      ;;
    kdialog)
      chosen="$(kdialog --title "$TITLE — Choose Install Folder" --icon "$ICON_PATH" --getexistingdirectory "$HOME" || true)"
      ;;
    *)
      printf 'Install directory [%s]: ' "$DEFAULT_DIR" >&2
      read -r chosen
      chosen="${chosen:-$DEFAULT_DIR}"
      ;;
  esac
  printf '%s' "$chosen"
}

find_uv() {
  PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/bin:$PATH" command -v uv || true
}

main() {
  if ! ui_confirm "Install Phoneme Toolkit?\n\nThis sets up a uv virtual environment and adds a Desktop launcher that opens your terminal."; then
    exit 0
  fi

  local uv_bin
  uv_bin="$(find_uv)"
  if [[ -z "$uv_bin" ]]; then
    if ! ui_confirm "uv is not installed yet.\n\nInstall uv now from https://astral.sh/uv/install.sh?"; then
      ui_info "Installation cancelled."
      exit 0
    fi
    if ! curl -LsSf https://astral.sh/uv/install.sh | sh; then
      ui_error "Failed to install uv. Install it manually and rerun this installer."
      exit 1
    fi
    uv_bin="$(find_uv)"
  fi

  if [[ -z "$uv_bin" ]]; then
    ui_error "uv was installed but could not be found on PATH."
    exit 1
  fi

  local install_dir
  install_dir="$(ui_choose_dir)"
  if [[ -z "$install_dir" ]]; then
    ui_info "Installation cancelled."
    exit 0
  fi

  mkdir -p "$install_dir"
  "$uv_bin" venv --python 3.12 "$install_dir/.venv"
  "$uv_bin" pip install --python "$install_dir/.venv/bin/python" phoneme-toolkit

  local icon_dest="$install_dir/phoneme-toolkit.png"
  if [[ -f "$LOGO_PATH" ]]; then
    cp "$LOGO_PATH" "$install_dir/logo.png"
  fi
  if [[ -f "$ICON_PATH" ]]; then
    cp "$ICON_PATH" "$icon_dest"
  else
    icon_dest="audio-x-generic"
  fi

  cat > "$install_dir/launch.sh" <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "$SCRIPT_DIR/.venv/bin/phoneme-toolkit" serve
LAUNCHER
  chmod +x "$install_dir/launch.sh"

  local desktop_dir=""
  if command -v xdg-user-dir >/dev/null 2>&1; then
    desktop_dir="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
    desktop_dir="${desktop_dir%/}"
  fi
  if [[ -z "$desktop_dir" || "$desktop_dir" != /* || "$desktop_dir" == "${HOME%/}" ]]; then
    desktop_dir="$HOME/Desktop"
  fi
  mkdir -p "$desktop_dir"
  local desktop_file="$desktop_dir/phoneme-toolkit.desktop"
  cat > "$desktop_file" <<EOF
[Desktop Entry]
Type=Application
Name=Phoneme Toolkit
Comment=Local Whisper speech-to-text studio with millisecond timeline and IPA alignment
Exec="$install_dir/launch.sh"
Icon=$icon_dest
Terminal=true
Categories=AudioVideo;Audio;Science;
EOF
  chmod +x "$desktop_file"

  ui_info "Phoneme Toolkit is installed in:\n$install_dir\n\nLaunch it from the Phoneme Toolkit shortcut on your Desktop."
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
