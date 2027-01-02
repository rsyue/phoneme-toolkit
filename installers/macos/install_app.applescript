-- Native macOS installer wizard for Phoneme Toolkit.
-- Packaged into Install Phoneme Toolkit.app by installers/macos/build_dmg.sh.

on run
  set appPath to POSIX path of (path to me)
  set iconFile to POSIX file (appPath & "Contents/Resources/PhonemeToolkit.icns")
  set appVersion to "1.0.0"
  try
    set appVersion to do shell script "/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' " & quoted form of (appPath & "Contents/Info.plist")
  end try

  try
    display dialog "Welcome to Phoneme Toolkit " & appVersion & "!" & return & return & ¬
      "This installer checks for uv, sets up a dedicated Python environment in a folder you choose, " & ¬
      "and places a Desktop launcher that opens Terminal." ¬
      with title "Phoneme Toolkit Installer" ¬
      buttons {"Cancel", "Continue"} default button "Continue" with icon iconFile
  on error number -128
    return
  end try

  set uvPath to ""
  try
    set uvPath to do shell script "PATH=\"$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH\" command -v uv || true"
  end try

  if uvPath is "" then
    try
      display dialog "uv is not installed yet." & return & return & ¬
        "Install uv now from https://astral.sh/uv/install.sh so Phoneme Toolkit can create its Python environment?" ¬
        with title "Install uv?" ¬
        buttons {"Cancel", "Install uv"} default button "Install uv" with icon iconFile
    on error number -128
      return
    end try
    try
      do shell script "curl -LsSf https://astral.sh/uv/install.sh | sh"
      set uvPath to do shell script "PATH=\"$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH\" command -v uv"
    on error errMsg
      display dialog "Failed to install uv:" & return & errMsg with title "Phoneme Toolkit Installer" buttons {"OK"} default button "OK" with icon stop
      return
    end try
  end if

  set defaultDir to POSIX path of (path to home folder) & "PhonemeToolkit"
  set installDir to defaultDir
  try
    set dirChoice to display dialog "Choose where to install Phoneme Toolkit:" & return & return & ¬
      "Default folder:" & return & defaultDir ¬
      with title "Phoneme Toolkit — Install Folder" ¬
      buttons {"Cancel", "Choose Other...", "Use Default"} default button "Use Default" with icon iconFile
    if button returned of dirChoice is "Choose Other..." then
      set picked to choose folder with prompt "Select an installation folder for Phoneme Toolkit" default location (path to home folder)
      set installDir to POSIX path of picked & "PhonemeToolkit"
    end if
  on error number -128
    return
  end try

  set qUv to quoted form of uvPath
  set qDir to quoted form of installDir
  set qIcon to quoted form of (appPath & "Contents/Resources/PhonemeToolkit.icns")
  try
    do shell script "set -euo pipefail
mkdir -p " & qDir & "
" & qUv & " venv --python 3.12 " & qDir & "/.venv
" & qUv & " pip install --python " & qDir & "/.venv/bin/python phoneme-toolkit
cp " & qIcon & " " & qDir & "/PhonemeToolkit.icns
cat > " & qDir & "/launch.command <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"
exec \"$SCRIPT_DIR/.venv/bin/phoneme-toolkit\" serve
LAUNCHER
chmod +x " & qDir & "/launch.command"
  on error errMsg
    display dialog "Installation failed:" & return & errMsg with title "Phoneme Toolkit Installer" buttons {"OK"} default button "OK" with icon stop
    return
  end try

  set desktopApp to POSIX path of (path to desktop folder) & "Phoneme Toolkit.app"
  set qDesktopApp to quoted form of desktopApp
  set qLaunchTarget to quoted form of (installDir & "/launch.command")
  set launchScript to "set target to do shell script \"cat \" & quoted form of (POSIX path of (path to me) & \"Contents/Resources/launch_path\")" & linefeed & "do shell script \"open -a Terminal \" & quoted form of target"
  try
    do shell script "set -euo pipefail
rm -rf " & qDesktopApp & "
osacompile -o " & qDesktopApp & " -e " & quoted form of launchScript & "
rm -f " & qDesktopApp & "/Contents/Resources/Assets.car " & qDesktopApp & "/Contents/Resources/applet.icns
mkdir -p " & qDesktopApp & "/Contents/Resources
printf '%s' " & qLaunchTarget & " > " & qDesktopApp & "/Contents/Resources/launch_path
cp " & qIcon & " " & qDesktopApp & "/Contents/Resources/PhonemeToolkit.icns
cp " & qIcon & " " & qDesktopApp & "/Contents/Resources/applet.icns
PLIST=" & qDesktopApp & "/Contents/Info.plist
/usr/libexec/PlistBuddy -c 'Delete :CFBundleIconName' \"$PLIST\" 2>/dev/null || true
/usr/libexec/PlistBuddy -c 'Set :CFBundleIconFile PhonemeToolkit' \"$PLIST\" 2>/dev/null || /usr/libexec/PlistBuddy -c 'Add :CFBundleIconFile string PhonemeToolkit' \"$PLIST\"
/usr/libexec/PlistBuddy -c 'Set :CFBundleName Phoneme Toolkit' \"$PLIST\" 2>/dev/null || /usr/libexec/PlistBuddy -c 'Add :CFBundleName string Phoneme Toolkit' \"$PLIST\"
/usr/libexec/PlistBuddy -c 'Set :CFBundleIdentifier io.github.rsyue.phoneme-toolkit.launcher' \"$PLIST\" 2>/dev/null || /usr/libexec/PlistBuddy -c 'Add :CFBundleIdentifier string io.github.rsyue.phoneme-toolkit.launcher' \"$PLIST\"
codesign --force --sign - " & qDesktopApp & " >/dev/null 2>&1
touch " & qDesktopApp & "
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f " & qDesktopApp & " >/dev/null 2>&1 || true"
  on error errMsg
    display dialog "Installed Phoneme Toolkit, but could not create the Desktop shortcut:" & return & errMsg ¬
      with title "Phoneme Toolkit Installer" buttons {"OK"} default button "OK" with icon caution
    return
  end try

  display dialog "Phoneme Toolkit is installed!" & return & return & ¬
    "Location: " & installDir & return & ¬
    "Double-click \"Phoneme Toolkit\" on your Desktop to launch it in Terminal." ¬
    with title "Installation Complete" buttons {"Done"} default button "Done" with icon iconFile
end run
