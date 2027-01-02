$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ExePath = Join-Path $ScriptDir ".venv\Scripts\phoneme-toolkit.exe"

if (-not (Test-Path -LiteralPath $ExePath)) {
    Write-Error "Phoneme Toolkit executable not found at $ExePath. Re-run the installer to repair the environment."
    exit 1
}

& $ExePath serve
exit $LASTEXITCODE
