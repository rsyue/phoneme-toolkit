param(
    [Parameter(Mandatory = $true)]
    [string]$InstallDir
)

$ErrorActionPreference = "Stop"

function Find-UvExecutable {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    foreach ($candidate in @(
        (Join-Path $env:USERPROFILE ".local\bin\uv.exe"),
        (Join-Path $env:USERPROFILE ".cargo\bin\uv.exe")
    )) {
        if (Test-Path -LiteralPath $candidate) {
            return $candidate
        }
    }
    return $null
}

$uv = Find-UvExecutable
if (-not $uv) {
    throw "uv was not found. Install uv from https://astral.sh/uv/install.ps1 and re-run setup."
}

New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
$venvDir = Join-Path $InstallDir ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

& $uv venv --allow-existing --python 3.12 $venvDir
if ($LASTEXITCODE -ne 0) {
    throw "Failed to create virtual environment at $venvDir (exit code $LASTEXITCODE)."
}

& $uv pip install --python $venvPython phoneme-toolkit
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install phoneme-toolkit into $venvDir (exit code $LASTEXITCODE)."
}
