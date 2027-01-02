param(
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $OutDir) {
    $OutDir = Join-Path $RootDir "dist\installers"
}
$OutDir = [System.IO.Path]::GetFullPath($OutDir)
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

$PyProjectPath = Join-Path $RootDir "pyproject.toml"
$VersionMatch = Select-String -Path $PyProjectPath -Pattern '^\s*version\s*=\s*"([^"]+)"' | Select-Object -First 1
if (-not $VersionMatch) {
    throw "Could not read project version from $PyProjectPath."
}
$Version = $VersionMatch.Matches[0].Groups[1].Value

$LogoPath = Join-Path $RootDir "docs\images\logo.png"
$BuildDir = Join-Path $PSScriptRoot "build"
New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null

Add-Type -AssemblyName System.Drawing

function Write-CenteredWizardBmp {
    param(
        [string]$SourcePath,
        [string]$DestPath,
        [int]$Width,
        [int]$Height,
        [int]$Padding
    )
    $src = [System.Drawing.Image]::FromFile($SourcePath)
    $bmp = New-Object System.Drawing.Bitmap($Width, $Height, [System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
    $gfx = [System.Drawing.Graphics]::FromImage($bmp)
    try {
        $gfx.Clear([System.Drawing.Color]::White)
        $gfx.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $gfx.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::HighQuality
        $availW = [Math]::Max(1, $Width - (2 * $Padding))
        $availH = [Math]::Max(1, $Height - (2 * $Padding))
        $scale = [Math]::Min($availW / $src.Width, $availH / $src.Height)
        $drawW = [int][Math]::Round($src.Width * $scale)
        $drawH = [int][Math]::Round($src.Height * $scale)
        $drawX = [int][Math]::Round(($Width - $drawW) / 2.0)
        $drawY = [int][Math]::Round(($Height - $drawH) / 2.0)
        $gfx.DrawImage($src, $drawX, $drawY, $drawW, $drawH)
        $bmp.Save($DestPath, [System.Drawing.Imaging.ImageFormat]::Bmp)
    } finally {
        $gfx.Dispose()
        $bmp.Dispose()
        $src.Dispose()
    }
}

Write-CenteredWizardBmp -SourcePath $LogoPath -DestPath (Join-Path $BuildDir "wizard-banner.bmp") -Width 164 -Height 314 -Padding 12
Write-CenteredWizardBmp -SourcePath $LogoPath -DestPath (Join-Path $BuildDir "wizard-small.bmp") -Width 55 -Height 58 -Padding 4

$Iscc = $null
$IsccCmd = Get-Command iscc -ErrorAction SilentlyContinue
if ($IsccCmd) {
    $Iscc = $IsccCmd.Source
} elseif (Test-Path -LiteralPath "C:\Program Files (x86)\Inno Setup 6\ISCC.exe") {
    $Iscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
} else {
    throw "Inno Setup compiler (iscc.exe) not found. Install Inno Setup 6 and retry."
}

$IssPath = Join-Path $PSScriptRoot "phoneme-toolkit.iss"
& $Iscc "/DMyAppVersion=$Version" "/O$OutDir" $IssPath
if ($LASTEXITCODE -ne 0) {
    throw "Inno Setup build failed with exit code $LASTEXITCODE."
}

$ExeOut = Join-Path $OutDir "phoneme-toolkit-$Version-windows-setup.exe"
Write-Host "Built $ExeOut"
