param(
    [string] $OutputPath
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Source = Join-Path $PSScriptRoot "NapkinArtLauncher.cs"
$Icon = Join-Path $PSScriptRoot "napkin-art.ico"
$IconSource = Join-Path $Root "ui\assets\branding\napkin-art-folded-icon.png"

if (-not $OutputPath) {
    $OutputPath = Join-Path $Root "NapkinArt.exe"
}
if (-not [IO.Path]::IsPathRooted($OutputPath)) {
    $OutputPath = Join-Path (Get-Location).Path $OutputPath
}
$OutputDirectory = Split-Path -Parent $OutputPath
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null

if ($env:WINDIR) {
    $CompilerCandidates = @(
        (Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
        (Join-Path $env:WINDIR "Microsoft.NET\Framework\v4.0.30319\csc.exe")
    )
} else {
    $CompilerCandidates = @()
}

$Compiler = $CompilerCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $Compiler) {
    throw "The .NET Framework C# compiler was not found. Build the Windows launcher on Windows 10 or 11 with .NET Framework 4.x enabled."
}

function New-NapkinArtIcon {
    param(
        [string] $Path,
        [string] $SourcePath
    )

    Add-Type -AssemblyName System.Drawing
    if (-not (Test-Path -LiteralPath $SourcePath)) {
        throw "The folded-napkin branding asset was not found: $SourcePath"
    }

    $SourceImage = [System.Drawing.Image]::FromFile($SourcePath)
    try {
        $Entries = @()
        # Include exact small/large handle sizes for common 100-200% Windows DPI scales.
        foreach ($Size in @(16, 20, 24, 30, 32, 36, 40, 42, 48, 60, 64, 72, 84, 96, 128, 256)) {
            $Bitmap = New-Object System.Drawing.Bitmap $Size, $Size
            $Graphics = [System.Drawing.Graphics]::FromImage($Bitmap)
            try {
                $Graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
                $Graphics.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
                $Graphics.CompositingQuality = [System.Drawing.Drawing2D.CompositingQuality]::HighQuality
                $Graphics.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
                $Graphics.Clear([System.Drawing.Color]::Transparent)
                $Graphics.DrawImage($SourceImage, 0, 0, $Size, $Size)

                $PngStream = New-Object System.IO.MemoryStream
                try {
                    $Bitmap.Save($PngStream, [System.Drawing.Imaging.ImageFormat]::Png)
                    $Entries += [PSCustomObject]@{
                        Size = $Size
                        Bytes = $PngStream.ToArray()
                    }
                } finally {
                    $PngStream.Dispose()
                }
            } finally {
                $Graphics.Dispose()
                $Bitmap.Dispose()
            }
        }

        $Stream = [System.IO.File]::Create($Path)
        $Writer = New-Object System.IO.BinaryWriter $Stream
        try {
            $Writer.Write([uint16] 0)               # reserved
            $Writer.Write([uint16] 1)               # icon
            $Writer.Write([uint16] $Entries.Count)

            $ImageOffset = 6 + (16 * $Entries.Count)
            foreach ($Entry in $Entries) {
                $Dimension = if ($Entry.Size -eq 256) { 0 } else { $Entry.Size }
                $Writer.Write([byte] $Dimension)
                $Writer.Write([byte] $Dimension)
                $Writer.Write([byte] 0)                         # color palette
                $Writer.Write([byte] 0)                         # reserved
                $Writer.Write([uint16] 1)                       # color planes
                $Writer.Write([uint16] 32)                      # bits per pixel
                $Writer.Write([uint32] $Entry.Bytes.Length)     # image size
                $Writer.Write([uint32] $ImageOffset)
                $ImageOffset += $Entry.Bytes.Length
            }
            foreach ($Entry in $Entries) {
                $Writer.Write($Entry.Bytes)
            }
        } finally {
            $Writer.Dispose()
        }
    } finally {
        $SourceImage.Dispose()
    }
}

New-NapkinArtIcon -Path $Icon -SourcePath $IconSource

& $Compiler `
    /nologo `
    /target:winexe `
    /optimize+ `
    /platform:anycpu `
    /reference:System.dll `
    /reference:System.Drawing.dll `
    /reference:System.Windows.Forms.dll `
    "/win32icon:$Icon" `
    "/out:$OutputPath" `
    $Source

if ($LASTEXITCODE -ne 0) {
    throw "The Windows launcher build failed with exit code $LASTEXITCODE."
}

Write-Host "Built $OutputPath"
