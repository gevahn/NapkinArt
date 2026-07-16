param(
    [Parameter(Mandatory = $true)]
    [string] $FilePath,

    [string] $CertificatePath,

    [string] $CertificatePassword = $env:NAPKIN_ART_SIGNING_CERTIFICATE_PASSWORD,

    [string] $CertificateThumbprint,

    [string] $TimestampUrl = "http://timestamp.digicert.com"
)

$ErrorActionPreference = "Stop"
$FilePath = (Resolve-Path -LiteralPath $FilePath).Path

$SignTool = Get-ChildItem -Path "${env:ProgramFiles(x86)}\Windows Kits\10\bin" -Filter signtool.exe -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match "\\x64\\signtool\.exe$" } |
    Sort-Object FullName -Descending |
    Select-Object -First 1

if (-not $SignTool) {
    throw "SignTool was not found. Install the Windows SDK signing tools."
}

$SignArgs = @(
    "sign",
    "/fd", "SHA256",
    "/td", "SHA256",
    "/tr", $TimestampUrl,
    "/v"
)

if ($CertificatePath) {
    $CertificatePath = (Resolve-Path -LiteralPath $CertificatePath).Path
    $SignArgs += @("/f", $CertificatePath)
    if ($CertificatePassword) {
        $SignArgs += @("/p", $CertificatePassword)
    }
} elseif ($CertificateThumbprint) {
    $SignArgs += @("/sha1", $CertificateThumbprint.Replace(" ", ""), "/s", "My")
} else {
    throw "Provide CertificatePath or CertificateThumbprint. A trusted code-signing certificate is required."
}

$SignArgs += $FilePath
& $SignTool.FullName @SignArgs
if ($LASTEXITCODE -ne 0) {
    throw "SignTool failed with exit code $LASTEXITCODE."
}

& $SignTool.FullName verify /pa /v $FilePath
if ($LASTEXITCODE -ne 0) {
    throw "Authenticode verification failed with exit code $LASTEXITCODE."
}

$Signature = Get-AuthenticodeSignature -LiteralPath $FilePath
if ($Signature.Status -ne "Valid") {
    throw "Authenticode verification returned $($Signature.Status): $($Signature.StatusMessage)"
}

Write-Host "Signed $FilePath"
Write-Host "Publisher: $($Signature.SignerCertificate.Subject)"
