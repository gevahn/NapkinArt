param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $RemainingArgs
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

function Test-Python {
    param([string] $Path)
    if (-not $Path -or -not (Test-Path $Path)) {
        return $false
    }
    try {
        & $Path -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" *> $null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

$Candidates = New-Object System.Collections.Generic.List[string]

if ($env:NAPKIN_ART_BOOTSTRAP_PY) {
    $Candidates.Add($env:NAPKIN_ART_BOOTSTRAP_PY)
}

$ManagedPython = Join-Path $HOME ".napkin-art\env\Scripts\python.exe"
$RepoPython = Join-Path $Root ".venv\Scripts\python.exe"
$Candidates.Add($ManagedPython)
$Candidates.Add($RepoPython)

$PythonCommand = Get-Command python -ErrorAction SilentlyContinue
if ($PythonCommand) {
    $Candidates.Add($PythonCommand.Source)
}

$CodexPython = Join-Path $HOME ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$Candidates.Add($CodexPython)

$BootstrapPython = $null
foreach ($Candidate in $Candidates) {
    if (Test-Python $Candidate) {
        $BootstrapPython = $Candidate
        break
    }
}

if (-not $BootstrapPython) {
    Write-Host "Napkin Art could not find Python 3.10+ to bootstrap the managed environment."
    Write-Host "Install Python 3.12, or set NAPKIN_ART_BOOTSTRAP_PY to a Python executable."
    exit 1
}

$Bootstrap = Join-Path $Root "launcher\bootstrap.py"
& $BootstrapPython $Bootstrap @RemainingArgs
exit $LASTEXITCODE
