param(
    [switch]$AllowNearDuplicates
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Virtual environment not found. Run setup_windows.ps1 first."
}

& $Python (Join-Path $Root "prepare_dataset.py") --config (Join-Path $Root "sources.yaml") --clean
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$ValidateArgs = @(
    (Join-Path $Root "validate_dataset.py"),
    "--dataset",
    (Join-Path $Root "prepared\flood_water_v1")
)
if (-not $AllowNearDuplicates) {
    $ValidateArgs += "--fail-on-near-duplicates"
}
& $Python @ValidateArgs
exit $LASTEXITCODE
