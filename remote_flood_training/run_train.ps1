param(
    [int]$Batch = -1,
    [int]$Epochs = 100,
    [string]$Device = "0",
    [string]$Name = "merged_stage1"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Virtual environment not found. Run setup_windows.ps1 first."
}

& $Python (Join-Path $Root "check_gpu.py")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python (Join-Path $Root "train.py") `
    --batch $Batch `
    --epochs $Epochs `
    --device $Device `
    --name $Name
exit $LASTEXITCODE
