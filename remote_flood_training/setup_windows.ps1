$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Venv = Join-Path $Root ".venv"

if (-not (Test-Path $Venv)) {
    $Created = $false
    $PyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $PyLauncher) {
        foreach ($Version in @("3.12", "3.11")) {
            & py "-$Version" -m venv $Venv
            if ($LASTEXITCODE -eq 0) {
                $Created = $true
                break
            }
        }
    }
    if (-not $Created) {
        $PythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if ($null -ne $PythonCommand) {
            & python -m venv $Venv
            $Created = ($LASTEXITCODE -eq 0)
        }
    }
    if (-not $Created) {
        throw "Python 3.11 or 3.12 was not found. Install Python, then run this script again."
    }
}

$Python = Join-Path $Venv "Scripts\python.exe"
& $Python -m pip install --upgrade pip

Write-Host "Install a CUDA-enabled PyTorch build first using https://pytorch.org/get-started/locally/"
Write-Host "Then run:"
Write-Host "  & '$Python' -m pip install -r '$Root\requirements.txt'"
Write-Host "  & '$Python' '$Root\check_gpu.py'"
