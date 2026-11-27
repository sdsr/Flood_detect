param(
  [string]$Source = "",
  [Parameter(Mandatory = $true)][string]$Model,
  [string]$OutputDir = ".\outputs\experiments\yolo_plus_1_to_6_17m30s_5min",
  [string]$Device = "cpu",
  [double]$StartMs = 1050000,
  [double]$DurationSec = 300,
  [int]$MaxFrames = 0
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if (-not $Source) {
  $candidate = Get-ChildItem -LiteralPath (Join-Path $Root "outputs\seekable") -Filter "3_*_seekable_copy.mp4" |
    Select-Object -First 1
  if (-not $candidate) {
    throw "Yeongildae seekable source was not found under outputs\seekable"
  }
  $Source = $candidate.FullName
}

if (-not (Test-Path -LiteralPath $Python)) {
  throw "Virtualenv Python was not found: $Python"
}
if (-not (Test-Path -LiteralPath $Model)) {
  throw "YOLO model was not found: $Model"
}

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

$Arguments = @(
  (Join-Path $Root "tools\render_yolo_plus_methods.py"),
  "--source", $Source,
  "--model", $Model,
  "--output-dir", $OutputDir,
  "--start-ms", $StartMs,
  "--duration-sec", $DurationSec,
  "--frame-stride", 2,
  "--yolo-every", 2,
  "--frame-scale", 1.0,
  "--imgsz", 1024,
  "--device", $Device,
  "--conf-low", 0.16,
  "--conf", 0.25,
  "--min-area", 4800,
  "--mask-alpha", 0.40,
  "--surface-preset", "yeongildae",
  "--semantic-every", 30,
  "--semantic-threshold", 0.16,
  "--max-frames", $MaxFrames
)

& $Python @Arguments
exit $LASTEXITCODE
