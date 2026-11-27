param(
  [string]$Source = "",
  [Parameter(Mandatory = $true)][string]$Model,
  [string]$OutputDir = ".\outputs\experiments\stability_compare_17m30s_30s",
  [string]$Device = "cpu",
  [double]$StartMs = 1050000,
  [double]$DurationSec = 30,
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

$Arguments = @(
  (Join-Path $Root "tools\render_yolo_plus_methods.py"),
  "--source", $Source,
  "--model", $Model,
  "--output-dir", $OutputDir,
  "--output-tag", "30s",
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
  "--variants", "00,01,07",
  "--calm-rise-alpha", 0.12,
  "--calm-fall-alpha", 0.04,
  "--calm-on-threshold", 0.58,
  "--calm-off-threshold", 0.18,
  "--calm-close-kernel", 21,
  "--calm-soft-floor", 0.45,
  "--max-frames", $MaxFrames
)

& $Python @Arguments
exit $LASTEXITCODE
