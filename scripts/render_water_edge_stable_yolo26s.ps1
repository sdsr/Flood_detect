param(
  [Parameter(Mandatory = $true)][string]$Source,
  [string]$Output = ".\outputs\water_edge_yolo26s_stable.mp4",
  [Parameter(Mandatory = $true)][string]$Model,
  [double]$StartMs = 0,
  [double]$EndMs = 0,
  [string]$Device = "cpu"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Preview = Join-Path $Root "tools\preview_water_edge.py"

if (!(Test-Path -LiteralPath $Python)) {
  throw "Virtualenv Python not found: $Python"
}
if (!(Test-Path -LiteralPath $Source)) {
  throw "Source video not found: $Source"
}
if (!(Test-Path -LiteralPath $Model)) {
  throw "YOLO26s model not found: $Model"
}
# Resolve input paths before Push-Location changes the working directory.
$Source = (Resolve-Path -LiteralPath $Source).ProviderPath
$Model = (Resolve-Path -LiteralPath $Model).ProviderPath

$Arguments = @(
  $Preview,
  "--source", $Source,
  "--backend", "yolo26",
  "--seg-model", $Model,
  "--output", $Output,
  "--no-window",
  "--hide-hud",
  "--frame-stride", "2",
  "--frame-scale", "1.0",
  "--process-scale", "1.0",
  "--yolo-imgsz", "1024",
  "--yolo-conf", "0.25",
  "--yolo-device", $Device,
  "--surface-preset", "none",
  "--min-area", "4800",
  "--mask-open-kernel", "0",
  "--mask-close-kernel", "11",
  "--mask-erode-kernel", "0",
  "--mask-dilate-kernel", "0",
  "--mask-fill-holes",
  "--mask-edge-snap-pixels", "32",
  "--mask-edge-snap-left-pixels", "64",
  "--border-margin", "0",
  "--edge-mode", "combined",
  "--edge-bridge-pixels", "0",
  "--edge-keep-largest", "0",
  "--edge-smooth-ratio", "0.002",
  "--edge-curve-iterations", "1",
  "--temporal-mode", "stable",
  "--temporal-window", "9",
  "--temporal-votes", "5",
  "--temporal-hold-frames", "18",
  "--hide-edges",
  "--water-color", "255,255,0",
  "--mask-alpha", "0.40"
)

if ($StartMs -gt 0) {
  $Arguments += @("--start-ms", [string]$StartMs)
}
if ($EndMs -gt 0) {
  $Arguments += @("--end-ms", [string]$EndMs)
}

Push-Location $Root
try {
  & $Python @Arguments
  if ($LASTEXITCODE -ne 0) {
    throw "Water-edge rendering failed with exit code $LASTEXITCODE"
  }
}
finally {
  Pop-Location
}
