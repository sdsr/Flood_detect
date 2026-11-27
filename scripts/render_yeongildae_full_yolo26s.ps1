param(
  [Parameter(Mandatory = $true)][string]$Model,
  [string]$Device = "cpu"
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Preset = Join-Path $PSScriptRoot "render_water_edge_stable_yolo26s.ps1"
$Source = Get-ChildItem -LiteralPath (Join-Path $Root "outputs\seekable") -Filter "3_*_seekable_copy.mp4" |
  Select-Object -First 1 -ExpandProperty FullName
$Output = Join-Path $Root "outputs\model_compare_full\yolo26s_fullres_strongstable_hold18_leftsnap64_yeongildae_full.mp4"

if (!$Source) {
  throw "Seekable Yeongildae source was not found."
}

& $Preset `
  -Source $Source `
  -Output $Output `
  -Model $Model `
  -Device $Device

if ($LASTEXITCODE -ne 0) {
  throw "Full Yeongildae render failed with exit code $LASTEXITCODE"
}
