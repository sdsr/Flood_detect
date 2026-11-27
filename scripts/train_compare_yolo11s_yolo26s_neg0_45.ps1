param(
  [string]$Root = (Split-Path -Parent $PSScriptRoot),
  [string]$Device = "0",
  [int]$Epochs = 220,
  [int]$ImgSz = 1024,
  [int]$Batch = 16,
  [int]$Workers = 8
)

$ErrorActionPreference = "Stop"

Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (!(Test-Path $Python)) {
  throw "Virtualenv Python not found: $Python"
}

$Data = ".\datasets\flood_yolo26s_singlecls_empty_aug_neg0_45_20260709\data.yaml"
if (!(Test-Path $Data)) {
  throw "Dataset YAML not found: $Data"
}
$Project = Join-Path $Root "runs\flood_model_compare"

function Invoke-SegTraining {
  param(
    [Parameter(Mandatory = $true)][string]$Model,
    [Parameter(Mandatory = $true)][string]$RunName
  )

  Write-Host ""
  Write-Host "Starting $Model" -ForegroundColor Cyan

  & $Python .\tools\train_yolo11_seg.py `
    --data $Data `
    --model $Model `
    --epochs $Epochs `
    --imgsz $ImgSz `
    --batch $Batch `
    --device $Device `
    --project $Project `
    --name $RunName `
    --patience 70 `
    --workers $Workers `
    --optimizer AdamW `
    --lr0 0.002 `
    --weight-decay 0.0005 `
    --single-cls `
    --mask-ratio 2 `
    --mosaic 0.35 `
    --close-mosaic 30 `
    --copy-paste 0.03 `
    --mixup 0.0 `
    --hsv-h 0.01 `
    --hsv-s 0.45 `
    --hsv-v 0.30 `
    --translate 0.06 `
    --scale 0.25 `
    --fliplr 0.0

  if ($LASTEXITCODE -ne 0) {
    throw "$Model training failed with exit code $LASTEXITCODE"
  }
}

$Suffix = "neg0_45_e${Epochs}_img${ImgSz}_b${Batch}"
Invoke-SegTraining -Model "yolo11s-seg.pt" -RunName "yolo11s_$Suffix"
Invoke-SegTraining -Model "yolo26s-seg.pt" -RunName "yolo26s_$Suffix"

Write-Host ""
Write-Host "Both training runs completed." -ForegroundColor Green
Write-Host "Results: $Root\runs\flood_model_compare"
