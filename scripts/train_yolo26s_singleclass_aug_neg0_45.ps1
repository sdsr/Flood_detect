param(
  [string]$Root = (Split-Path -Parent $PSScriptRoot),
  [string]$Device = "0",
  [int]$Epochs = 220,
  [int]$ImgSz = 928,
  [int]$Batch = 8,
  [int]$Workers = 8
)

$ErrorActionPreference = "Stop"

Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (!(Test-Path $Python)) {
  throw "Virtualenv Python not found: $Python"
}

& $Python .\tools\train_yolo11_seg.py `
  --data .\datasets\flood_yolo26s_singlecls_empty_aug_neg0_45_20260709\data.yaml `
  --model yolo26s-seg.pt `
  --epochs $Epochs `
  --imgsz $ImgSz `
  --batch $Batch `
  --device $Device `
  --project .\runs\flood_yolo26s `
  --name flood_yolo26s_singlecls_empty_aug_neg0_45_e${Epochs}_img${ImgSz}_b${Batch} `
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
