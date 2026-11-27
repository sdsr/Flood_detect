param(
    [string]$Checkpoint = "C:\Users\TAEWOOK\Desktop\flood_model_compare\yolo26s_neg0_45_e220_img1024_b16\weights\best.pt",
    [switch]$IncludeUwBench,
    [string]$UwBench = "D:\training_set\training_set",
    [switch]$IncludeOurCctv,
    [string]$OurCctv = "D:\My_backup\workspace\flood_test\datasets\flood_yolo26s_singlecls_empty_aug_neg0_45_20260709"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Models = Join-Path $Root "models"
$Raw = Join-Path $Root "raw"
New-Item -ItemType Directory -Force -Path $Models, $Raw | Out-Null

if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
    throw "Checkpoint not found: $Checkpoint"
}
$CheckpointTarget = Join-Path $Models "flood_yolo26s_current_best.pt"
Copy-Item -LiteralPath $Checkpoint -Destination $CheckpointTarget -Force
$Hash = (Get-FileHash -LiteralPath $CheckpointTarget -Algorithm SHA256).Hash
Write-Host "Staged checkpoint: $CheckpointTarget"
Write-Host "SHA256: $Hash"
if ($Hash -ne "3F1F324DAEB59536F940DBACCCD4C3EC05763A24ADAA49150B95331CE7D125F1") {
    Write-Warning "Checkpoint hash differs from the verified 2026-07-10 YOLO26s best.pt."
}

if ($IncludeUwBench) {
    if (-not (Test-Path -LiteralPath $UwBench -PathType Container)) {
        throw "UW-Bench folder not found: $UwBench"
    }
    $Target = Join-Path $Raw "uw_bench"
    New-Item -ItemType Directory -Force -Path $Target | Out-Null
    Copy-Item -LiteralPath (Join-Path $UwBench "JPEGImages") -Destination $Target -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $UwBench "SegmentationClass") -Destination $Target -Recurse -Force
    Write-Host "Staged UW-Bench: $Target"
}

if ($IncludeOurCctv) {
    if (-not (Test-Path -LiteralPath $OurCctv -PathType Container)) {
        throw "Existing CCTV dataset not found: $OurCctv"
    }
    $Target = Join-Path $Raw "our_cctv"
    New-Item -ItemType Directory -Force -Path $Target | Out-Null
    Copy-Item -LiteralPath (Join-Path $OurCctv "images") -Destination $Target -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $OurCctv "labels") -Destination $Target -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $OurCctv "data.yaml") -Destination $Target -Force
    Write-Host "Staged existing CCTV dataset: $Target"
}

Write-Host "Copy this entire folder to the GPU PC after staging the assets you want."
