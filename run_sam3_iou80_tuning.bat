@echo off
setlocal
cd /d "%~dp0"

set OUTDIR=outputs\sam3_iou80_full_manual_box_clip

echo Running SAM3 tuning against manual labels...
echo Output: %OUTDIR%

.\.venv\Scripts\python.exe .\tools\tune_sam3_against_manual.py ^
  --dataset .\datasets\rainy_video_brush_labels_20260624 ^
  --outdir "%OUTDIR%" ^
  --target-iou 0.80 ^
  --box-source manual ^
  --box-padding-fracs 0.05,0.10,0.15 ^
  --clip-to-boxes-options true ^
  --prompts "__visual__" ^
  --thresholds 0.60,0.50,0.45 ^
  --mask-thresholds 0.45,0.50,0.55 ^
  --min-areas 100,300,700 ^
  --max-area-fracs 0.12,0.18,0.25 ^
  --close-kernels 3,5,9 ^
  --fill-holes-options true,false ^
  --print-every 20 ^
  --stop-on-target

echo.
echo Done. Check:
echo   %OUTDIR%\best.json
echo   %OUTDIR%\best_contact_sheet.jpg
pause
