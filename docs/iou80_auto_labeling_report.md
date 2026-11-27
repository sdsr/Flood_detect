# Muddy Water Auto Labeling IoU 0.80 Report

Date: 2026-07-02

## Result

The current best automatic pipeline reached the target against the human-edited YOLO-seg labels:

- Method: YOLO11n single-class `muddy_water` + mask post-processing
- Model: `models/flood_seg/hakpa_rainy_muddy_yolo11n_ft40_best.pt`
- Confirmed output: `outputs/yolo_postprocess_iou_singlecls_ft40_confirmed`
- `mean_iou_positive`: `0.8152311027334649`
- `mean_recall_positive`: `0.9296519960359488`
- `mean_precision_pred`: `0.8285116185825885`
- `mean_dice_positive`: `0.8960165484636512`
- `false_positive_empty`: `1`

## Confirmed Settings

```powershell
.\.venv\Scripts\python.exe .\tools\preview_water_edge.py `
  --source "D:\SIS\202606\0605\04_학파_항구.mp4" `
  --backend yolo11 `
  --seg-model .\models\flood_seg\hakpa_rainy_muddy_yolo11n_ft40_best.pt `
  --frame-scale 0.4 `
  --yolo-imgsz 512 `
  --yolo-conf 0.15 `
  --yolo-device cpu `
  --min-area 600 `
  --mask-open-kernel 0 `
  --mask-close-kernel 9 `
  --mask-erode-kernel 5 `
  --mask-dilate-kernel 0 `
  --edge-mode combined `
  --edge-bridge-pixels 8 `
  --edge-curve-iterations 1
```

## Notes

- Raw YOLO prediction alone peaked near `mean_iou_positive=0.798` on the latest checkpoint.
- The target was reached by adding a small erosion step after closing, which trims over-expanded sidewalk/road-wetness regions.
- A broad post-process sweep showed ROI was not the main improvement for this validation subset; the best confirmed result used no ROI clipping.
- The earlier transient checkpoint reached `0.808`, but it was overwritten by later training. The retained model plus confirmed post-processing now reaches `0.815`.

## Main Artifacts

- `outputs/yolo_postprocess_iou_singlecls_ft40_confirmed/best.json`
- `outputs/yolo_postprocess_iou_singlecls_ft40_confirmed/results.csv`
- `outputs/yolo_postprocess_iou_singlecls_ft40_confirmed/best_contact_sheet.jpg`
- `outputs/yolo_postprocess_iou_singlecls_ft40_confirmed/best_overlays/`
- `models/flood_seg/hakpa_rainy_muddy_yolo11n_ft40_postprocess.json`
