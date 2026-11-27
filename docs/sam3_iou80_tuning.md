# SAM3 Manual Label IoU Tuning

## 목표

수동으로 그린 YOLO-seg 라벨을 기준으로 SAM3/SAM3.1 자동 라벨 결과를 비교하고,
positive frame 기준 평균 IoU(`mean_iou_positive`)가 `0.80` 이상이 되는 설정을 찾는다.

현재 기준 클래스는 `muddy_water`인 `class-id=1`이다.

## 현재 확인 결과

| 방법 | 샘플 | 최고 IoU | 해석 |
| --- | ---: | ---: | --- |
| 텍스트 프롬프트만 사용 | 2장 | 0.273 | 주변 도로/인도 오검출이 많음 |
| 수동 라벨 박스만 SAM3에 입력 | 2장 | 0.614 | 큰 물길은 잡지만 경계가 불안정 |
| 수동 라벨 박스 + 박스 밖 마스크 제거 | 2장 | 0.685 | 현재까지 최선 |
| 위 최선 설정을 4장으로 검산 | 4장 | 0.683 | 우연이 아니라 비슷한 한계로 보임 |
| negative box 추가 | 4장 | 0.656 | 오히려 성능 하락 |
| 카메라 ROI preset 추가 | 4장 | 0.615 | 수동 라벨 일부가 ROI 밖으로 잘려 재현율 하락 |

비교 이미지:

- `D:\My_backup\workspace\flood_test\outputs\sam3_manual_box_clip_best4\best_contact_sheet.jpg`
- `D:\My_backup\workspace\flood_test\outputs\sam3_manual_box_clip_probe2\best_contact_sheet.jpg`

색상 기준:

- 초록: 수동 라벨과 자동 라벨이 겹친 영역
- 빨강: 자동 라벨만 잡은 영역
- 파랑: 수동 라벨인데 자동 라벨이 놓친 영역
- 노란/하늘 경계선: 수동/자동 마스크 경계

## 빠른 검산 명령

```powershell
.\.venv\Scripts\python.exe .\tools\tune_sam3_against_manual.py `
  --dataset .\datasets\rainy_video_brush_labels_20260624 `
  --outdir .\outputs\sam3_manual_box_clip_best4 `
  --max-images 4 `
  --box-source manual `
  --box-padding-fracs 0.10 `
  --clip-to-boxes-options true `
  --prompts "__visual__" `
  --thresholds 0.50 `
  --mask-thresholds 0.50 `
  --min-areas 300 `
  --max-area-fracs 0.18 `
  --close-kernels 5 `
  --fill-holes-options true `
  --print-every 1
```

## 야간 실행 명령

아래 배치 파일을 실행하면 전체 수동 라벨 샘플에 대해 유망 조합만 다시 탐색한다.
목표 IoU 0.80에 도달하면 즉시 중단하고, 못 도달하면 최고 결과를 남긴다.

```powershell
.\run_sam3_iou80_tuning.bat
```

결과 파일:

- `outputs\sam3_iou80_full_manual_box_clip\best.json`
- `outputs\sam3_iou80_full_manual_box_clip\results.csv`
- `outputs\sam3_iou80_full_manual_box_clip\best_contact_sheet.jpg`

## 판단 기준

1. `best.json`의 `mean_iou_positive`가 `0.80` 이상이면 목표 달성.
2. `0.70` 전후에 머물면 SAM3 박스 프롬프트만으로는 수동 라벨 수준까지 맞추기 어렵다고 판단.
3. 그 경우 SAM3는 자동 초안 생성용으로 쓰고, 실제 학습 데이터는 브러시 라벨링으로 보정한 뒤 YOLO11-seg를 학습하는 쪽이 더 현실적이다.
4. SAM3.1 가중치/model id를 확보하면 `--sam3-models model_id_or_path`에 추가해서 같은 루프로 비교한다.
