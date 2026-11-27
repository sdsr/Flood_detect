# 침수 라벨링·렌더링·학습 도구 안내

## 저장소 구성

| 작업 | 진입점 | 준비할 항목 |
|---|---|---|
| YOLO 수면 추론·시간 안정화 | `tools/preview_water_edge.py` | 영상과 침수 segmentation 모델 |
| 안정화 렌더링 프리셋 | `scripts/render_water_edge_stable_yolo26s.ps1` | `-Source`, `-Model`, 선택적으로 `-Device` |
| 수동 라벨 편집 | `tools/manual_label_server.py` | `images/`, `labels/`가 있는 데이터셋 |
| 자동 라벨 후보·검수 | `tools/build_auto_label_candidates.py`, `tools/build_label_review_queue.py` | 원본 이미지와 라벨/모델 |
| pseudo-label 검수 | `tools/review_pseudo_labels.py` | `images/`, `labels/`, `overlays/` |
| 마스크 IoU 평가 | `tools/evaluate_auto_label_methods_iou.py`, `tools/evaluate_yolo_postprocess_iou.py` | 사람이 검수한 정답과 예측 |
| 다른 GPU PC에서 학습 | `remote_flood_training/README_KO.md` | 원본 데이터·라벨 및 초기 모델 |
| FDMS와 같은 후처리로 영상 비교 | `tools/apply_trained_flood_model_video.py` | 별도 FDMS checkout과 호환 실행 환경 |

이 저장소의 일반 라벨러는 `water`/`muddy_water` 두 클래스를 다룹니다.
원격 학습 패키지는 `flood_water` 하나로 정규화합니다. 서로 다른 단계의 라벨 체계이므로
데이터 병합은 `remote_flood_training/prepare_dataset.py`와 검증기를 통해 수행합니다.

## 기본 환경과 실행

저장소 루트에서 실행합니다. 가상환경은 PC마다 다시 만듭니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-yolo.txt -r requirements-review.txt
.\.venv\Scripts\python.exe tools/preview_water_edge.py --help
.\.venv\Scripts\python.exe tools/manual_label_server.py --help
```

GPU용 PyTorch는 대상 GPU와 맞는 빌드를 먼저 설치하세요. 이 프로젝트의 CPU 테스트는
GPU 처리 속도나 실제 침수 정확도를 보장하지 않습니다.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/render_water_edge_stable_yolo26s.ps1 `
  -Source "E:\videos\cctv.mp4" -Model "E:\models\best.pt" `
  -Output "E:\results\overlay.mp4" -Device cpu

.\.venv\Scripts\python.exe tools/manual_label_server.py `
  --dataset "E:\labels\source" --save-dataset "E:\labels\reviewed"
```

라벨 편집기는 기본적으로 `127.0.0.1:8765`에서 실행됩니다. 브러시 수정 후 폴리곤 삭제나
전체 smoothing을 하려면 먼저 저장하여 마스크와 폴리곤을 동기화해야 합니다.
YOLO 폴리곤으로 표현할 수 없는 내부 구멍은 저장 오류로 안내되며, 기존 라벨은 유지됩니다.

`review_pseudo_labels.py`의 삭제 버튼은 선택한 이미지·라벨·오버레이 파일을 삭제하므로
검수용 복사본에서 사용합니다. 웹 검수 도구는 로컬 작업용입니다.

## FDMS 영상 비교

`apply_trained_flood_model_video.py`는 외부 FDMS backend의 모델 어댑터와 후처리를 재사용합니다.
이 저장소만으로는 해당 모듈이 제공되지 않으므로 `--help`의 경로 옵션에 맞춰
호환 FDMS checkout, 입력 영상, 모델과 SHA-256을 지정합니다. FFmpeg는 실행 환경의
`imageio-ffmpeg` 또는 명시한 실행 파일을 사용합니다.

```powershell
$expectedModelHash = "모델을 전달받을 때 확인한 64자리 SHA256"
.\.venv\Scripts\python.exe tools/apply_trained_flood_model_video.py `
  --fdms-root "E:\FDMS" --source "E:\videos\cctv.mp4" `
  --model "E:\models\best.pt" --expected-sha256 $expectedModelHash `
  --roi-preset full-frame --output "E:\results\comparison.mp4" --check-only
```

검사가 통과하면 `--check-only`를 빼고 실행합니다. 이 어댑터의 현재 실행 프로필은 CPU이며,
일반 렌더러의 `--yolo-device`와 달리 GPU 옵션은 제공하지 않습니다.
FDMS별로 고정한 Ultralytics가 필요하면 `--ultralytics-target`으로 패키지 상위 폴더를 지정합니다.

과거 포항 영상에 사용한 ROI는 다른 카메라에 그대로 적용할 수 없습니다.
ROI·추론 크기·시간 필터가 다른 결과를 동일한 조건의 성능 비교로 해석하지 마세요.
GPU 렌더링 속도는 실제 GPU에서 측정해야 하며, CPU 테스트나 학습 mAP에서 추정하지 않습니다.

## 원격 학습 패키지

`remote_flood_training/`은 이 프로젝트에서 사용한 학습 코드의 보존용 사본입니다.
학습 전용 저장소는 [Flood_Images_Training_yolo](https://github.com/sdsr/Flood_Images_Training_yolo)이며,
자동 동기화는 되지 않습니다. 두 곳을 수정할 때는 사용한 커밋/설정을 함께 기록하세요.
이 코드 공개에는 `raw/`, `prepared/`, `.venv/`, 새 모델과 학습 결과를 포함하지 않습니다.

## 실험 도구와 과거 보고서

`exp*`, `*_probe.py`, `*_sweep.py`, `gen_raw*`, `_probe_video.py`, `_quality_grid.py`,
`_survey_hakpa.py` 등은 당시 실험을 기록한 스크립트입니다. 특정 영상·모델 경로가 남아 있고,
일부는 실행 즉시 작업을 시작하므로 일괄 import하거나 실행하지 마세요.
AI Hub 조사 도구도 원본 데이터의 로컬 다운로드 경로를 확인한 후 실행합니다.
이 코드들은 일반 CLI와 달리 다른 데이터셋에서의 동작 검증을 완료한 상태가 아닙니다.

연구 문서의 IoU/mAP 수치와 모델 경로는 문서에 적힌 날짜·데이터셋·설정에 한정됩니다.
해당 모델/정답/결과 파일은 별도로 준비해야 하며, 현재 배포 모델의 성능을 뜻하지 않습니다.

SAM3와 open-vocabulary 실험 환경은 분리합니다. 두 requirements 파일은
서로 다른 Transformers 버전을 요구하므로 한 가상환경에 함께 설치하지 않습니다.

```powershell
python -m venv .venv-sam3
.\.venv-sam3\Scripts\python.exe -m pip install -r requirements-sam3.txt
python -m venv .venv-open-vocab
.\.venv-open-vocab\Scripts\python.exe -m pip install -r requirements-open-vocab.txt
```

모델별 접근 승인과 가중치는 별도입니다. 위 두 연구 환경의 전체 설치·추론은
이번 코드 정리 과정에서 재실행하지 않았습니다.

## 검증

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
node --test tests/manual_label_state.test.cjs
.\.venv\Scripts\python.exe remote_flood_training/smoke_test.py
```

라벨러 JavaScript 회귀 검사는 Node.js가 필요하며, 상태·저장 흐름을 검사합니다.
실제 브라우저의 화면 렌더링 검사를 대체하지 않습니다.
학습 smoke test는 합성 데이터로 병합·변환·검증 흐름을 검사하며 실제 GPU 학습은 하지 않습니다.
원본 CCTV, 새 학습 모델, 실제 GPU를 사용한 통합 검증은 이 테스트와 구분합니다.
