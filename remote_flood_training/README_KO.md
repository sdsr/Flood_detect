# 침수 세그멘테이션 원격 GPU 학습 패키지

이 폴더는 2026년 8월에 구성한 학습 코드의 재현용 스냅샷입니다.
학습 전용 저장소는 [Flood_Images_Training_yolo](https://github.com/sdsr/Flood_Images_Training_yolo)이며,
두 저장소의 파일이 자동으로 동기화되지는 않습니다. 버전별 변경 이력을 확인한 뒤 사용할 복사본을 선택하세요.

코드는 이 폴더만 다른 Windows 또는 Linux GPU PC로 복사해 사용할 수 있습니다.
Git에는 원본 데이터, 준비된 데이터셋, 모델 가중치가 포함되지 않으므로 아래 절차로 별도 준비해야 합니다.
`stage_local_assets.ps1`의 기본 경로와 아래 PC 경로는 당시 환경의 예시입니다.
다른 PC에서는 `-Checkpoint`, `-UwBench`, `-OurCctv`에 실제 경로를 지정하세요.
목표 라벨은 하나뿐입니다.

```text
0: flood_water
```

`floodedroads`에서는 `water`만, `0111`에서는 `flooding`만 남깁니다.
`road`, `car`, `person`, `scooter`를 클래스 0으로 합치지 않습니다.
`real_cctv_flood`의 semantic PNG mask는 YOLO polygon으로 자동 변환합니다.

## 1. 최종 폴더 구조

```text
remote_flood_training/
├─ models/
│  └─ flood_yolo26s_current_best.pt
├─ raw/
│  ├─ floodedroads/
│  ├─ 0111/
│  ├─ real_cctv_flood/
│  ├─ uw_bench/                 # 선택
│  │  ├─ JPEGImages/
│  │  └─ SegmentationClass/
│  └─ our_cctv/                 # 선택, 기존 우리 학습 데이터
│     ├─ images/{train,val}/
│     ├─ labels/{train,val}/
│     └─ data.yaml
├─ prepared/
│  └─ flood_water_v1/           # prepare_dataset.py가 생성
├─ runs/                         # 학습 결과
├─ roboflow_downloads.yaml
├─ sources.yaml
├─ download_roboflow.py
├─ prepare_dataset.py
├─ validate_dataset.py
└─ train.py
```

## 2. 기존 PC의 모델과 데이터를 스테이징

현재 최종 모델은 다음 체크포인트입니다.

```text
C:\Users\TAEWOOK\Desktop\flood_model_compare\
yolo26s_neg0_45_e220_img1024_b16\weights\best.pt
```

현재 확인된 SHA-256은 다음과 같습니다.

```text
3F1F324DAEB59536F940DBACCCD4C3EC05763A24ADAA49150B95331CE7D125F1
```

모델만 이 폴더에 복사하려면 현재 PC에서 실행합니다.

```powershell
powershell -ExecutionPolicy Bypass -File .\stage_local_assets.ps1
```

UW-Bench와 기존 우리 CCTV 학습셋도 함께 복사하려면 다음과 같이 실행합니다.

```powershell
powershell -ExecutionPolicy Bypass -File .\stage_local_assets.ps1 `
  -IncludeUwBench `
  -IncludeOurCctv
```

그 후 `remote_flood_training` 폴더 전체를 GPU PC로 복사합니다. `.venv`는
복사하지 말고 GPU PC에서 새로 만듭니다.

## 3. Roboflow 데이터 다운로드

가장 안전한 방법은 각 프로젝트를 로그인한 본인 Roboflow workspace로
Fork하고, `Auto-Orient` 외 resize와 augmentation을 모두 끈 새 버전을 만드는
것입니다. `roboflow_downloads.yaml`의 `ref`를 본인 버전으로 바꾸고
`upstream_version: false`로 설정합니다.

- `floodedroads`: `YOLOv8` 형식. Instance Segmentation 프로젝트이므로 polygon이 유지됩니다.
- `0111`: `YOLOv8` 형식. Instance Segmentation 프로젝트이므로 polygon이 유지됩니다.
- `real_cctv_flood`: `Semantic Segmentation Masks` 형식(`png-mask-semantic`).

여기서 `YOLOv8`은 모델 세대가 아니라 Roboflow의 polygon TXT 내보내기
형식 이름입니다. 생성된 `class x1 y1 ...` 정규화 polygon은 YOLO26-seg
학습에도 그대로 사용합니다. `real_cctv_flood`의 PNG mask는 준비 단계에서
같은 polygon 형식으로 변환합니다.

원본 공개 버전을 바로 받을 수도 있지만 기존 Roboflow 버전에 resize 또는
augmentation이 포함됐을 수 있습니다. 특히 `real_cctv_flood`는 원본 56장보다
많은 파생 이미지가 생성된 버전일 수 있으므로 Fork 후 무증강 버전을 권장합니다.

PowerShell 세션에서 API key를 설정하고 다운로드합니다. 키는 파일에 저장하지 않습니다.

```powershell
$env:ROBOFLOW_API_KEY = "본인_API_KEY"
.\.venv\Scripts\python.exe .\download_roboflow.py
Remove-Item Env:ROBOFLOW_API_KEY
```

현재 설정 파일은 `dongin-system` workspace에 만든 무증강·무리사이즈 v1을
가리킵니다. 원본 공개 workspace의 기존 버전을 직접 쓰도록 ref를 되돌린 경우에만
다음 옵션이 필요합니다.

```powershell
.\.venv\Scripts\python.exe .\download_roboflow.py --allow-upstream-versions
```

다운로드 성공 시 각 폴더에 `.roboflow_download_complete.json`이 생깁니다.
중간 실패로 파일만 일부 남고 완료 마커가 없으면 다음 실행은 완료로 오인하지
않고 중단합니다.

웹에서 ZIP으로 직접 받았다면 각각 압축을 풀어 `raw/floodedroads`,
`raw/0111`, `raw/real_cctv_flood`에 놓으면 됩니다. 하위 폴더가 한 단계 더
생겨도 준비 스크립트가 `data.yaml`과 `_classes.csv`를 재귀적으로 찾습니다.

## 4. GPU PC 환경 설치

Python 3.11 또는 3.12를 권장합니다. Windows에서는 다음을 실행합니다.

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
```

그다음 GPU PC의 OS, 드라이버, CUDA에 맞는 PyTorch 명령을
https://pytorch.org/get-started/locally/ 에서 선택해 먼저 설치합니다. 예시 명령을
무조건 복사하지 말고 새 PC 조건에 맞는 명령을 사용해야 합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe .\check_gpu.py
```

`cuda_available: True`와 GPU 이름이 출력되어야 합니다.

## 5. 단일 클래스 데이터로 변환·검증

```powershell
powershell -ExecutionPolicy Bypass -File .\run_prepare.ps1
```

이 명령은 다음 작업을 수행합니다.

1. 원본 `data.yaml`과 `_classes.csv`에서 실제 클래스 번호를 읽습니다.
2. `water/flooding`만 `0: flood_water`로 변환합니다.
3. semantic/binary PNG mask를 YOLO polygon으로 변환합니다. UW-Bench는
   RGB `[128,0,0]`만 물로 허용하고, all-zero grayscale mask는 dry negative로 처리합니다.
4. EXIF 회전을 정규화합니다.
5. 픽셀 기준 SHA-256 완전 중복을 제거합니다. 동일 이미지의 라벨이 다르면
   어느 한쪽을 임의 채택하지 않고 해당 pixel group 전체를 제외합니다.
6. 모든 이미지·라벨 대응, 클래스 번호, polygon 좌표를 검사합니다.
7. `prepared/flood_water_v1/previews`에 오버레이 검수 이미지를 만듭니다.

기본 실행은 train/val/test 사이에서 거의 같은 프레임이 발견되면 중단합니다.
`0111`, `floodedroads`, UW-Bench, 기존 우리 CCTV는 관련 프레임이 검증 세트에
새지 않도록 train 전용으로 넣습니다. `real_cctv_flood`는 Roboflow의 무작위
split을 사용하지 않고 CCTV 사건 ID 단위로 40 train / 8 val / 8 test에
배치합니다. 꼭 경고를 감수하고 진행할 때만 다음을 사용합니다.

```powershell
powershell -ExecutionPolicy Bypass -File .\run_prepare.ps1 -AllowNearDuplicates
```

다음 파일을 학습 전에 확인합니다.

```text
prepared/flood_water_v1/manifests/stats.json
prepared/flood_water_v1/manifests/duplicates.csv
prepared/flood_water_v1/manifests/near_duplicate_cross_split.csv
prepared/flood_water_v1/validation_report.json
prepared/flood_water_v1/previews/
```

`duplicates.csv`의 `label_conflict=1`은 반드시 `resolution=dropped_all`이어야
합니다. 이 경우 충돌한 동일 이미지 그룹은 이미지·라벨·manifest에서 모두
제외됐다는 뜻입니다. `resolution=unresolved`가 하나라도 있으면 준비 또는
검증 단계가 실패합니다.

`near_duplicate_cross_split.csv`에는 육안상 거의 같은 프레임이 train과
val/test에 나뉘었을 가능성을 기록합니다. 항목이 많으면 Roboflow에서 같은
카메라·영상 단위로 split을 다시 만들거나, 해당 그룹을 한 split으로 모아야
합니다. `run_prepare.ps1`은 아래 엄격 검증을 기본으로 실행합니다.

```powershell
.\.venv\Scripts\python.exe .\validate_dataset.py `
  --dataset .\prepared\flood_water_v1 `
  --fail-on-near-duplicates
```

## 6. 기존 PT에서 새 학습 시작

기존 `best.pt`를 초기 가중치로 사용하는 것이 권장됩니다.

```powershell
powershell -ExecutionPolicy Bypass -File .\run_train.ps1 `
  -Batch -1 `
  -Epochs 100 `
  -Device 0 `
  -Name merged_stage1
```

VRAM 자동 배치는 `-Batch -1`입니다. 부족하거나 자동 배치가 불안정하면
`-Batch 4` 또는 `-Batch 8`로 지정합니다. 최종 모델은 보통 다음에 저장됩니다.

```text
runs/flood_yolo26s/merged_stage1/weights/best.pt
```

중요: 이것은 새 데이터로 시작하는 **warm-start fine-tuning**입니다.
`resume=True`는 사용하지 않습니다. `resume`은 같은 데이터와 설정으로 돌리던
학습이 중단됐을 때 그 실행의 `last.pt`를 이어갈 때만 사용합니다.

또한 준비 단계에서 이미 단일 클래스 0만 남겼으므로 학습에 `single_cls=True`를
주지 않습니다. 원본 다중 클래스에 이 옵션을 사용하면 차량과 도로까지 물로
학습되는 심각한 라벨 오염이 생깁니다.

## 7. 기존 우리 데이터도 필요한 이유

기존 PT만 사용하고 공개 데이터만 오래 학습하면 새 영상 분포에 맞춰지면서
기존 CCTV 성능을 일부 잊을 수 있습니다. 따라서 가능하면 `our_cctv`도 함께
넣는 것이 좋습니다. 가장 안전한 최종 절차는 다음과 같습니다.

1. 기존 `best.pt`에서 공개 데이터 + UW-Bench + 우리 CCTV를 혼합 학습합니다.
2. 그 결과의 `best.pt`를 시작점으로 우리 CCTV 중심 데이터에서 낮은 학습률로
   20~40 epoch 추가 미세조정합니다.
3. 학습에 쓰지 않은 카메라/영상으로 기존 모델과 새 모델의 오탐과 누락을 비교합니다.

현재 `sources.yaml`은 Roboflow 세 개를 필수, UW-Bench와 우리 CCTV는 폴더가
있을 때만 자동 포함하도록 설정되어 있습니다.

## 8. Linux 실행 요약

```bash
python3 -m venv .venv
source .venv/bin/activate
# 먼저 해당 GPU/CUDA에 맞는 torch 설치
python -m pip install -r requirements.txt
python check_gpu.py
export ROBOFLOW_API_KEY='본인_API_KEY'
python download_roboflow.py
unset ROBOFLOW_API_KEY
python prepare_dataset.py --config sources.yaml --clean
python validate_dataset.py --dataset prepared/flood_water_v1
python train.py --batch -1 --epochs 100 --device 0 --name merged_stage1
```
