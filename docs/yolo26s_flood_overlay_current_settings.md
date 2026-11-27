# YOLO26s 침수 영역 표시 연구 프리셋 — 2026-07-14

작성 기준일: 2026-07-14

이 문서는 해당 날짜의 실험 설정을 보존한 기록입니다. 본문의 "현재"는 작성 당시를 뜻하며,
2026년 8월 새 모델에 적용한 FDMS ROI·시간 필터 설정과는 다릅니다.
렌더링 스크립트는 이제 `-Model` 인수를 필수로 받으므로 실제 체크포인트 경로를 명시하세요.

## 1. 목적

고정형 CCTV 영상에서 도로의 침수 및 흙탕물 영역을 YOLO26s-seg로 검출하고, 검출 영역을 반투명 청록색 마스크로 표시한다.

현재 설정의 우선순위는 다음과 같다.

1. 프레임마다 마스크가 빠르게 나타났다 사라지는 현상을 줄인다.
2. 마스크 내부의 작은 구멍을 채운다.
3. 실제 물 영역이 화면 끝까지 이어질 때 마스크도 화면 끝까지 이어지게 한다.
4. 굵은 외곽선 없이 반투명 영역만 표시한다.
5. A30에서 카메라 1채널을 실시간에 가깝게 처리할 수 있도록 초당 약 15회 추론한다.

## 2. 현재 모델

| 항목 | 값 |
| --- | --- |
| 모델 | YOLO26s-seg |
| 작업 종류 | Instance segmentation |
| 운영 클래스 | `flood_water` 단일 클래스 |
| 체크포인트 내부 클래스명 | `item` |
| 현재 체크포인트 | `C:\Users\TAEWOOK\Desktop\flood_model_compare\yolo26s_neg0_45_e220_img1024_b16\weights\best.pt` |
| 추론 confidence | `0.25` |
| YOLO 입력 크기 | `1024` |

체크포인트 경로는 현재 PC 기준이다. 다른 PC 또는 A30 서버에서는 `-Model` 인수로 실제 `best.pt` 위치를 지정한다.

## 3. 현재 확정 프리셋

프리셋 파일:

`scripts/render_water_edge_stable_yolo26s.ps1`

### 입력 및 추론

| 옵션 | 값 | 의미 |
| --- | ---: | --- |
| `backend` | `yolo26` | YOLO segmentation 백엔드 사용 |
| `frame-stride` | `2` | 원본 두 프레임마다 한 번 추론 |
| `frame-scale` | `1.0` | 원본 1920x1080 해상도를 그대로 유지 |
| `process-scale` | `1.0` | 축소된 프레임을 추가 축소하지 않음 |
| `yolo-imgsz` | `1024` | YOLO 추론 입력 기준 크기 |
| `yolo-conf` | `0.25` | 마스크 검출 confidence 하한 |
| `surface-preset` | `none` | 고정 ROI를 적용하지 않고 전체 화면 허용 |
| `min-area` | `4800` | 원본 해상도에서 너무 작은 마스크 제거 |

### 마스크 후처리

| 옵션 | 값 | 의미 |
| --- | ---: | --- |
| `mask-open-kernel` | `0` | opening 비활성화, 얇은 물 영역 손실 방지 |
| `mask-close-kernel` | `11` | 원본 해상도에서 가까운 작은 틈 연결 |
| `mask-erode-kernel` | `0` | 마스크 축소 비활성화 |
| `mask-dilate-kernel` | `0` | 전체 마스크 강제 팽창 비활성화 |
| `mask-fill-holes` | 켬 | 마스크 내부의 닫힌 구멍 채움 |
| `mask-edge-snap-pixels` | `32` | 위, 오른쪽, 아래 가장자리의 좁은 틈 보정 |
| `mask-edge-snap-left-pixels` | `64` | 영일대 왼쪽 화면 끝의 빈 띠만 별도 보정 |
| `border-margin` | `0` | 화면 가장자리 마스크를 잘라내지 않음 |

왼쪽 64픽셀 보정은 마스크가 해당 범위 안까지 이미 접근한 행에만 적용한다. 마스크가 멀리 떨어져 있으면 화면 끝까지 임의로 확장하지 않는다. 각 화면 가장자리의 보정은 원본 마스크 기준으로 독립 처리하여 모서리 방향으로 연쇄 확산되지 않게 한다.

이전 960x540 프리셋과 화면상 동일한 비율을 유지하기 위해 원본 해상도 전환 시 면적 기준은 4배, 길이 기준 커널과 가장자리 보정은 약 2배로 환산했다.

### 시간 안정화

| 옵션 | 값 | 의미 |
| --- | ---: | --- |
| `temporal-mode` | `stable` | 최근 프레임 투표와 소멸 유예 적용 |
| `temporal-window` | `9` | 최근 처리 프레임 9장을 확인 |
| `temporal-votes` | `5` | 5장 이상에서 검출된 픽셀 활성화 |
| `temporal-hold-frames` | `18` | 활성 픽셀이 잠시 미검출되어도 18 처리 프레임 유지 |

원본이 약 30fps이고 `frame-stride=2`이므로 처리 주기는 약 15fps다.

- 새 영역 표시 지연: 대략 0.3~0.5초
- 영역 소멸 유예: 대략 1.2~1.6초
- `frame-stride=1`로 바꾸면 같은 `hold-frames=18`은 약 0.6초 수준으로 짧아진다.

### 표시

| 옵션 | 값 | 의미 |
| --- | ---: | --- |
| `hide-edges` | 켬 | 외곽선 숨김 |
| `water-color` | `255,255,0` | BGR 기준 청록색 |
| `mask-alpha` | `0.40` | 반투명 마스크 강도 |
| `hide-hud` | 켬 | 저장 영상의 상태 문구 숨김 |
| `no-window` | 켬 | 배치 렌더링 시 미리보기 창 숨김 |

외곽선 관련 `edge-*` 값은 코드 호환을 위해 남아 있지만 `hide-edges`가 켜져 있으므로 저장 영상에는 선을 그리지 않는다. `edge-bridge-pixels`는 `0`으로 유지하여 서로 떨어진 영역이 과도하게 합쳐지지 않게 한다.

## 4. 실행 명령

### CPU에서 영상 구간 렌더링

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\render_water_edge_stable_yolo26s.ps1 `
  -Source ".\outputs\seekable\3_학파_영일대_seekable_copy.mp4" `
  -Output ".\outputs\water_edge_result.mp4" `
  -Model ".\models\flood_seg\best.pt" `
  -StartMs 1050000 `
  -EndMs 1110000 `
  -Device cpu
```

### A30에서 같은 설정으로 실행

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\render_water_edge_stable_yolo26s.ps1 `
  -Source ".\videos\3_학파_영일대.mp4" `
  -Output ".\outputs\a30_result.mp4" `
  -Model ".\models\flood_seg\best.pt" `
  -StartMs 1050000 `
  -EndMs 1110000 `
  -Device 0
```

출력 마지막 줄의 `throughput`이 다음 기준을 만족하는지 확인한다.

| 처리량 | 판단 |
| --- | --- |
| 20 processed FPS 이상 | 카메라 1채널 실시간 처리에 여유 있음 |
| 15~20 processed FPS | 현재 `frame-stride=2` 설정으로 실시간 가능 |
| 15 processed FPS 미만 | TensorRT FP16 또는 입력 크기 조정 검토 |

1분 구간의 `elapsed`가 60초 미만이면 현재 설정으로 실시간보다 빠르게 처리한 것이다. 저장 인코딩을 끈 실제 서비스 추론은 배치 렌더링보다 빨라질 수 있다.

### 영일대 전체 영상 렌더링

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\render_yeongildae_full_yolo26s.ps1 `
  -Model ".\models\flood_seg\best.pt"
```

출력 위치:

`outputs/model_compare_full/yolo26s_fullres_strongstable_hold18_leftsnap64_yeongildae_full.mp4`

## 5. 현재 전체 렌더링 상태 확인

전체 렌더링은 숨김 백그라운드 프로세스로 실행할 수 있다.

```powershell
# 프로세스 확인
$renderPid = Get-Content .\.codex_yeongildae_fullres_render.pid
Get-Process -Id $renderPid

# 출력 파일 크기와 갱신 시각 확인
Get-Item .\outputs\model_compare_full\yolo26s_fullres_strongstable_hold18_leftsnap64_yeongildae_full.mp4

# 오류 확인: 정상 실행 중이면 비어 있음
Get-Content .\.codex_yeongildae_fullres_render.err.log -Tail 30

# 완료 로그 확인
Get-Content .\.codex_yeongildae_fullres_render.out.log -Tail 30
```

OpenCV MP4 writer는 작업 마지막에 파일 인덱스를 마무리하므로 렌더링 도중에는 영상이 열리지 않거나 끝까지 재생되지 않을 수 있다.

## 6. FDMS 연동 시 권장 구조

권장 흐름:

`FDMS 영상/클립 -> A30 추론 서비스 -> 타임스탬프가 있는 마스크 -> FDMS 플레이어 Canvas 오버레이`

권장 이유:

- 원본 영상을 다시 인코딩하지 않고 유지할 수 있다.
- 사용자 화면에서 침수 마스크 표시를 켜고 끌 수 있다.
- 마스크 면적, confidence, 침수 지속시간을 별도 데이터로 저장할 수 있다.
- 이미 저장된 클립은 마스크를 미리 계산하면 재생 시 AI 지연이 없다.

주의 사항:

1. 영상 PTS와 마스크 타임스탬프를 맞춘다.
2. 영상 비율, 레터박스 및 화면 확대에 맞춰 마스크 좌표를 변환한다.
3. 클립 탐색 또는 카메라 전환 시 temporal 상태를 초기화한다.
4. 실시간 30fps 화면이 필요하면 중간 프레임에 직전 마스크를 재사용하고, 추론은 15fps로 유지한다.
5. 여러 카메라를 동시에 처리하기 전 A30에서 채널별 처리량을 측정한다.

## 7. 조정 시 기준

- 마스크가 너무 자주 사라지면 `temporal-hold-frames`를 늘린다.
- 잔상이 너무 오래 남으면 `temporal-hold-frames`를 줄인다.
- 새 영역 표시가 너무 늦으면 `temporal-votes`를 줄인다. 대신 순간 오탐이 늘 수 있다.
- 오탐이 많으면 `yolo-conf`를 조금 올리되, 얕은 흙탕물 누락 여부를 함께 확인한다.
- 화면 끝의 좁은 빈 띠만 문제라면 해당 방향의 edge snap 값만 조정한다.
- 모델이 아예 예측하지 않은 넓은 영역은 후처리로 복원하지 말고 라벨 보강 후 재학습한다.

## 8. 관련 파일

- `src/water_edge_segmenter.py`: YOLO 추론, 마스크 후처리, 시간 안정화
- `tools/preview_water_edge.py`: 영상/RTSP 입력, CLI, 영상 저장 및 미리보기
- `scripts/render_water_edge_stable_yolo26s.ps1`: 현재 확정 프리셋
- `scripts/render_yeongildae_full_yolo26s.ps1`: 영일대 전체 영상 실행 스크립트
