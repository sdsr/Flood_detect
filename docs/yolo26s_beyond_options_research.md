# YOLO26s-seg 외 침수 검출 개선 방법 검토

작성 기준일: 2026-07-14

## 1. 결론

현재 문제는 크게 세 종류다.

1. 프레임마다 마스크가 나타났다 사라지는 시간축 불안정
2. 젖은 도로, 반사, 인도 및 건물을 침수로 잡는 오탐
3. 얕은 흙탕물이나 화면 위쪽처럼 모델이 처음부터 놓치는 미탐

`confidence`, morphology, 입력 크기 같은 YOLO26s-seg 옵션만으로 세 문제를 동시에 해결하기는 어렵다. 현재 모델을 버리기보다 아래 조합으로 확장하는 것이 비용 대비 가장 유리하다.

`YOLO26s 후보 마스크 -> 영역 추적/히스테리시스 -> 광학 흐름 보조 -> 카메라별 허용 구역 -> 오탐 검증 -> 표시`

우선순위는 다음과 같다.

| 순위 | 방법 | 해결 대상 | A30 추가 비용 | 권장도 |
| ---: | --- | --- | --- | --- |
| 1 | 영역 단위 추적 + confidence 히스테리시스 | 깜빡임, 갑작스러운 소멸 | 매우 낮음 | 즉시 적용 |
| 2 | 정적 카메라 허용 구역/금지 구역 | 건물, 하늘, 불필요한 인도 오탐 | 거의 없음 | 즉시 적용 |
| 3 | Optical flow 마스크 전파 | 프레임 사이 끊김, 경계 흔들림 | 낮음~중간 | 짧은 비교 실험 |
| 4 | Hard-negative 검증기 | 큰 젖은 도로/반사 오탐 | 낮음 | 데이터 축적 후 적용 |
| 5 | SegFormer 계열 semantic 모델 비교 | 넓고 비정형인 물 영역의 연속성 | 중간 | YOLO와 A/B 비교 |
| 6 | Cutie/XMem/DEVA 영상 전파 | 긴 구간의 마스크 지속성 | 중간~높음 | 오프라인 라벨링 우선 |
| 7 | DenseCRF/가이드 필터 | 경계 모양 다듬기 | 중간 | 마지막 단계 |

## 2. 가장 먼저 적용할 방법

### 2.1 픽셀 투표 대신 영역 단위 상태 추적

현재 `9프레임 중 5표 + 18프레임 유지`는 픽셀마다 따로 판단한다. 물 경계가 몇 픽셀만 움직여도 가장자리가 흔들리고, 작은 영역은 통째로 켜졌다 꺼질 수 있다.

권장 상태는 다음과 같다.

- `CANDIDATE`: 처음 발견된 영역
- `ACTIVE`: 최근 5회 중 3회 이상 검출되면 표시
- `GRACE`: 검출이 끊겨도 약 1초 동안 이전 마스크 유지
- `REMOVED`: 유예 시간 동안 다시 검출되지 않으면 제거

프레임 사이 영역은 mask IoU와 중심점 거리로 연결한다. 시작과 유지 기준을 다르게 두는 confidence 히스테리시스도 함께 쓴다.

- 새 영역 시작: `conf_on = 0.30~0.35`
- 이미 활성인 영역 유지: `conf_off = 0.15~0.20`
- 표시 alpha는 5~8 처리 프레임에 걸쳐 천천히 증가/감소

이 방식은 새 AI 모델 없이 구현할 수 있고 현재 깜빡임 문제에 가장 직접적이다. 단, 모델이 계속 놓치는 넓은 영역을 새로 만들어 주지는 못한다.

### 2.2 Soft mask 시간 평균

이진 마스크를 바로 합치지 말고 최근 마스크를 0~1 점유 확률로 평균한다.

`stable = 0.75 * previous + 0.25 * current`

- 활성화 임계값: `0.60`
- 유지 임계값: `0.35`

두 임계값 사이에서는 이전 상태를 유지한다. unconditional union이나 큰 closing보다 영역이 덜 부풀고, 화면 끝까지 라벨된 부분도 비교적 안정적으로 유지된다.

### 2.3 카메라별 scene validity map

고정 CCTV에서는 매 프레임 장면 의미를 다시 추론할 필요가 없다. 카메라마다 한 번만 다음 지도를 저장한다.

- 허용: 차도, 실제 침수가 번질 수 있는 인도 및 교차로
- 금지: 건물 벽, 하늘, 간판, 전선, 영상 검은 여백
- 경계 유예: 허용 구역 외곽에 10~30픽셀 soft margin

수동 polygon이 가장 정확하고 실행 비용이 없다. 초안을 자동 생성하려면 Cityscapes 사전학습 SegFormer의 `road`, `sidewalk`, `building`, `sky` 결과를 사용한 뒤 한 번만 손으로 수정할 수 있다. NVIDIA의 CitySemSegFormer 모델 카드도 도로, 인도, 건물, 하늘을 포함한 19개 도시 클래스를 명시한다.

주의: 이번 영상처럼 물이 인도까지 넘치는 경우 `road`만 허용하면 실제 침수를 잘라 버린다. 차도와 침수 가능 인도를 모두 포함해야 한다.

## 3. 프레임 사이 마스크 전파

### 3.1 Optical flow

이전 안정 마스크를 현재 프레임으로 warp하고 YOLO 현재 마스크와 비교한다.

1. 이전 프레임에서 현재 프레임으로 flow 계산
2. 이전 안정 마스크를 현재 좌표로 이동
3. 현재 YOLO와 겹치는 부분은 강하게 유지
4. YOLO가 놓친 부분은 0.3~0.7초만 약하게 유지
5. 차량처럼 빠르게 이동한 영역은 forward/backward consistency로 제외

프로토타입은 OpenCV Farneback으로 만들고, 품질이 부족하면 SEA-RAFT를 비교한다. SEA-RAFT는 기존 RAFT보다 효율성과 일반화를 개선한 optical-flow 모델이다. A30에는 Optical Flow Accelerator가 있으므로 실제 서비스에서는 NVIDIA Optical Flow SDK 사용도 검토할 수 있다.

광학 흐름은 물인지 판단하지 않는다. 따라서 단독 검출기가 아니라 YOLO 사이의 짧은 공백을 연결하는 용도로만 사용한다.

### 3.2 Cutie, XMem, DEVA

- XMem은 장기 메모리 기반 video object segmentation으로 긴 영상에서 제한된 GPU 메모리를 목표로 한다.
- Cutie는 object-level memory를 사용해 distractor가 있는 영상에서 XMem보다 강한 일관성을 목표로 한다.
- DEVA는 이미지 검출기와 class-agnostic 양방향 시간 전파를 분리하므로 YOLO 마스크를 주기적으로 넣는 구조와 잘 맞는다.

권장 사용법은 YOLO를 완전히 대체하는 것이 아니다.

- YOLO keyframe: 0.5~1초마다 새 마스크 생성
- Cutie/DEVA: 중간 프레임으로 전파
- YOLO와 전파 결과가 크게 불일치하면 메모리 초기화

물은 고정된 물체가 아니라 넓어지고 합쳐지는 비정형 표면이다. 따라서 자동차나 사람을 추적할 때보다 memory drift 가능성이 크다. 먼저 1분 구간에서 실험하고, 실시간 표시보다 자동 라벨 생성에 우선 활용하는 편이 안전하다.

## 4. 모델 구조를 바꾸는 대안

### 4.1 Semantic segmentation

YOLO26-seg는 instance segmentation 계열이다. 반면 침수는 개별 물체의 개수를 셀 필요 없이 모든 `flood_water` 픽셀을 하나의 의미 영역으로 분류하는 semantic segmentation에 더 자연스럽다.

비교 후보:

- SegFormer-B0/B1: decoder가 가볍고 크기별 모델 선택 가능
- PIDNet-S: detail, context, boundary를 분리해 실시간성과 경계를 함께 겨냥
- RTFormer: GPU 친화적인 dual-resolution transformer 기반 실시간 semantic 모델
- Mask2Former: semantic, instance, panoptic segmentation을 한 구조에서 지원
- DeepLabV3+ 또는 U-Net 계열: 작은 데이터에서 단순한 단일 클래스 baseline으로 유용

현재 YOLO polygon 라벨은 semantic PNG mask로 자동 변환할 수 있으므로 라벨을 다시 그릴 필요는 없다. 처음에는 SegFormer-B0 또는 가벼운 U-Net으로 같은 train/validation split을 사용해 비교한다.

semantic 모델의 장점은 넓고 연결된 영역을 학습하기 쉽다는 점이다. 단점은 차량 구멍을 어떻게 라벨링했는지, 화면 끝과 인도 경계를 얼마나 일관되게 칠했는지에 더 민감하다는 점이다.

### 4.2 Hard-negative 검증기

YOLO가 만든 각 마스크의 bounding box와 주변 문맥을 작은 분류 모델에 넣어 `flood / non-flood`를 다시 판단한다.

학습 데이터는 새로 구하기보다 현재 모델의 오탐에서 모은다.

- positive: 수동 확인된 침수 영역 crop
- hard negative: 젖은 도로, 헤드라이트 반사, 횡단보도, 갈색 인도, 건물 외벽

최종 규칙 예시:

`YOLO conf >= 0.25 AND verifier flood probability >= 0.65`

이 방식은 큰 오탐을 줄이는 데 유리하지만 미탐을 복원하지는 못한다. 현재 empty 프레임은 전체 화면 negative이고, 검증기는 모델이 실제로 헷갈린 부분만 다시 배우므로 역할이 다르다.

### 4.3 깊이 및 배경 변화 보조 신호

Depth Anything V2 같은 단안 깊이 모델은 물을 직접 검출하지는 못하지만, 고정 카메라에서 수직 건물과 원거리 하늘을 배제하는 geometry guard 초안을 만들 수 있다. 비와 반사 때문에 프레임마다 깊이를 다시 계산하기보다 대표 프레임에서 만든 지도를 사람이 한 번 수정해 고정 사용하는 편이 낫다.

마른 날 기준 영상이 생기면 현재 프레임과 정합한 뒤 색, 질감, 반사 변화량을 보조 feature로 넣는 방법도 가능하다. OpenCV MOG2/KNN background subtraction은 정적 카메라의 움직이는 전경을 찾는 기법이므로 차량과 빗방울에 강하게 반응한다. 침수 검출기로 단독 사용하지 말고, dry-reference 변화량이나 오탐 분석용으로만 사용한다.

## 5. 경계 후처리

DenseCRF나 guided filter는 RGB 색 경계에 마스크를 맞춰 외곽선을 매끄럽게 만들 수 있다. 하지만 다음 한계가 있다.

- 모델이 놓친 물 영역을 의미적으로 복원하지 못함
- 헤드라이트 반사, 횡단보도, 차량 경계에 잘못 달라붙을 수 있음
- 시간축 깜빡임은 별도로 해결해야 함

따라서 region tracking과 scene validity map을 먼저 적용한 뒤 마지막 시각 품질 단계에서만 비교한다. 원 논문인 DenseCRF는 모든 픽셀 쌍을 고려하는 CRF를 효율적으로 추론하는 방법을 제시한다.

## 6. 데이터가 적을 때 효과가 큰 학습 개선

무작위 증강으로 이미지 수만 늘리는 것보다 오류 중심 보강이 중요하다.

1. 현재 모델로 전체 영상을 실행한다.
2. confidence가 높은 오탐, 갑자기 생긴 큰 영역, 연속 미탐 구간을 자동 추출한다.
3. 서로 거의 같은 프레임은 제거한다.
4. 오류 유형별로 20~50장만 정확히 수정한다.
5. 시간상 인접한 프레임이 train과 validation에 동시에 들어가지 않게 연속 구간 단위로 분리한다.

권장 증강:

- 밝기, gamma, 대비, 채도, 비/안개 강도 변화
- JPEG 압축, blur, 약한 노이즈
- 제한적인 crop/scale/translate

주의할 증강:

- 강한 copy-paste: 물의 원근과 표면 문맥을 깨뜨릴 수 있음
- 과도한 mosaic: 넓은 연속 침수 영역의 구조를 훼손할 수 있음
- 고정 카메라 전용 모델에서 무조건적인 좌우 반전: 장면 위치 상관관계를 흐릴 수 있음

## 7. A30 적용 판단

A30은 24GB HBM2와 Optical Flow Accelerator, 4개의 NVDEC를 제공한다. 현재 YOLO26s 한 개에 영역 추적, static validity map, 간단한 flow를 추가하는 구성은 충분히 시험할 가치가 있다. 다만 Cutie 또는 두 번째 semantic 모델까지 동시에 실행하면 실측이 필요하다.

배포 순서:

1. PyTorch FP16으로 정확도와 처리량 측정
2. YOLO26s를 TensorRT FP16로 export
3. 동일 1분 영상에서 mask IoU와 처리 FPS 비교
4. 정확도 차이가 허용될 때만 TensorRT 사용
5. INT8은 대표 침수/비침수 calibration 데이터가 준비된 뒤 별도 검증

Ultralytics 공식 문서는 TensorRT export가 GPU에서 최대 5배 속도 향상을 낼 수 있다고 안내하지만, 이는 현재 모델과 A30에서 보장되는 수치가 아니므로 반드시 실측한다.

## 8. 권장 실험 순서

### 실험 A: 외부 모델 없음

- 현재 YOLO26s 고정
- connected-component IoU 추적
- `conf_on=0.32`, `conf_off=0.18`
- 5회 중 3회 확인, hold 15~18회
- alpha fade 6회

평가: 깜빡임 횟수, 미탐 시작 지연, 잔상 길이

### 실험 B: Optical flow 보조

- 실험 A + Farneback 또는 SEA-RAFT
- YOLO 사이 한 처리 프레임만 전파
- 전파 마스크 단독 수명은 최대 0.5초

평가: 경계 이동량, 차량 주변 잔상, 처리 FPS

### 실험 C: 장면 제약과 오탐 검증

- 영일대용 road+sidewalk 허용 지도
- 건물/하늘 금지
- hard-negative crop verifier

평가: 비침수 구간 false-positive frame 비율

### 실험 D: 모델 비교

- 동일 라벨과 동일 시간 구간 split
- YOLO26s-seg 대 SegFormer-B0/B1
- spatial IoU뿐 아니라 temporal flicker와 negative clip FP도 함께 측정

## 9. 성공 지표

validation mAP만으로는 현재 영상 품질을 판단하기 어렵다. 다음을 함께 기록한다.

- 수동 라벨 기준 mask IoU 및 Dice
- 침수 프레임 recall
- 비침수 프레임 중 마스크가 한 픽셀이라도 나온 비율
- 초당 mask area 변화량
- 영역이 0.3초 이내에 생겼다 사라진 횟수
- A30 processed FPS와 end-to-end latency

## 10. 참고 자료

- [Cutie, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Putting_the_Object_Back_into_Video_Object_Segmentation_CVPR_2024_paper.html)
- [XMem 공식 구현](https://github.com/hkchengrex/XMem)
- [DEVA, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Cheng_Tracking_Anything_with_Decoupled_Video_Segmentation_ICCV_2023_paper.pdf)
- [SEA-RAFT 공식 구현](https://github.com/princeton-vl/SEA-RAFT)
- [SegFormer 공식 구현](https://github.com/NVlabs/SegFormer)
- [NVIDIA CitySemSegFormer 모델 카드](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/citysemsegformer)
- [PIDNet, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Xu_PIDNet_A_Real-Time_Semantic_Segmentation_Network_Inspired_by_PID_Controllers_CVPR_2023_paper.html)
- [RTFormer, NeurIPS 2022](https://proceedings.nips.cc/paper_files/paper/2022/file/30e10e671c5e43edb67eb257abb6c3ea-Paper-Conference.pdf)
- [Mask2Former 공식 구현](https://github.com/facebookresearch/Mask2Former)
- [Depth Anything V2 공식 구현](https://github.com/DepthAnything/Depth-Anything-V2)
- [OpenCV background subtraction 문서](https://docs.opencv.org/master/d1/dc5/tutorial_background_subtraction.html)
- [영상 segmentation temporal consistency 평가, WACV 2022](https://openaccess.thecvf.com/content/WACV2022/html/Zhang_Perceptual_Consistency_in_Video_Segmentation_WACV_2022_paper.html)
- [DenseCRF 원 논문](https://arxiv.org/abs/1210.5644)
- [Ultralytics YOLO26 export 문서](https://docs.ultralytics.com/modes/export)
- [NVIDIA A30 공식 사양](https://www.nvidia.com/en-us/data-center/products/a30-gpu/)

## 11. 최종 권고

다음 구현은 `영역 단위 히스테리시스 + soft mask EMA`로 잡는다. 이 단계는 현재 모델을 그대로 쓰면서 깜빡임을 줄이고 A30 비용이 거의 없다. 그 다음 동일 1분 구간에 Optical flow를 추가한 A/B 영상을 만든다. 건물과 하늘 오탐은 카메라별 validity map으로 막고, 그 뒤에도 남는 젖은 도로 오탐만 hard-negative 검증기로 처리한다.

SegFormer와 Cutie/DEVA는 유망하지만 첫 단계가 아니다. SegFormer는 YOLO가 반복해서 놓치는 넓은 흙탕물의 대체 모델 비교용, Cutie/DEVA는 프레임 전파와 자동 라벨링용으로 분리해 평가하는 것이 좋다.
