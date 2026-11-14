# Bearing-UAV용 LoMa-B 미세조정

이 디렉터리는 LoMa matcher의 미세조정 및 동일 iMatch 파이프라인 비교 실험이다. Bearing-UAV 원 모델(VGG 기반 위치/heading 회귀 모델)은 재학습하지 않는다. 기존 데이터·가중치를 변경하지 않고 ZIP을 읽는다. 실행 결과는 `artifacts/`에 있고 최종 수치는 `REPORT.md`를 참조한다.

## 서버와 공식 소스

프로젝트 `/home/gpu_02/trone-imatch-main`은 `.git` 없는 배포 디렉터리다. 프로젝트와 상위 경로에 적용되는 `AGENTS.md`는 없었다. 서버에는 PCI상 RTX A6000 7개가 보이지만, 일반 샌드박스에는 NVIDIA 장치가 없다. **샌드박스 밖에서 실행하면 할당된 RTX A6000 1개, 49,140 MiB를 사용 가능**하다. 일반 셸의 CUDA 실패와 GPU 미보유를 혼동하면 안 된다. 실제 Python CUDA 조회·드라이버·디스크·패키지는 `artifacts/audit_gpu_v1/environment.json`에 기록했다. PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, CUDA runtime 12.1, 드라이버 580.178.04(최대 CUDA 13.0). 초기 디스크 여유 약 453 GiB. 전체 의존성은 audit의 `pip-freeze.txt`와 이 디렉터리 `requirements.txt`에 있다.

공식 소스 우선 조사:

- [LoMa](https://github.com/davnords/LoMa), `train-dev` **b865749154ff3047ab7fc9cf9912ae269aa5ef69**. `third_party/LoMa-train/`에 실제 clone. 조사 당시 main **415caedde23a9ed479172ed174fe4ff7b4514d4b**. [공식 학습 설명](https://github.com/davnords/LoMa/tree/b865749154ff3047ab7fc9cf9912ae269aa5ef69#training), [matcher runner](https://github.com/davnords/LoMa/blob/b865749154ff3047ab7fc9cf9912ae269aa5ef69/train/matcher.py), [loss](https://github.com/davnords/LoMa/blob/b865749154ff3047ab7fc9cf9912ae269aa5ef69/src/loma/matcher/loss.py). 공개 runner의 기본값은 MegaDepth 560x560, 2048 keypoints, AdamW lr 2e-4, batch 8, 1M steps, 8 GPU 예시다. 이번 실험 설정과 구분한다.
- [vismatch](https://github.com/gmberton/vismatch), **91f6f967821fc150750ef1601d37bc9c17645393**, `third_party/vismatch-audit`. 실행 환경에는 설치되지 않았다. `BaseMatcher.forward`가 `@torch.inference_mode()`이고 LoMa의 검출·기술자·match API도 inference mode다. matcher.forward 자체는 gradient를 지원한다. 추론 래퍼를 학습에 사용하지 않는다.
- [Bearing-UAV](https://github.com/liukejia121/bearinguav), upstream HEAD 조사값 **d16e558a14bd0a9142c6901793fe6a6813e4e954**. 로컬 `vendor/bearinguav-main`은 기존 ZIP snapshot이므로 그 commit이라고 단정하지 않는다. [공식 데이터](https://huggingface.co/datasets/HaoyZhou/bearinguav/tree/main), [논문](https://arxiv.org/abs/2603.22153).
- [공개 LoMa-B 가중치](https://github.com/davnords/storage/releases/download/loma/loma_B.pt): SHA256 `3a38824391e22b33bb3e10377c7736243fd8a2fbf1561446e7e133e497c35758`. DaD와 DINOv2 사전 가중치도 로컬에서 찾았으며 SHA256을 강제 검사한다. 전체 LoMa-B state를 `strict=True`로 불러온다.

LoMa 공식 학습 runner와 dense geometry loss는 depth/flow 및 camera geometry를 요구한다. 이 데이터에 임의 depth/flow를 만들어 넣지 않는다. 고정 commit의 공식 LoMa-B 아키텍처·transformer·`MatchAssignment`·`log_double_softmax`를 그대로 재사용하고, Bearing용 ZIP loader와 sparse pseudo loss/학습 loop를 제공한다. 중간 score를 반환하지 않는 inference forward에 의존하지 않고 같은 모듈을 직접 순회한다.

## 원본 자산과 감독 신호

원본 ZIP: `/home/gpu_02/loma-week2-20261110/downloads/Bearing_UAV_90K.zip`. 기존 LoMa weights: 같은 루트의 `downloads/weights/`. 90,000개 256x256 UAV 렌더 이미지, 도시 지도와 256x256 위성 타일, metadata.csv, `_v3d.json`을 확인했다. 4개 타일을 순서대로 좌상·우상·좌하·우하에 놓아 512x512 블록을 구성한다. ZIP에 원본 연속 동영상은 없으며 조사한 로컬 데이터 경로에도 동영상/mesh는 없었다. `audit_gpu_v1/assets.json`은 파일 목록 검사, 학습 도시 JSON 전체 키 조사, 예제 camera metadata와 원본/가중치 해시를 기록한다.

JSON에는 lat/lng/alt, 64m/256px(0.25m/px), 경계 좌표 등이 있지만 **depth, calibrated camera K/R/t, mesh, 실제 H, 픽셀 대응점은 찾지 못했다**. 위치·heading은 pose 평가 GT이지 3D cross-view 전 픽셀의 대응점 GT가 아니다. 특히 건물 높이·원근·지도 취득 시점 차이가 있다. `imatch.pipeline`의 기존 `good_match/good_inl` 평면 진단값은 본 학습 loss·checkpoint 선택·비교 지표에 사용하지 않는다.

선택 방식은 **B: 고정 공개 LoMa-B teacher pseudo-label**이다. synthetic homography 학습은 하지 않았다.

- `labels.py`는 **train.csv와 34bc/36bc만** 허용한다. test와 validation 라벨을 teacher 생성에 넣으면 중단한다. 회전은 GT heading과 무관한 8개 고정 각도, 첫 품질 통과 각도에서 멈춘다.
- confidence >=0.5의 mutual matches, 최소 16개, MAGSAC inlier ratio >=0.5, 정·역 투영 오차 <2px, 두 분할 독립 H fit의 p90 오차 <=2px, 양쪽 4x4 grid 최소 4칸 및 convex hull 면적 >=8%를 요구한다.
- gamma 0.8 영상에서 **다시 검출·기술·매칭**하여 양쪽 endpoint가 2px 내에서 일치하는 점만 남기고 기하·분포 검사를 반복한다. 역순 matching의 mutual index도 확인한다. 역순 검사는 같은 특징을 사용하므로 독립 관측이 아니라 구현/일관성 검사다.
- H는 실제 관측된 sparse matches의 필터로만 사용한다. H를 전체 픽셀에 확장하여 GT로 만들지 않는다. pseudo-label은 외관상 일관적인 오매칭이나 평면 일부 선택 편향을 완전히 제거하지 못한다. 검증된 3D GT라고 부르지 않는다.
- `*.jpg` overlay: 초록=teacher pseudo 대응점, 주황=metadata 평면 가설(진단 전용). Taipei/Tokyo 표본을 직접 열어 도로·건물 윤곽, 좌표축·타일 순서·회전·축척을 확인했다. 주황 점은 초록과 수 px~수십 px 차이나므로 정확한 GT로 사용하지 않았다. 일부 영역의 단일 H 근사는 건물 전체의 정합성을 보증하지 않는다.
- loss는 공식 double-softmax log-assignment의 confidence-weighted positive NLL + 0.1×positive matchability softplus다. unlabeled keypoint를 unmatched negative로 취급하지 않는다. 기본 설정은 마지막 transformer/head만 학습하며 마지막 layer loss만 사용한다. `train_scope=matcher`면 전체 matcher와 모든 layer loss를 사용한다. MAGSAC/OpenCV는 gradient graph 밖에 있다.

## 분할과 누수 검사

`artifacts/splits_v1/{train,validation,buffer,test}.csv`를 고정했다. seed **20261113**, metadata SHA와 모든 manifest SHA는 `audit.json`에 있다. 식별자는 ZIP 내 원본 경로다.

- Tokyo(34bc), Taipei(36bc): block_x<=7 train(24,000), >=12 validation(9,000), 8..11 buffer(12,000, 학습/선택에서 제외). 각 city/block_x/block_y 촬영 그룹의 100개 샘플을 통째로 배정한다.
- Singapore(37bc), SF(38bc): 45,000개 전부 test. 시험 영상·pose 라벨은 학습, validation, 라벨 생성, checkpoint/하이퍼파라미터 선택에 사용하지 않는다. manifest 생성에 필요한 도시·식별자만 분류했다.
- train/validation 지도 footprint는 768px=192m 공간 간격이 있다. 경로·tile 교집합 0, 학습 도시 이미지의 SHA256 중복 0. UAV 이미지에 대해 dHash Hamming<=4 AND 16x16 grayscale MAE<3인 유사 후보도 0이었다. 원래 metadata는 영상 시계열 순서를 제공하지 않아 프레임 인접성을 직접 판정할 수 없다. 모든 동일 공간 그룹을 묶고 넓은 간격을 두었다. camera geometry 부재로 렌더의 시야 밖 원경까지 겹침이 없다고 증명하지는 못한다.
- validation/test 실행 표본은 seed로 해시 정렬하고 도시를 번갈아 선택하며 우선 서로 다른 공간 그룹에서 한 장씩 뽑는다. 선택 목록을 실행 전에 파일로 남긴다. test 표본을 재선택하지 않는다.

**LoMa 사전학습의 시험 도시 중복은 미확인**이다. 공식 train-dev README는 MegaDepth 외 MegaScenes, Mapillary Planet-scale, AerialMD, ScanNet++, BlendedMVS, Map-Free, Hypersim, TartanAir v2, Aria synthetic, CO3Dv2, MegaSynth, SpatialVID, FlyingThings3D, UnrealStereo4k, Virtual KITTI2 등을 열거한다. 광역/웹 기반 소스가 있어 Singapore/SF 도시·장면 중복을 배제할 수 없다. 공개 코드에서 전체 pretrained checkpoint의 정확한 scene/image manifest를 확보하지 못했으므로 '사전학습에도 unseen city'라는 주장은 하지 않는다. 이번 fine-tuning의 도시 분리만 검증했다.

## 실행

저장소 루트에서 실행한다. 이 세션에서 GPU 명령은 sandbox escalation으로 실행했다. 일반 서버 SSH 셸에서도 먼저 `nvidia-smi`와 `torch.cuda.is_available()`를 확인한다.

```bash
cd /home/gpu_02/trone-imatch-main
PY=/home/gpu_02/loma-week2-20261110/.venv-gpu/bin/python
B=finetune/bearing_loma
A=$B/artifacts

# 새 환경이면 별도 venv에 설치. 기존 pretrained 파일은 덮어쓰지 않는다.
# python3 -m venv .venv-bearing
# .venv-bearing/bin/pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
# .venv-bearing/bin/pip install -r finetune/bearing_loma/requirements.txt
# git clone --branch train-dev https://github.com/davnords/LoMa.git third_party/LoMa-train
# git -C third_party/LoMa-train checkout b865749154ff3047ab7fc9cf9912ae269aa5ef69

# 이미 생성된 artifacts/splits_v1은 그대로 재사용한다. 재현 생성 시 새 경로를 지정한다.
$PY -m finetune.bearing_loma.audit --out "$A/audit_new"
$PY -m finetune.bearing_loma.data --out "$A/splits_new"
$PY -m finetune.bearing_loma.labels --split "$A/splits_v1/train.csv" --out "$A/labels_new" --n 128 --device cuda
$PY -m finetune.bearing_loma.train --labels "$A/labels_gpu_pilot_v1" --splits "$A/splits_v1" --out "$A/pilot_new" --device cuda --smoke --validation-n 4
$PY -m finetune.bearing_loma.train --config "$B/configs/limited_run.json" --labels "$A/labels_gpu_128_v1" --splits "$A/splits_v1" --out "$A/train_new" --device cuda --validation-n 64

# 저장된 step에서 동일 설정·label index·validation-n으로 재개한다.
$PY -m finetune.bearing_loma.train --config "$B/configs/limited_run.json" --labels "$A/labels_gpu_128_v1" --splits "$A/splits_v1" --out "$A/train_resumed_new" --device cuda --validation-n 64 --resume "$A/train_gpu_128_v1/step000100.pt"

# checkpoint는 best.json의 validation 선택 경로를 지정한다.
CKPT=$($PY -c 'import json; print(json.load(open("finetune/bearing_loma/artifacts/train_gpu_128_v1/best.json"))["checkpoint"])')
$PY -m finetune.bearing_loma.evaluate --config "$B/configs/limited_run.json" --split "$A/splits_v1/test.csv" --checkpoint "$CKPT" --out "$A/test_new" --n 128 --device cuda
$PY -m finetune.bearing_loma.verify --config "$B/configs/limited_run.json" --checkpoint "$CKPT" --labels "$A/labels_gpu_128_v1" --out "$A/verification_new.json" --device cuda
```

전체 데이터 확대는 `labels --n 24000`으로 고정 train 목록만 사용하며, 승인쌍 수와 두 도시 편향·overlay를 먼저 확인한다. `configs/limited_run.json`을 새 이름으로 복사해 steps/eval_interval/accumulation/amp를 정하고 validation만으로 선택한다. 이번 test 결과를 보고 이를 선택하면 별도 독립 test가 필요하다. 전체 test 실행은 `evaluate --n 0`이다. 모든 out 디렉터리는 새 경로를 요구한다. step checkpoint는 덮어쓰지 않는다. resume는 동일 설정만 허용하고 optimizer/scaler/torch CPU·CUDA RNG를 복원한다. NaN/Inf, 잘못된 label index, provenance 불일치 시 `FAILED.txt`와 로그를 남기고 중단한다. 최초 optimizer step은 이름별 gradient norm과 최대 파라미터 변경량을 기록한다.

`--smoke`는 32쌍 미만 또는 한 도시만 승인된 작은 파일럿용이고 100 step까지만 허용한다. 보통 run은 최소 32 승인쌍과 두 도시를 요구한다. 이것은 충분한 통계적 학습량을 보증하는 기준이 아니다. AMP와 gradient accumulation은 config로 지원한다. 실제 주 비교는 FP32로 고정한다.

## iMatch 연동과 평가 규칙

```python
from imatch.matchers import get_matcher
base = get_matcher('loma-bearing-base', device='cuda')
ft = get_matcher('loma-bearing-ft', device='cuda',
                 checkpoint='.../validation-selected-step.pt',
                 config_path='finetune/bearing_loma/configs/limited_run.json')
# 기존 imatch.pipeline.localize(base 또는 ft, ...)에 그대로 전달한다.
```

`loma-bearing-ft`는 checkpoint가 없으면 실패한다. compact checkpoint는 전체 matcher state, base SHA256, optimizer/scaler, 설정·분할·라벨 provenance를 저장한다. 정확한 공개 base 전체 state를 strict load한 다음 matcher key 집합을 완전 일치 검사하고 complete state를 다시 strict load한다. detector/descriptor는 공개 base에서 복원한다. 이름 일부만 느슨하게 불러오지 않는다. 기존 `loma` 경로는 유지된다. `scripts/run.py`에서도 `LOMA_BEARING_CHECKPOINT`/`LOMA_BEARING_CONFIG` 환경변수로 새 matcher 이름을 사용할 수 있지만, 공식 비교는 실패 처리와 GPU timing을 갖춘 공통 evaluate.py를 사용한다.

두 모델 모두 동일 설정: UAV 256x256, map 512x512, vismatch와 같은 14 배수 bilinear resize(252/518), -0.5 pixel convention, 512 keypoints, threshold 0.1, 최대 8방향(0..315°, 45°간격), inlier>=15 조기 종료, 공통 `imatch.geometry.magsac`(3px, 2000 iterations, confidence .995), 동일 H→위치·heading. 입력 해상도는 축소하지 않았다. keypoint budget 512는 이번 제한 실험의 공통 설정이며 과거 vismatch 기본 2048 결과와 동일 실험이라고 부르지 않는다. 지도는 GT pose 중심 GPS crop이 아니라 고정 block의 4개 타일이며 x_norm/y_norm이 실제로 다양하다. 따라서 모든 GT가 지도 중앙인 평가가 아니다. 정답 coarse block이 주어지는 조건부 localization으로, 전 도시 retrieval 성능을 뜻하지 않는다.

GT는 최종 오차 계산에만 사용하며 후보/회전 선택에는 넣지 않는다. 기존 pipeline의 `good_*` 진단은 3D GT 품질 지표에서 제외한다. raw 실패는 유한 pose 미출력이고 error=Infinity, 성공=false로 전체 분모에 남긴다. raw 평균·중앙값은 Infinity를 포함하고 valid-only 수치는 별도 명명한다. heading 평균/중앙값은 유효 예측만 계산하되 전체 기준 유효율을 함께 보고한다. 기존 clipping±1/실패시 중앙 대체 오차와 기존 범위 초과 실패율을 `legacy_*` 열로 별도 보고한다. raw는 clipping/중앙 대체를 하지 않는다.

추론 시간은 같은 GPU/정밀도/batch=1, 모델별 2회 전체 pipeline warmup, 매 표본 전후 CUDA synchronize 후 `perf_counter`로 측정한다. 회전·특징 추출·matching·MAGSAC·pose를 포함하며 파일 I/O와 모델 로드는 제외한다. 추론 평가에서 feature cache는 사용하지 않는다. validation 중 frozen-feature cache를 쓰는 시간은 성능 표에 쓰지 않는다. 이번 공통 backend는 vismatch가 내부에서 계산하고 버리는 추가 RANSAC을 생략하므로 과거 wrapper 시간과도 직접 비교하지 않는다. 원시 CSV에 위치·heading·대응점/inlier·각도 수·시간·성공/실패가 모두 남는다.

## 전체 학습 확대 전 추가 분석

[후속 분석 보고서](artifacts/followup_v1/REPORT.md)에 도시별 exact McNemar·표본별 성공 전환, heading 악화 6장의 대응점/inlier/각도 시각화, 도시별 pseudo-label 승인·거절·공간/장면 다양성, 동일 예산의 자연/도시 균형 sampler 실험, 반복 속도 측정을 기록했다. 새 후보는 기존 학습 도시 validation 64장만으로 선택했으며 새 후보의 test 평가는 실행하지 않았다. 후속 최종 선택은 개별 run의 위치 우선 `best.json`과 구분되는 `artifacts/followup_v1/validation_selection.json`이다. 기존 시험 분석으로 라벨 임계값이나 추론 규칙을 변경하지 않았다.

후속 도구는 `followup/`에 있고 추가 plotting 의존성은 `followup/requirements.txt`에 있다. 새 경로에서 전체 분석을 재현하려면 다음을 사용한다(수 분 GPU 실행).

```bash
PY=/home/gpu_02/loma-week2-20261110/.venv-gpu/bin/python
F=/tmp/bearing-followup-new
mkdir "$F"
cp finetune/bearing_loma/artifacts/followup_v1/protocol.json "$F/protocol.json"
$PY -m finetune.bearing_loma.followup.analyze --out "$F"
$PY -m finetune.bearing_loma.train --config finetune/bearing_loma/configs/followup_natural.json --labels finetune/bearing_loma/artifacts/labels_gpu_128_v1 --splits finetune/bearing_loma/artifacts/splits_v1 --out "$F/train_natural" --device cuda --validation-n 64
$PY -m finetune.bearing_loma.train --config finetune/bearing_loma/configs/followup_city_balanced.json --labels finetune/bearing_loma/artifacts/labels_gpu_128_v1 --splits finetune/bearing_loma/artifacts/splits_v1 --out "$F/train_city_balanced" --device cuda --validation-n 64
$PY -m finetune.bearing_loma.followup.select_validation --out "$F"
$PY -m finetune.bearing_loma.followup.diagnose --out "$F"
$PY -m finetune.bearing_loma.followup.benchmark --out "$F"
$PY -m finetune.bearing_loma.followup.finalize --out "$F"
```

## 전체 train 24K 실행 (2026-11-13 시작)

사용자 승인으로 `artifacts/full_train_24k_v1`에서 전체 train 24,000장의 라벨 생성을 시작했다. 공개 LoMa-B 고정 teacher·기존 신뢰도/기하 기준을 유지하며, 승인 표본만 학습한다. 두 도시의 승인 개수와 고유 공간 그룹 검사 후 공개 LoMa-B에서 3 epochs, natural sampler, LR 1e-5, accumulation 4, FP32, 마지막 matcher block/head 학습으로 진행한다. backbone은 계속 동결한다. optimizer steps는 승인 표본 수로 계산한다.

고정 학습 도시 validation 256표본을 사용하며 전체 및 도시별 위치·heading guard를 적용한다. 시험 평가는 자동 실행하지 않는다. 설정은 `protocol.json`, 상태는 `status.json`, 라벨 진행률·현재 속도의 ETA는 `labels/progress.json`, 로그는 `labels.log`와 `train_attempt*.log`에 남는다. GPU 프로세스는 터미널 연결과 분리해 시작했다. 라벨은 append-only journal과 주기적인 index snapshot을 사용하고 재개 시 이미 커밋한 라벨의 hash를 확인한다. training 재개는 마지막 정상 checkpoint에서 새 attempt 디렉터리로 진행하여 이전 checkpoint와 로그를 보존한다.

```bash
# 중단된 경우에만, GPU 노출 셸에서 재개한다. 실행 중이면 lock이 중복 실행을 차단한다.
/home/gpu_02/loma-week2-20261110/.venv-gpu/bin/python -u -m finetune.bearing_loma.full --out finetune/bearing_loma/artifacts/full_train_24k_v1 --resume
```

기존 128장 라벨 생성의 143초를 단순 외삽하면 약 7.4시간이며, 전체 라벨 및 3-epoch 학습·validation 합계의 초기 예상은 8~11시간이다. 실제 승인율·GPU 상태에 따라 달라지며, 품질/다양성 gate가 실패하면 학습을 시작하지 않고 `FAILED.txt`에 원인을 기록한다. 45K test 전수 시간은 이 예상에 포함하지 않는다.
