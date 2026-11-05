# Phase9 — B128 data preparation and Transformer-only distillation

**이번 단계는 준비·CPU 검증만 수행했다. GPU 추론/Teacher target 생성/실제 학습/optimizer step/Git 작업은 실행하지 않았다.** 기존 Phase6·7·8 및 공식 가중치를 수정하지 않았다. GPU 실행 예시는 후속 단계용이다.

## 데이터 확보와 중요한 분할 보완

90K 원본의 `c4m_254k_96bc_b15_s100_v3d/metadata/metadata.csv`를 재확인했다. 도시별 v3d UAV는22,500개, 225개 scene×100개 변형이고 grid x/y는0~14다. 각 scene은 metadata의 block_x/block_y와 UAV 파일명의 grid를 대조했다. source scene은 비행 경로 ID가 아니다. 이 평가에 쓰이는 위성 base tile 경로는 도시당900개이며, UAV와 함께 총93,600개 source member를 검사했다. ZIP 전체를 풀거나 영상을 복사하지 않았다.

**Phase8의 cityd 테스트 초안은 채택하지 않았다.** 기존 팀 `samples_1000.csv`에는 Singapore cityc뿐 아니라 cityd의1,000개도 존재하며 각223개 scene을 포함한다. 원본 row·위치·theta를 metadata와 대조했다. 기존 Singapore900개는221개 scene이며, 이전 개발100개와82개 scene을 공유한다. 도시별 전체를 격리하여 파생 이미지가 새 학습/개발로 들어가지 않게 했다.

최종 준비 산출물은 **`data_v2/`**다. `data_v1/`과 최초 plan/CPU decode 로그는 초기 초안이며 실행에 사용하지 않는다. 현행 role guard가 이를 거부한다. cityb5쌍은 초기에 CPU shape/hash 확인만 했고 모델 score·정확도는 측정하지 않았다.

| 역할 | 원본 영역 | Scene 수 | UAV 쌍 수 | 사용 제한 |
| --- | --- | ---: | ---: | --- |
| train | citya x0~7 | 120 | 12,000 | 향후 Teacher target·Student 학습 |
| spatial_buffer | citya x8~9 | 30 | 3,000 | 학습·설정 탐색·평가 제외 |
| development | citya x10~14 | 75 | 7,500 | 새 설정·checkpoint 선택만 |
| test_locked | cityb 전체 | 225 | 22,500 | 잠긴 새 평가 후보, 이번 실행기에서 거부 |
| historical_quarantine | cityc·cityd 전체 | 450 | 45,000 | 기존 참고용; 학습·튜닝·target 생성 금지 |

각 CSV는 원본 global row, 원본 GT 문자열, UAV 경로, 위성4장 identity hash, scene/family ID를 보존한다. 새 식별자는 `bearing90k:v3d:row:<원본row>`이며 기존 k를 재부여하지 않았다. 실제 영상·가중치는 manifest에 포함하지 않는다. `dev_smoke.csv`와 `train_smoke.csv`는 성능/GT를 보지 않고 공간에 걸쳐5개 scene을 선택했고 `dev_pilot.csv`는100개 scene에서1개씩 선택했다.

### 공간 누수 검증 범위

- 현재 검사한 과거2,000개 참조 row가 새 train/development/test에 들어간 수는 **0**이다. 동일 city·grid의2D/3D·s1/s100 파생본은 같은 역할에 속해야 한다. 현재 loader는 검증한 v3d metadata만 허용한다.
- 기존 T1의 0.25m/px·center/scale 규칙과 JSON 위치로 지도 footprint를 유도했다. scene당 첫/마지막2개 JSON, 총1,800개에서 유도 center 차이 최대는 약3.69e−8도였다. train/development footprint는 겹치지 않았으며 경도 간격은 약0.000710도, 해당 위도에서 약64m다. 이는 T1 평면 footprint 검증이고 정확한3D visibility/비행 경로 검증은 아니다.
- 활성 train/development/test 사이에 공유 ZIP member가 없고 CRC32+uncompressed-size로 거른 동일 byte 후보도0개였다. CRC를 SHA256으로 간주하지 않았다. 후보가 있었다면 해당 member만 SHA256으로 추가 대조하고 분할 생성을 중단하도록 구현했다. 다른 JPEG 인코딩의 동일/유사 영상 검사는 완료하지 않았다.
- cityb의 sampled 위치 범위는 train/development와 멀리 떨어져 있고, 검사한 과거 manifest에는 cityb row가 없다. **그러나 전체 과거 사용 이력·공식 pretrained 학습 데이터·유사 이미지·실제 flight 단위 독립성까지 인증한 것은 아니다.** sampled time은 날짜 수준이고 frame timestamp/route ID가 없다.

따라서 **새 실험의 원본·공간 그룹과 분리한 테스트 후보는 준비했지만, 독립적인 Singapore 테스트는 확보하지 못했다.** cityb 결과를 Singapore 향상의 확증으로 사용할 수 없다. Singapore 일반화 주장을 위해서는 기존 grid 밖의 새 지역/flight 자료가 필요하다. cityb를 사용할 때에도 near-duplicate/이력 감사와 프로토콜 동결을 마친 후 한 번 평가하며 결과를 보고 재튜닝하지 않는다.

## 이미지·좌표 준비

`dataset.py`는 필요한5개 JPEG만 ZIP에서 읽는다. 위성은 원래 순서 `[[p1,p2],[p3,p4]]`로512² 블록을 구성하고 UAV256²와 함께 기존 Method B의 JPEG quality97 roundtrip을 메모리에서 재현한다. 두 모델과 모든 설정이 동일 RGB hash를 사용한다. 이후 기존 wrapper의14배수 round resize로252²/518², 좌표는 원본256/512로 복원 후 −0.5를 적용한다. MAGSAC은 원본 지도512 좌표의3px다. scale1·angles[0]·batch1이며 GT heading을 추론에 넣지 않는다. 정답 블록을 제공하는 기존 T1 조건이고 실제 블록 검색 성능은 측정하지 않는다.

새 development5쌍은 CPU에서 두 번 decode하여 크기·RGB hash·row/GT 대응이 일치함을 확인했다. 원본 이미지를 출력 디렉터리에 쓰지 않았다. [CPU 데이터 검사](data_cpu_validation_final.json), [분할 seal](data_v2/seal.json), [scene inventory](data_v2/scene_inventory.csv).

## B128 threshold/keypoint 실험 준비

`run_settings.py`는 기본적으로 **plan만 출력**한다. 실제 CUDA 실행은 `--execute-smoke` 또는 `--execute-development`가 있어야 한다. 잠긴 test와 historical/buffer는 사용할 수 없고 smoke는5개, development는100개로 제한한다. 전체 평가/학습 실행기는 제공하지 않는다.

| 조건 | Keypoints | Filter threshold | 새 정확도·시간·VRAM |
| --- | ---: | ---: | --- |
| baseline | 2048 | 0.1 | 미측정 |
| threshold_low | 2048 | 0.05 | 미측정 |
| threshold_high | 2048 | 0.2 | 미측정 |
| keypoints_low | 1024 | 0.1 | 미측정 |
| keypoints_high | 3072 | 0.1 | 미측정 |

이 범위는 사전 실험 후보이며 최적값이 아니다. `--condition custom --filter-threshold <값>` 또는 `--num-keypoints <값>`도 제공한다. baseline 대비 두 변수가 동시에 달라지면 거부한다. Full은 동일 데이터의 reference baseline으로만 준비했다. Full E3/E4 결과를 B128에 전이하지 않는다. 공식 checkpoint hash·strict load·실제 dtype audit는 기존 Backend를 재사용한다.

조건별 새 디렉터리에 log, CSV, JSONL 및 metadata를 저장한다. 측정은 warm-up10회 이상·CUDA synchronize·5 latency repeats, 초기화/채점/JSON 저장 제외다. ZIP I/O·decode·JPEG roundtrip 포함 E2E와 decoded RGB-to-pose를 분리한다. Mean/Median/P95/FPS, allocated/reserved peak, match/inlier 수·비율, 공간4×4 occupancy·hull coverage·중복률, H matrix·rank·condition number·양방향 잔차, 위치 오차를 기록한다. H 진단값으로 몰래 pose rejection 규칙을 바꾸지 않았다. 기존 내부 MAGSAC도 유지해 설정 이외 효과를 섞지 않았다.

새 설정값이나 정확도 향상은 아직 결정하지 않았다. 원래 B128과 Full의 새 데이터 baseline부터 다시 측정해야 한다. 73.78/67.33/66.00%는 과거 Singapore 참고값이다.

## Transformer-only 학습 adapter

`adapter.py`는 기존 모듈을 호출하는 인터페이스이며 새 parameter·layer를 추가하지 않는다. **Transformer 블록만 학습 대상**이다. Phase8에서 가능한 범위로 계산했던11.88M 전체 Matcher 학습과 구분한다.

| 모듈 | 정책 |
| --- | --- |
| DaD·DeDoDe-B | parameter freeze, eval/BN buffer 고정 |
| input_proj·posenc·assignment heads | 모두 freeze |
| Transformer9블록 | **11,255,040개**만 requires_grad |
| Student 전체 | **31,784,303개 유지** |
| Full Teacher | 전체 freeze·offline eval |

학습 wrapper의 inference_mode를 우회하여 projection→posenc→Transformer→동결 final head를 직접 호출한다. 동결 head 연산을 통한 gradient는 Transformer로 전달된다. 추출된 inference tensor는 inference_mode 밖에서 clone하여 일반 tensor로 바꾼다. 입력 RGB와 공유 keypoint만 feature 경로에 사용하고, GT 위치/heading 인자는 없다. 학습 중에도 frozen module은 eval 상태다. 향후 저장은 `adapter.model.state_dict()`로 원래 key를 유지해야 하며 adapter의 `model.` prefix를 포함한 checkpoint를 공식 모델에 바로 로드하면 안 된다. 실제 학습/저장은 이번에 하지 않았다.

### CPU에서 실제로 확인한 것

공식 Full/B128 가중치를 strict load하여 missing/unexpected0을 확인했다. **합성16개 keypoint/descriptor**로 adapter의 eval score가 원래 forward와 bitwise 동일함을 확인했다. backward1회에서 Transformer198개 parameter tensor만 finite gradient를 받았고, Teacher 및 나머지 모듈에는 gradient가 없었다. Student의 parameter·buffer는 모두 bitwise 불변이며 optimizer는 만들지 않았다.

이것은 autograd 연결 검사이며 실제 UAV 학습이나 성능 검증이 아니다. 공유 추출 함수의 동일 좌표·순서 제공은 CPU stub 테스트로 확인했다. 실제 DaD/Descriptor의 UAV CUDA 추출과2048-point backward/VRAM은 아직 검증하지 않았다. [공식 가중치 CPU 검사](gradient_validation_final/gradient_cpu.json).

## Teacher targets와 unmatched/dustbin

1. Full의 동결 DaD 한 개로 keypoints를 검출하고 **동일 좌표/순서**를 Full DeDoDe-G256과 Student DeDoDe-B128에 전달한다. keypoint·이미지·checkpoint·전처리·code hash를 저장한다. 각 Descriptor를 따로 검출해 점 순서가 달라지는 경로는 쓰지 않는다.
2. 두 모델의 최종 similarity/추론 score는 동일한 `1×N×M`이다. Descriptor 차원 차이는 각 모델의 원래 projection으로 처리되며 score KD에 추가 projection은 필요 없다. inference score는 row-softmax와 column-softmax의 곱이고 row-normalized probability가 아니다.
3. 원래 train 모드 assignment는 `(N+1)×(M+1)`의 log score와 raw matchability logits를 사용한다. 이를 추론 score나 완성된 categorical dustbin 분포로 취급하지 않는다. 이번 adapter는 head를 eval로 고정해 NxM similarity를 사용한다.
4. `targets.py`는 mutual+confidence 기본0.1, MAGSAC3px, 최소8 symmetric inliers, inlier ratio≥0.2, UAV/지도 hull≥2%, reverse residual≤3px를 초기 품질 필터로 둔다. 값은 개발에서 검증할 **초기안**이며 final900개에서 고른 값이 아니다. 탈락은 무시하고 강제 positive로 쓰지 않는다.
5. RANSAC은 스스로 추정한 H에 대한 일관성 검사다. 반복 건물의 일관된 잘못된 H까지 제거하는 증거가 아니므로, **train 위치 정답을 Teacher 추론 이후에만** 사용해 raw 중심 오차<10m 품질 gate를 추가했다. clip/중앙 대체를 쓰지 않는다. GT는 네트워크 입력이나 실제 추론 조건이 아니며 heading gate는 적용하지 않았다. 이 gate도 정확한 픽셀 대응점 정답을 만들지는 않는다.
6. trusted endpoint만 query mask와 confidence weight를 받고 나머지는 **unknown(−1)**이다. threshold 탈락·RANSAC outlier·대응점 부재를 true-unmatched negative로 바꾸지 않는다. 실제 unmatched GT가 없어 BCE/dustbin supervision은 기본 사용하지 않는다. Teacher matchability는 inference에서 사용하지 않아 그 값만으로 unmatched를 만들지 않는다.

`export_teacher_targets.py`는 기본 plan이며, 향후 explicit `--execute`도 train5쌍 export까지만 허용한다. accepted target의 shared keypoints·Student frozen descriptors·Teacher FP32 similarity·mask/pseudo pairs·unknown masks·provenance를 저장하고 실패 이유도 보존한다. 실제 Teacher target는 **0개 생성**했다. dense score는16MiB/pair이므로 대규모 전량 저장 전에 shard/streaming 비용을 따로 판단해야 한다. Teacher는 배포에 포함하지 않는다.

## 목적함수와 안정성

`losses.py`는 다음을 구현한다.

`L = λ_KD × T²/2 × (weighted row-KL + weighted column-KL) + λ_pos × pseudo-positive bidirectional NLL`

KL은 `softmax(Teacher similarity/T)`와 `log_softmax(Student similarity/T)`를 각 방향에서 비교한다. Teacher는 detach하고 softmax/loss는 FP32로 계산한다. 초기 T=1, λ_KD=1, λ_pos=0.1이며 새 development에서만 선택한다. dual-softmax 곱을 그대로 KL에 넣지 않는다. confidence/geometry/오프라인 중심 gate를 통과한 query만 loss에 기여한다. trusted query 안의 다른 후보는 soft competing negative이며 exact negative GT가 아니다.

mask가 비면 differentiable zero와 skip_batch를 반환한다. 향후 trainer는 그 batch에서 optimizer step도 건너뛰어야 한다. frozen module·Teacher gradient 차단, finite 검사, inference tensor clone을 구현했다. 향후 GPU smoke에는 AMP overflow/gradient norm/clipping, frozen buffer hash, 학습 후 원래 eval 경로로 strict reload하는 검사가 추가로 필요하다. optimizer·trainer loop는 이번에 만들거나 실행하지 않았다.

**가능한 학습은 filtered pseudo-label/weak-location-supervised distillation이다.** 정확한 correspondence GT로 fully supervised 학습했다고 부르면 안 된다. Teacher confidence bias, RANSAC self-confirmation, 중심이 맞아도 잘못된 점 대응, 쉬운 쌍만 남는 선택 편향, Student-only 장점 손실이 남는다. target coverage/acceptance ratio·공간 분포를 보고하고 수작업 대응점 subset으로 품질을 확인한 후에만 학습을 시작하는 것이 좋다.

## 자원 예상과 평가 규칙

Transformer11.255M의 FP32 weight+gradient+Adam m/v 저장량은 **171.74MiB**다. 전체 Student weight와 Transformer gradient/Adam 상태 합계 하한은 **250.05MiB**다. activation·attention backward·feature extraction·workspace·CUDA context는 제외한 계산이며 VRAM 실측값이 아니다. N2048 dense FP32 score 한 장은16MiB, Full FP32 master parameter만 약1.27GiB다.

초기 예약 계획은 batch1 Student pilot16GiB, Teacher 별도 생성8GiB 수준이다. 필요량/상한을 보장하지 않는다. 5-pair GPU smoke와100 step peak/step-time을 먼저 재고 확정해야 한다. 12,000쌍 Teacher1pass에 과거257.13ms를 곱한 값은 약51.4분이지만, 새 자료·target export·I/O 시간은 미측정이므로 실제 소요 시간 예측으로 확정하지 않는다. 학습 소요 시간도 아직 알 수 없다. 전체12,000쌍 score만 약187.5GiB이므로 처음부터 전량 저장하지 않는다.

독립 평가에서는 동일 dataset·정밀도·전처리의 Full/B128 baseline을 다시 측정한다. 성공은 기존 오차<10m이며 반복5회는 latency 전용이다. `analyze_settings.py`는 고유 sample paired bootstrap10,000회, scene cluster CI, 인접 scene 의존성에 대한3×3 grid block sensitivity CI와 block paired sign-flip Monte Carlo p, McNemar exact 및 Holm 보정을 준비했다. McNemar는 독립 discordant pair 가정이 있어 공간 상관 결과와 함께 해석해야 한다. block 분석도 완전한 flight 독립성 증명이 아니다.

**Full 대비1%p 이내 주장은 새 Full 대비 Student 성공률 차이의95% CI 하한≥−1%p를 sample·scene·spatial 분석에서 모두 만족할 때만 검토한다.** 점추정치나 McNemar 비유의성만으로 동등성을 주장하지 않는다. 기존 B128 대비 개선도 같은 새 데이터에서 paired CI와 검정으로 판단한다. size는31.78M 유지, 추론 latency/FPS/VRAM은 실제 새 weights로 측정한다. 구조가 같아도 match 수 변화로 MAGSAC 시간이 달라질 수 있다. RTX A6000 결과를 탑재 하드웨어 성능으로 일반화하지 않는다.

## 가장 비용 효율적인 후속 순서

1. 새 분할의 유사 이미지/원본 생성 경로/과거 이력을 감사하고 test를 잠근다. Singapore 목표의 독립 검증에는 별도 지역 자료를 확보한다. test sampling·선택 규칙·정확도/속도 목표는 평가 전에 고정한다.
2. 새 development5쌍에서 pretrained B128/Full smoke 후, 같은100쌍의 B128 threshold 조건부터 검사한다. 그 다음 keypoint 조건을 한 변수씩 비교한다. 학습 없이 회복되는지 먼저 확인한다.
3. train5쌍의 공유 keypoints/Teacher target을 실제 CUDA로 생성하고 수동 점검한다. Teacher 채택률과 실패 이유가 적절하지 않으면 학습하지 않는다.
4. 별도 승인된 후속 단계에서 Transformer-only GPU backward smoke와200~1,000-step pilot, development만을 이용한 loss 설정·checkpoint 선택을 수행한다. 원래 pretrained 파일은 별도로 보존한다.
5. 모델·설정을 동결한 뒤 잠긴 test에서 Full·B128·Student를 같은 샘플로 한 번 비교한다. 다음 단계용 최종 평가 실행기는 아직 열지 않았다. 결과를 보고 다시 튜닝하지 않는다.

## 명령어 — 이번 실행과 후속 GPU를 구분

```bash
cd @RESEARCH_ROOT@
P=@PYTHON@

# CPU plan 확인. 실제로 수행했으며 GPU를 사용하지 않는다.
CUDA_VISIBLE_DEVICES='' "$P" -B phase9/run_settings.py \
  --manifest phase9/data_v2/dev_smoke.csv --condition baseline
CUDA_VISIBLE_DEVICES='' "$P" -B phase9/export_teacher_targets.py \
  --manifest phase9/data_v2/train_smoke.csv
CUDA_VISIBLE_DEVICES='' "$P" -B phase9/test_phase9.py

# 아래 GPU 예시는 아직 실행하지 않았다. 새 출력 경로만 사용한다.
# "$P" -B phase9/run_settings.py --manifest phase9/data_v2/dev_smoke.csv \
#   --model b128 --condition baseline --dtype fp32 --gpu 0 --out phase9/runs/smoke_b128 --execute-smoke
# "$P" -B phase9/run_settings.py --manifest phase9/data_v2/dev_pilot.csv \
#   --condition threshold_low --dtype fp32 --gpu 0 --out phase9/runs/dev_threshold_low --execute-development
# "$P" -B phase9/export_teacher_targets.py --manifest phase9/data_v2/train_smoke.csv \
#   --gpu 0 --out phase9/targets/train_smoke_v1 --execute

# 향후 생성된 CSV 분석 예시(아직 결과 없음).
# "$P" -B phase9/analyze_settings.py --baseline phase9/runs/dev_baseline \
#   --candidate phase9/runs/dev_threshold_low --out phase9/analysis/dev_threshold
```

CPU 감사 재실행은 `prepare_data.py --out <새경로>`, `validate_data_cpu.py --folder <분할경로> --out <새json>`, `check_cpu_gradient.py --out <새경로>`, `verify_preservation.py --out <새json>`를 사용한다. 모든 출력은 기존 경로 덮어쓰기를 거부한다. 패키지 설치·서버 설정 변경·다른 GPU 프로세스 종료는 하지 않았다.

주요 파일: [adapter.py](adapter.py), [losses.py](losses.py), [targets.py](targets.py), [run_settings.py](run_settings.py), [export_teacher_targets.py](export_teacher_targets.py), [분할](data_v2/seal.json), [CPU gradient](gradient_validation_final/gradient_cpu.json), [보존 검사](preservation.json).

공식 구조는 [LoMa 소스](https://github.com/davnords/LoMa/blob/main/src/loma/loma.py)를 확인했고 실행 대상은 hash로 고정된 설치 소스다. inference tensor를 autograd에 재사용하는 제약은 [PyTorch inference mode 문서](https://docs.pytorch.org/docs/2.8/generated/torch.autograd.grad_mode.inference_mode.html)를 참고했다. 새로운 학습 성능이나 향상 수치는 아직 없다.

검증 완료: CPU unit20개 통과, 공식 checkpoint CPU gradient 검사, 새 development5쌍 decode/hash 검사, CLI plan 확인을 완료했다. 보존 검증 수치는 preservation.json에 기록한다. 신규 의존성 없이 기존 torch/torchvision·numpy·scipy·OpenCV·vismatch 환경을 재사용했다. [기계 판독 계획](RESEARCH_PLAN.json), [CPU 테스트 로그](cpu_tests_final.log).
