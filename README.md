# Lightweight LoMa for UAV Visual Localization

김재홍의 **LoMa 경량화·정확도 회복 연구 Phase6–12**를 보관하는 개인 Private 연구 아카이브다. Phase13 이후 학습, 세 모델 비교, Bearing-UAV 재학습은 포함하지 않는다. 데이터·모델 가중치·환경·팀 Git 이력을 배포하지 않는다.

연구 코드는 UAV 영상과 위성 지도 블록 사이의 매칭을 이용해 위치를 추정한다. 목표는 Full LoMa보다 작은 구조와 빠른 단일 Heading 추론을 확보하면서 위치 정확도 하락을 줄이는 것이다. **B128의 구조·속도 이점은 측정했지만 정확도 회복은 입증하지 못했다.**

## Bearing-UAV와 LoMa의 관계

[Bearing-UAV](https://github.com/liukejia121/bearinguav)는 위치·방향 회귀 프레임워크이자 이 연구의 [UAV–Satellite 데이터 출처](https://huggingface.co/datasets/HaoyZhou/bearinguav)다. [LoMa](https://github.com/davnords/LoMa)는 대응점 매칭 모델이며, 이 연구에서는 LoMa 대응점→MAGSAC++→Homography→UAV 중심 위치·예측 Heading의 파이프라인을 사용한다. 이 범위에는 Bearing-UAV 모델과의 세 모델 성능 순위 비교가 없다.

**입력은 UAV 한 장과 정답 위치를 포함한 동일 지도 블록(Oracle T1)**이다. GT 수치 위치·GT Heading을 추론 입력으로 주지 않는다. `[0]` 한 방향, scale1, MAGSAC3px, 기본 keypoints2048을 사용한다. 지도 탐색기나 실제 항법의 end-to-end 정확도는 측정하지 않았다.

## 구조와 크기

| 구성 | Full LoMa-B | LoMa-B128 |
|---|---:|---:|
| 전체 parameters |341,523,567|31,784,303|
| Detector |DaD, 6,494,021 params|동일|
| Descriptor |DeDoDe-G + DINOv2, 323,180,001 params|128차원 DeDoDe-B, 13,407,713 params|
| Matcher |11,849,545 params|11,882,569 params|
| 공식 checkpoint |757.888MB|127.498MB|

B128은 parameter 약**90.69%**, checkpoint bytes 약**83.18%** 감소다. B128은 DINOv2를 제거하지만 두 모델 모두 embed256·9층 Matching Transformer를 사용한다. AMP만으로 parameter 수나 원본 weight 파일 크기가 줄어드는 것은 아니다. MB=10⁶bytes, VRAM MiB=2²⁰bytes다.

## Phase6–12 요약

| Phase | 수행 내용 | 결과/제한 |
|---|---|---|
|6|공식 weight strict load, 실제 FP32/BF16/FP16 경로 감사, smoke와 개발100개×5, fastpath|B128 가속과 정확도 손실 확인. 최종900개는 Phase7에서 실행|
|7|Singapore900개 최종5조건, 짝지은 통계, 별도 개발 Feature Cache|B128 정확도 손실 유의. 캐시 causal hit15%, 예측 parity 확인|
|8|Full/B128 실패 분해, detector/descriptor/matcher 및 데이터 독립성 분석|Full만 성공110개. 최종 평가 패턴은 탐색적 분석용|
|9|공간 분할 manifest, 변수별 threshold/keypoint 실행기, Matching-only adapter·loss와 CPU gradient 검증|실제 학습 전 설계. cityb 잠금|
|10|citya GPU 설정 실험·Teacher target 생성·Transformer-only Pilot|4쌍·20steps. +3%p지만 통계적 개선 미입증|
|11|Threshold × Pilot 2×2 분리, Teacher 감사·수작업 검수 준비|38/41/41/39%. 실제 correspondence precision 미측정|
|12|검수 UI·품질/Mask 분석기, NLL/KL 손실 설계·합성 CPU 검사|279개 고유 후보, 실제 사람 레이블0. 추가 학습 미실행|

상세 기록: [Phase6](PHASE6_REPORT.md), [Phase7](phase7/REPORT.md), [Phase8](phase8/README.md), [Phase9](phase9/README.md), [Phase10](phase10/README.md), [Phase11](phase11/README.md), [Phase12](phase12/README.md). 과거 문서의 `Git 작업 금지`·단계별 `미실행` 문장은 당시 연구 시점의 기록이다. 이 아카이브의 신규 로컬 Git 초기화 허용과 구분한다.

## Singapore: 고정900개 결과

`k=0..99` 개발, **`k=100..999` 평가900개**, 조건당 latency5회=4,500행이다. 반복을 독립 정확도 표본으로 세지 않는다. 정답 포함 지도 블록, 성공 기준 **위치 오차 <10m**. 원래 평가의 좌표[-1,1] clipping과 no-pose→블록 중심 fallback을 유지했다. 따라서 no-pose가 우연히 성공으로 집계될 수 있으며, 이를 유효 Homography 성공과 구분한다.

| Model / precision | Weight MB | 평균 / Median / P95 ms | FPS | Peak allocated MiB | Success <10m |
|---|---:|---|---:|---:|---:|
|Full FP32|757.888|257.133 /256.248 /259.921|3.889|3447.1|664/900 **73.78%**|
|Full BF16 AMP|757.888|187.946 /187.019 /190.506|5.321|3381.3|658/900 **73.11%**|
|Full FP16 AMP|757.888|180.625 /179.647 /183.067|5.536|3381.3|655/900 **72.78%**|
|B128 FP32|127.498|139.686 /138.658 /142.057|7.159|1282.7|606/900 **67.33%**|
|B128 FP16 AMP|127.498|115.194 /114.173 /117.768|8.681|1216.9|594/900 **66.00%**|

출처: [원본 CSV](phase7/final_analysis/comparison.csv). Full FP32 대비 B128 FP32는1.841배, B128 FP16은2.232배 빠르지만 성공률 차이는 각각−6.44%p, −7.78%p다. 아래는 고정 표본의 paired bootstrap95% CI이며 map-cluster 감도 분석도 별도로 보존했다.

| Full FP32 대비 | 성공률 차이 %p | paired95% CI %p | McNemar exact p |
|---|---:|---|---:|
|Full FP16|−1.00|[−2.56, 0.56]|0.2529|
|B128 FP32|−6.44|[−9.22, −3.67]|6.06e−6|
|B128 FP16|−7.78|[−10.44, −5.11]|5.78e−9|

비유의성은 동등성 증거가 아니다. 사전 비열등성 기준인 CI 하한≥−1%p와 크기·속도 목표를 모두 만족한 B128은 없다. 정확도 우선 기준점은 Full FP32로 유지했다. 최종 결과를 보고 설정을 다시 튜닝하지 않았다. Singapore는 이미 이전 연구에서 사용한 자료이므로 새 미노출 holdout이라고 주장하지 않는다. 재구성 영상은 과거 원래 harness export와 픽셀 동일성이 인증되지 않았다.

## Feature Cache: 별도 Singapore 개발100개

동일 Full 모델 정밀도 안에서 uncached/cold/online LRU를 비교했다. 최초 관측 후에만 캐시하며 GT/미래 프레임으로 prefill하지 않는다. 각 반복 전 warm-up 캐시는 비운다.

| 정밀도 | Uncached 평균 ms | Cold 평균 ms | Online 평균 ms | causal hit | Online 추가 payload |
|---|---:|---:|---:|---:|---:|
|BF16|188.337|189.390|177.960|15/100,15%|129MiB|
|FP16|181.097|181.971|171.216|15/100,15%|129MiB|

cache/reference 대응점·inlier·예측 좌표 parity를 확인했다. 이 입력 순서에서 online 평균 가속은 약1.058배이고 cold에는 작은 비용이 있다. 이 T1 데이터의 지도 재사용률을 실제 항법 캐시 적중률로 일반화하지 않는다. [캐시 CSV](phase7/cache_development_analysis/cache_comparison.csv), [parity](phase7/cache_development_analysis/parity.json).

## citya: 정확도 회복 탐색

Singapore와 **다른 데이터·분할**이다. citya 학습 x0..7 /buffer x8..9 제외 /개발 x10..14. Phase10에서 초기100행 중25중복을 확인해 **고유100개/75scene**으로 보완한 `phase10/data_unique100/dev_100.csv`와 `runs_unique100`만 최종 개발 표에 사용했다. 초기 결과도 오류 감사 목적으로 보존했다. cityb는 잠긴 테스트이며 본 범위의 모델 입력에 사용하지 않았다.

| citya 개발 조건 | Success <10m | 평균 latency ms |
|---|---:|---:|
|Full FP32|42%|255.69|
|공식 B128, t0.10|38%|137.21|
|공식 B128, t0.15|41%|137.73|
|Pilot B128, t0.10|41%|138.10|
|Pilot B128, t0.15|39%|137.70|

Pilot은 **4개 학습쌍·20 optimizer steps**, 전체31,784,303 중Transformer **11,255,040 parameters만** 갱신했다. Detector/Descriptor 등은 동결했고 Teacher는 오프라인 target 생성에만 사용했다. baseline 대비+3%p, paired CI[−4,10]%p, McNemar p=0.5811로 개선을 입증하지 못했다. Full 대비 하락1%p 이내도 불확실성을 포함하면 입증하지 못했다. Threshold와 증류 효과의 방향이 다르며 같은 개발 자료에서 선택한 효과는 확증 결과가 아니다.

Teacher의 최종 pseudo-positive464개는 자동 기하/훈련 중심 GT gate로 선별된 후보이며 pixel GT가 아니다. Phase12는 기존80+추가221(22중복)의 **279개 고유 검수 후보**를 준비했다. 사람 검수0건이므로 Teacher Precision·오답률은 공란이다. NLL-only/KL-only/NLL+KL은 **설계·CPU 합성 검사만** 존재하며 학습 실행은 꺼져 있다.

## 환경·측정 범위

- NVIDIA RTX A6000 48GB, batch1, Python3.11.3, PyTorch2.8.0+cu126, torchvision0.23.0+cu126, OpenCV4.12.0.88, VisMatch1.4.0.
- CUDA PyTorch runtime12.6, 당시 Toolkit12.2.128, driver580.178.04. 드라이버 지원 표시를 설치 Toolkit과 혼동하지 않는다.
- FP32에서는 내부 AMP·TF32 해제. BF16/FP16은 내부 autocast와 descriptor dtype까지 맞춘 FP32 master-weight AMP다. 실제 Conv/Linear dtype을 별도 pass로 검사했다.
- `compute_e2e_ms`: decoded RGB→전처리/전송/추론/기하/pose. `disk_e2e_ms`: 파일/ZIP 읽기·decode까지 포함. 모델 로딩·warm-up10회·채점·저장은 제외한다. CUDA 동기화 사용. profiling은 별도 pass다.
- 14배수 nearest-round resize와 좌표 복원을 유지했다. 실제 wrapper는 UAV256→252, 지도512→518이다. 보존한 구형 분석 문서의 지도504px 설명은 잘못됐으며 이 README에서 정정한다. 영상 복구도구가 모델 resize 규칙을 바꾸지는 않는다.
- A6000 속도를 드론 탑재 하드웨어 성능으로 일반화하지 않는다.

## 실행·재현

이 저장소는 **보관 payload**와 **무시되는 실행 workspace**를 분리한다. 원본 코드/설정의 절대 경로는 `@RESEARCH_ROOT@`, `@DATASET_ZIP@` 같은 토큰으로 치환했다. 과거 hash는 원본 bytes를 뜻하고 Export bytes 해시는 별도 manifest에 있다. 역사적 문서를 직접 복사해 실행하기보다 아래 이식 도구를 사용한다.

```bash
# 이미 준비한 Python을 사용한다. 이 작업에서 패키지 설치나 GPU 실행은 하지 않았다.
python -B tools/prepare_workspace.py --work .reproduce/work
python -B tools/run_cpu_checks.py --work .reproduce/work --out .reproduce/checks
python -B tools/reanalyze_results.py --work .reproduce/work --out .reproduce/reanalysis
```

오프라인 분석·단위검사는 데이터/weights/팀 소스 없이 실행된다. 기존 분석기의 model-runtime 해시 기록 callback만 archive-code 해시로 바인딩하며 **수치 계산은 그대로** 사용한다. 과거 GPU runtime을 새로 인증했다고 주장하지 않는다. 재계산 결과와 저장된 표를 비교한다. 정확한 검증 결과는 [audit](audit/README.md)에 있다.

GPU 재실행에는 **별도로 권한 있는 팀 `imatch` 소스**, 공식 VisMatch/LoMa, 공식 weights와 원본 ZIP이 필요하다. 팀 코드는 라이선스/개인 재배포 권한이 확인되지 않아 포함하지 않았다. 전체 독립 GPU 재현 가능이라고 주장하지 않는다. 새 runtime freeze는 새 실행 전용이며 과거 측정의 provenance를 덮어씌우지 않는다. [자세한 준비·실행 명령](docs/REPRODUCING.md).

검수 UI는 [HTML](phase12/annotations/review.html)·JS·manifest를 포함하지만 저작권 확인이 없는 원본/크롭 이미지는 제외했다. 권한 있는 ZIP에서8개 원본 검수 영상을 **로컬에서** 복원할 수 있으며 원본 SHA와 비교한다. 실제 사람 판정은 자동 생성하지 않는다.

## 보관 범위와 권리

- 포함: 공통 Runner/초기화/추론/통계 코드, Phase7 FeatureLRU, Phase9 adapter/targets/loss, Phase10 Pilot 코드·결과, Phase11 감사, Phase12 검수·loss 설계·검사, manifest·CSV·JSON·핵심 로그.
- 제외: 모든 데이터/검수 이미지, ZIP, 공식·Pilot weights, teacher/feature tensor cache, Python 환경, `.git`·인증정보·서버 설정, Phase13 이후 전체. [파일별 제외 목록](audit/excluded_files.csv).
- 사용자는 **2026-11-05 파생 manifest·GT·matching 좌표의 개인 Private 보관 권한을 확인**했다. 공개/재라이선스 허가가 아니다. LoMa/VisMatch 파생 연동의 [라이선스 고지](THIRD_PARTY_NOTICES.md)를 유지한다.
- 원본과 팀 저장소는 읽기 전용으로 다뤘다. [원본→Export 해시](provenance/source_files.csv), [외부 메타데이터 해시](provenance/external_metadata.csv), [업로드 검사](audit/README.md)로 변경 여부와 범위를 구분한다.

## 한계와 다음 연구

현재 성과는 B128 크기·속도 절감의 정량화다. 정확도 손실 회복, Teacher precision, 신규 독립 지역 일반화, GT-free 지도 선택, 탑재 장치 처리량은 입증하지 못했다. 다음 순서는 실제 독립 검수와 target 품질 감사→새 scene/공간 분리 QC→동일 초기값의 통제된 작은 loss ablation→설정 동결 후 독립 평가다. Phase12 실행 비활성 gate는 이 아카이브 준비로 해제되지 않는다.

개인 원격 주소는 지정하지 않았고 push/PR은 수행하지 않았다. 이 저장소를 공개로 전환하거나 외부에 공유하기 전에는 데이터·팀 코드·각 모델의 권한을 다시 확인해야 한다.


## Bearing-UAV LoMa-B fine-tuning

Full-data fine-tuning code, validation-selected results, and reproducibility: [bearing_uav_finetune](bearing_uav_finetune/README.md).
