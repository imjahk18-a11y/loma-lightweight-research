"""Render Phase8 research report from CPU-only audits and existing measurements."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'phase8'


def rows(path):
    with path.open() as f:return list(csv.DictReader(f))


def main():
    groups=rows(P/'existing_analysis_v2/group_summary.csv')
    def g(student,category,side):
        return next(r for r in groups if r['student']==student and r['category']==category and r['side']==side)
    data=json.loads((P/'data_audit/data_audit.json').read_text())
    model=json.loads((P/'model_audit_v2/checkpoint_inventory.json').read_text())
    profile=rows(P/'existing_analysis_v2/existing_stage_profile.csv')
    def time(c,s):return float(next(r for r in profile if r['condition']==c and r['stage']==s)['mean_profiled_wall_ms'])
    conditions=['D_b128_fp32','E_b128_fp16']
    category_table='| Student | 둘 다 성공 | Full만 성공 | 둘 다 실패 | B128만 성공 |\n| --- | ---: | ---: | ---: | ---: |\n'
    for c in conditions:
        category_table+='| '+c+' | '+' | '.join(g(c,cat,'student')['n'] for cat in ['both_success','full_only','both_fail','student_only'])+' |\n'
    metrics='| 조건 | Match 평균 / 중앙값 | Inlier 평균 / 중앙값 | Inlier 비율 평균 | 위치 오차 평균 / 중앙값 m | 유효 pose 없음 |\n| --- | ---: | ---: | ---: | ---: | ---: |\n'
    for label,c,side in [('Full FP32','D_b128_fp32','full'),('B128 FP32','D_b128_fp32','student'),('B128 FP16','E_b128_fp16','student')]:
        r=g(c,'all',side)
        metrics+=f"| {label} | {float(r['n_match_mean']):.2f} / {float(r['n_match_median']):.1f} | {float(r['n_inl_mean']):.2f} / {float(r['n_inl_median']):.1f} | {100*float(r['inlier_ratio_mean']):.2f}% | {float(r['position_error_m_mean']):.3f} / {float(r['position_error_m_median']):.3f} | {r['no_pose']} |\n"
    stage='| 조건 | DaD UAV / 지도 ms | Descriptor UAV / 지도 ms | Matcher ms | 내부 MAGSAC ms |\n| --- | ---: | ---: | ---: | ---: |\n'
    for c in ['A_full_fp32',*conditions]:
        stage+=f"| {c} | {time(c,'detector0'):.2f} / {time(c,'detector1'):.2f} | {time(c,'descriptor0'):.2f} / {time(c,'descriptor1'):.2f} | {time(c,'matching'):.2f} | {time(c,'internal_magsac'):.2f} |\n"
    opt=model['training_options']
    param_bytes=opt['student_fp32_master_parameter_bytes']+opt['adamw_increment_over_existing_parameters_bytes']
    final=rows(ROOT/'phase7/final_analysis/final_comparison.csv')
    teacher_ms=float(next(r for r in final if r['condition']=='A_full_fp32')['compute_mean_ms'])
    report=f'''# Phase8 — B128 정확도 회복 가능성 분석

2026-11-03. **CPU 기반 기존 결과 분석·checkpoint 감사·ZIP 메타데이터 감사만 수행했다. 새 GPU 추론, 학습, 설정 탐색, Git 작업은 실행하지 않았다.** 새 파일은 `phase8/` 아래에만 저장한다. Phase6/7 결과·동결 조건·원본 데이터·공식 가중치는 그대로 보존한다.

## 판단과 우선순위

작은 B128을 유지한 개선은 검증 가능한 연구 방향이다. 다만 정확도 회복량은 아직 측정하지 않았으며 성공을 보장하지 않는다. 우선 **① 재학습 없는 match filter 보정·keypoint 예산 실험**, **② Detector/Descriptor를 동결한 Matching-only score distillation**을 권한다. 둘 다 독립 분할 확보 이후의 후속 실험이며 이번에 최종 결과를 보고 새 값을 선택하지 않았다.

현재 B128은 Full보다 더 작은 Transformer를 쓰는 모델이 아니다. 동일한 9층·embed256·4 heads Transformer에, DINOv2가 없는 DeDoDe-B128을 연결한다. Descriptor 표현력 및 이를 사용하는 matcher의 도메인 적합도가 원인 후보다. Detector·Descriptor·Matcher를 분리한 교차 실험이 없으므로 개별 원인을 확정할 수는 없다.

## 1. 기존 최종900개 실패 비교 — 탐색적 분석

동일 k100~999, 고유900개, 각 모델의 r0 예측을 사용했다. r1~r4의 대응점 hash·inlier·pose·성공 동일성도 확인했지만 반복을 독립 표본으로 늘리지 않았다. 성공은 기존 **오차<10m**, clip[-1,1] 및 pose 없음→중앙 대체 규칙이다. GT heading은 오차 분석에만 사용하며 추론에 전달하지 않았다.

{category_table}
{metrics}

Full만 성공한 **110개(B128 FP32)**에서 match 중앙값은 **106.5→39**, inlier 중앙값은 **19.5→7**, 위치 오차 중앙값은 **5.57→23.41m**다. 그중 B128 pose가 없는 것은 2개이고 **108개는 finite pose가 있지만 10m 기준에 실패**했다. 단순히 H를 더 많이 생성하는 것으로 해결될 문제만은 아니다. B128만 성공한52개도 있어 Teacher가 항상 정답이라는 가정은 성립하지 않는다.

전체 inlier 비율은 B128이 더 높다. 따라서 “비율이 낮아서 실패”라는 결론은 지지되지 않는다. 적은 대응점에서 우연히 일관된 잘못된 구조를 맞추는 경우도 있을 수 있지만, 현재 원본 좌표/H가 없어 이를 직접 입증하지는 못했다. Match 수 감소와 오차 증가는 관찰된 연관이며 인과 증명이 아니다.

평가 규칙상 **B128만 성공한 FP32 52개 중2개, FP16 38개 중2개는 no-pose 중앙 대체 성공**이다. 이를 올바른 feature matching 성공이라고 해석하지 않는다. 전체 성공률 계산 방식은 변경하지 않았다.

각 k의 원본 row·UAV 경로·위성 p1 경로·두 모델 결과·heading 오차·오차 차이는 [sample_pairs.csv](existing_analysis_v2/sample_pairs.csv), 분류별 평균·중앙값은 [group_summary.csv](existing_analysis_v2/group_summary.csv)에 있다. 최종900개에서 발견한 패턴을 hard-example 학습 목록이나 threshold 선택 근거로 사용하지 않는다.

## 2. 알 수 있는 것과 추가 계측이 필요한 것

| 항목 | 이번 확인 범위 | 한계 / 후속 계측 |
| --- | --- | --- |
| Keypoint 수 | 세 조건의 기존 k0 probe는 UAV/지도 각각2048개 | 모든900개 좌표·분포를 저장한 기록은 없음 |
| Detector 동일성 | Full/B128의 가중치·버퍼194개가 CPU에서 bitwise 동일, 같은 설정·입력 | 실제 keypoint 좌표 hash 동등성은 기존 기록으로 검증 불가 |
| Descriptor | Full256차원 DeDoDe-G, B128128차원 DeDoDe-B; finite guard 기록 존재 | norm·분포·직접 descriptor match precision은 미저장 |
| Correspondence | 최종 필터 및 경계 검사 후 n_match와 SHA256 존재 | threshold 전 mutual match 수·confidence·점 좌표는 미저장 |
| MAGSAC | n_inl 및 n_inl/n_match 계산 가능 | inlier는 estimated-H 기준이며 참 대응점 precision이 아님 |
| Homography | status=ok는 H가 존재하고 inlier≥4이며 finite pose를 생성했다는 proxy | H 자체·condition number·determinant·corner warp·잔차·공간적 지지는 미저장 |
| 위치 오차 | 기존 규칙으로 샘플별 비교 가능 | no-pose·clip으로 인해 오차와 raw-pose 유효성을 함께 봐야 함 |

Keypoint 분포는 후속 개발 계측에서4×4 occupancy, convex hull 면적, 중복률, 영상 가장자리 비율, UAV footprint와 지도 overlap coverage를 기록한다. H는 symmetric transfer residual, inlier spread, corner folding, 중심 denominator와 Jacobian을 기록한다. 이 지표들은 우선 진단용이며, 이번에 rejection cutoff를 최종900개에서 맞추지 않는다. descriptor norm과 score 행렬도 먼저 기록한다. NaN/Inf가 없다는 사실은 L2 정규화가 있다는 뜻이 아니다.

**전처리 문서 정정:** 기존 `resize_to_divisible`은 floor가 아닌 round다. 실제 feature audit는 **UAV256→252, 지도512→518**을 기록한다. Phase7 REPORT의 지도504 표기는 문서 오류다. 기존 보고서나 실행 코드는 수정하지 않았고 이 문서에 차이를 남긴다. 모든 기존 조건이 같은 전처리를 사용했으므로 서로 다른 입력 크기로 모델을 비교한 것은 아니다. 좌표는 원본256/512 크기로 복원하고 −0.5 offset을 적용한 뒤 3px MAGSAC을 실행한다.

공식 이슈에는 크기가4의 배수가 아닐 때 DaD 좌표 편향이 보고되어 있다. 지도518은 이 진단 대상에 해당할 수 있지만, **공유 경로의 점검 후보일 뿐 B128 정확도 차이의 확인된 원인이 아니다.** 패치나 resize 변경은 적용하지 않았다. 독립 개발 데이터에서 flip-equivariance와 좌표 복원 unit을 먼저 검증해야 한다. [공식 이슈15](https://github.com/davnords/LoMa/issues/15)

## 3. 기존 프로파일로 본 연산 병목

별도의 k0~99, r0 동기화 프로파일 pass 평균이다. headline latency와 다르며 nested DINOv2는 descriptor에 이미 포함되어 합산하지 않는다.

{stage}

B128 FP32 descriptor 합계는 약55.01ms, matcher42.98ms, detector29.08ms다. FP16에서는 descriptor44.48ms, matcher39.98ms, detector24.61ms다. 즉 DINOv2 제거로 descriptor 비용이 크게 줄었지만 matcher 비용은 거의 유지된다. 이는 **속도 병목의 측정 결과**이며 정확도 원인 확정은 아니다. B128 detector UAV의 FP16 시간이 FP32보다 느린 것도 그대로 보존했고 모든 구간이 저정밀도에서 빨라진다고 가정하지 않는다.

BaseMatcher의 내부 MAGSAC 결과는 별도로 반환되고, benchmark는 raw matched points에 외부 MAGSAC을 다시 수행한다. 내부 MAGSAC 제거는 조건 분리와 seed/parity 확인을 거치면 속도 후보지만 **현재 raw correspondence를 줄이는 단계가 아니어서 정확도 회복 수단으로 간주하지 않는다.** 기존 benchmark는 변경하지 않았다.

## 4. 재학습 없는 후보와 비용

| 후보 | 정확도에 대한 가설·위험 | 시간 / GPU 메모리 | 적용 판단 |
| --- | --- | --- | --- |
| filter_threshold | 기본0.1의 mutual dual-softmax confidence 기준. 낮추면 참 매칭과 outlier가 함께 늘 수 있고 높이면 coverage가 줄 수 있음 | dense matcher 비용은 거의 같고 filtering·MAGSAC 비용은 match 수에 따라 변함 | 독립 개발 데이터의 단일변수 실험 우선 |
| Keypoint 예산 | 더 많은 점이 유용한 overlap을 채울 수 있으나 반복 구조·잡음도 늘어남 | 이미지 dense extraction은 대체로 유지; sampling·descriptor gather·attention 및 score matrix 증가. N2048→3072이면 N² 항2.25배 | threshold와 별도로 예산 제약하에 검증 |
| Feature normalization | 현재 raw descriptor를 입력하고 head에서 d^(-1/4) scaling. 별도 L2가 없는 것은 학습된 모델의 정의 | norm 검사 비용 작음. L2 삽입은 학습 입력·score calibration 변경 | 누락 버그라고 가정하지 말고 norm·정밀도부터 감사 |
| 기하 검증 | 3px·원본지도512 좌표계. 분포·퇴화·오류 H 진단, MAGSAC seed·중복 호출 확인 | 낮은 ms급이지만 점 수와 outlier에 따라 가변 | Full E4의 결과를 B128에 전이하지 않음 |
| 불필요한 match 손실 점검 | threshold 전후·mutual·경계 필터별 제거 개수와 참 매칭 proxy를 기록 | 계측은 별도 pass; headline에서 제거 | mutual/border/−0.5를 무조건 제거하지 않음 |

향후 사전 등록할 소규모 예시는 N2048 고정 threshold{{0.05,0.1,0.2}}, threshold0.1 고정 N{{1024,2048,3072}}다. 이것은 API와 통상적인 예산 범위에 따른 **계획 예시**이며 최종900개에서 선택된 최적값이 아니다. 모든 조건은 scale1·angle0·동일 좌표 복원·MAGSAC3px를 유지한다. geometry나 resize 변경은 별도 실험으로 분리한다.

이 변경들은 모델 파라미터·가중치 파일 크기를 늘리지 않는다. 그러나 N 증가가 속도·메모리 이점을 잠식할 수 있다. 정확도 회복량과 새 latency는 아직 공란이다.

## 5. Matching-only fine-tuning 가능성

공식 checkpoint를 CPU에서 mmap·weights_only로 읽고 SHA256을 확인했다. 모델을 임의 초기화하거나 새 추론을 수행하지 않았다. 과거 strict-load의 missing/unexpected0 기록과 맞는 총 파라미터 수를 확인했다. 전체 구성은 다음과 같다.

| B128 모듈 | 파라미터 수 | 학습 정책 후보 |
| --- | ---: | --- |
| DaD | 6,494,021 | freeze, eval 유지 |
| DeDoDe-B | 13,407,713 | freeze, eval 유지 |
| input_proj128→256 | 33,024 | 학습 가능 |
| positional encoding | 64 | 학습 가능 |
| 9 Transformer layers | 11,255,040 | 학습 가능 |
| 9 assignment heads | 594,441 | final-only 또는 layer-wise supervision |
| 전체 | 31,784,303 | 구조 유지 |

Matching 전체는 **{opt['all_matching_parameters']:,}개(전체의{opt['trainable_ratio_all_matcher_pct']:.2f}%)**다. Transformer만 엄격히 학습하면11,255,040개다. 입력 projection·posenc·final assignment head까지 학습하고 앞8개 head를 동결하면 **{opt['matching_with_final_head_only_parameters']:,}개**다. matchability를 사용하지 않는 score-KD만이면 실제 gradient 대상은 **{opt['score_distillation_final_head_without_matchability_parameters']:,}개**다. 앞8개 head는 현재 forward에서 호출되지 않으므로 단순히 requires_grad=True로 두어도 학습되지 않는다. layer-wise loss를 추가하려면 별도 adapter가 중간 head를 실제 호출해야 한다.

현재 LoMa.forward는 descriptor를 detach하지만 그 이후 projection/Transformer의 gradient는 막지 않는다. 따라서 Matching-only는 가능하다. 다만 vismatch inference wrapper나 `match`/`detect_and_describe`의 inference_mode 안에서 학습하면 안 된다. 동결 feature를 추출한 후 **inference_mode 밖에서 keypoints/descriptors를 clone해 일반 tensor로 바꾸고**, trainable matcher를 직접 호출해야 한다. `student.train()` 이후에도 detector/descriptor를 다시 eval로 고정하여 BatchNorm running stats 업데이트를 막는다. 입력 clone, gradient 연결, 동결 모듈의 parameter·buffer 불변성은 학습 구현 시 필수 smoke 항목이다.

훈련 모드 assignment는 (N+1)×(M+1)의 log scores와 matchability logits를 만들고 추론은 N×M dual-softmax를 반환한다. 동일 tensor처럼 취급하거나 inference filter_matches를 훈련 log score에 적용하면 안 된다. supervised loss에는 양방향 정답index·unmatched/ignore mask·matchability label이 필요하다. resize·offset·padding·crop 변환을 반영한 좌표/valid mask도 함께 저장해야 한다. 지금은 optimizer·loss·trainer를 구현하거나 실행하지 않았다.

**자료 제약:** raw metadata에는 중심 위치·theta와 영상 경로가 있고, sampled3D sidecar에는 좌표·고도·날짜가 있다. 이것만으로 원근·건물 parallax가 포함된 v3d 영상의 정확한 모든 pixel correspondence를 확정할 수 없다. 단일 planar transform으로 만든 정답은 근사/약지도라고 표시해야 한다. 제대로 된 supervised matching에는 renderer의 K/RT·depth/visibility 또는 검증된 dense flow/수작업 대응점이 필요하다. rawmetadata의 2D 위성 crop과3D UAV 경로 쌍은 존재하지만, 2D crop 생성 규칙과3D projection 자료를 확보하기 전 exact label로 바꾸지 않는다.

Fine-tuning 이후에도 구조·N·precision이 같다면 **31.78M·동일 추론 연산 구성**을 유지할 수 있다. 정확도·latency·checkpoint bytes는 실제 새 checkpoint로 다시 측정해야 한다. Matcher만 조정하면 Descriptor가 잃은 정보 자체를 복원할 수 없으므로 회복 상한이 있을 수 있다.

## 6. Full Teacher → B128 Student 증류 설계

Teacher는 오프라인 데이터 생성/학습에만 사용하고 배포 시 B128만 둔다. 우선 Teacher FP32와 Student FP32로 학습 효과를 분리하고, 후보가 고정된 뒤 Student FP16의 정확도·속도를 별도로 검증한다. Full BF16/FP16의 부가 수치 차이를 teacher-target 잡음에 섞지 않는 설계다.

1. 같은 UAV/지도와 동일 전처리·정렬의 **공유 DaD keypoint 좌표/순서**를 한 번 확보한다. Teacher/Student가 정밀도 때문에 서로 다른 keypoint 집합을 생성하면 NxM 차원만 같아도 index 대응이 성립하지 않는다. 같은 좌표에서 Teacher256차원, Student128차원 descriptor를 각각 추출한다.
2. 두 Matcher의 출력 similarity는 같은 N×M index를 가지므로 score 증류가 가능하다. 각 방향 softmax(sim/T)를 따로 정규화해 row/column KL과 T² scaling을 적용한다. dual-softmax 곱 자체는 row-normalized 확률분포가 아니므로 그대로 KL에 넣지 않는다. temperature·loss weight는 독립 validation에서만 선택한다.
3. 우선 Student input_proj·Transformer·final_proj를 학습하고 두 feature extractor는 동결한다. 검증된 대응점이 있으면 supervised NLL/BCE와 함께 사용한다. 없으면 pseudo-label distillation이라고 명시하고 정확한 GT 학습이라고 부르지 않는다. Teacher 불확실/unmatched/가림 영역은 ignore/mask하며, geometry·coverage·cycle consistency와 offline 중심/heading 정답은 품질 점검에만 사용한다.
4. descriptor MSE는128vs256 차원 때문에 직접 불가능하다. 별도128→256 학습용 projection을 쓰거나256차원 matcher embedding을 맞출 수는 있지만 feature basis 차이와 동결 descriptor 한계가 있다. **우선은 차원 변환이 필요 없는 score-level KD**로 범위를 제한한다. 학습용 projection을 쓰더라도 배포 graph에 남기지 않는 설계가 원칙이다.
5. Teacher 오류는 그대로 복제될 수 있다. Teacher만의 hard pseudo match를 전량 정답화하지 않고 신뢰도·수동 검수·외부 정답을 사용한다. Student-only 성능을 잃는지 validation에서 확인한다. 기존 최종900개 중 Teacher 실패나 Student-only 목록을 훈련 filter로 쓰지 않는다.
6. teacher target에는 source image hash·shared-keypoint hash·checkpoint hash·전처리·precision·mask 기준·augmentation seed를 저장한다. 증강이 바뀌면 좌표와 Teacher targets도 올바르게 변환하거나 재생성한다. 미검증 target warp를 재사용하지 않는다.

Teacher를 추론에 추가하지 않으므로 Student 파라미터 수와 구조적 추론 비용은 유지된다. 정확도가 좋아진다는 보장은 없고 Teacher 편향·pseudo-label noise·overfit·domain shift가 주요 위험이다.

## 7. 비용 추정 — 실측과 계획을 구분

| 방법 | 추가 학습 비용 | 추론 비용 / 크기 | 현재 상태 |
| --- | --- | --- | --- |
| threshold·N 조정 | 없음; 개발 추론 및 통계 비교 | params 동일; N 증가 시 attention/VRAM 증가 | 설계만, 새 정확도 미측정 |
| Matching-only supervised | 약11.35~11.88M의 backward/AdamW; exact label 확보 필요 | 동일 구조31.78M; 실제 시간 재측정 | 자료·trainer 준비 필요 |
| Matching-only offline KD | Teacher target 생성·저장 + 같은 Student backward | Teacher 배포 없음, B128만 추론 | 설계만, target 미생성 |
| Descriptor까지 적응 | 동결 해제·추가 activation/gradient; source detach 경로 변경 필요 | 구조를 유지하면 크기 동일이나 회귀 위험 증가 | 우선순위 낮음, 미구현 |

N2048 FP32 score 한 장은 **16MiB**다. Matching 전체의 FP32 parameter+gradient+Adam m/v는 **{opt['adamw_fp32_parameter_gradient_m_v_bytes']/2**20:.2f}MiB**이고, 동결 모듈까지 포함한 Student parameter 및 optimizer/gradient 합계 하한은 약 **{param_bytes/2**20:.2f}MiB**다. 여기에 feature activation·attention backward·CUDA context/workspace·AMP cast·loss 중간값은 포함되지 않는다. Full FP32 Teacher master parameter만 약1.27GiB다. 추론 peak를 학습 peak로 사용할 수 없다.

초기 자원 예약안은 batch1·N2048에서 Student 학습 pilot16GiB, Teacher 별도 생성8GiB, 동시 방식이 필요하면24GiB 수준부터 관측하는 것이다. **필요 VRAM의 실측값이나 상한 보장이 아니다.** 첫100 step에서 allocated/reserved peak 및 step latency를 측정하고 결정해야 한다. A6000 전체48GB를 상시 점유할 이유는 없으며 다른 작업이 있으면 시작하지 않는다.

예시 train candidate22,500쌍을 Full FP32로1회 처리할 때 기존 {teacher_ms:.2f}ms/pair를 단순 곱한 계산은 **약{22500*teacher_ms/60000:.1f}분**이다. 이는 A6000 기존 해상도의 **inference 처리량 투영**이며 target 추출/저장·augmentation·다른 데이터셋 해상도·학습 비용을 측정한 것이 아니다. 22,500쌍의 dense FP32 score 한 장씩은 약351.56GiB이므로 전량 dense 저장은 비경제적이다. verified sparse/top-k+잔여 확률 질량 또는 shard 단위 streaming을 검토하고, KL 목표를 바꾸는 근사임을 표시한다. 단순 top-k만 저장해 full KL과 같다고 주장하면 안 된다.

학습 총 시간은 아직 추정에 필요한 step 실측이 없다. `총초 ≈ steps×(forward+backward+optimizer+I/O 측정초) + Teacher 생성 + validation`으로 계산하며, small pilot200~1,000step 이후 예산을 확정한다. 공식 대규모 사전학습 시간을 A6000 소규모 적응 시간으로 전용하지 않는다.

## 8. 데이터 누수 감사와 독립 분할 가능 범위

ZIP 전체를 해제하지 않고90K 메타데이터와 장면당1개, 총900개의 작은 JSON만 읽었다. 원본 row·k 매핑1,000개 및 경로를 재확인했다.

- citya/b/c/d 각각 **22,500개**, 각 **225 scene×100 variants**이며 UAV target path는90,000개 모두 고유하다. path 고유성은 near-duplicate 픽셀 부재의 증명이 아니다.
- Singapore cityc의 기존1,000개는 **{data['historical1000_singapore_scenes']}/225 scene**, 최종900개는 **{data['final900_singapore_scenes']} scene**, 개발100개는 **{data['development100_singapore_scenes']} scene**이다. 개발·최종은 **{data['dev_final_shared_scenes']} scene**을 공유한다. 따라서 기존 k 분리는 장면 독립 분리가 아니다.
- 미사용 Singapore scene은2개뿐이다. 기존1,000개 scene에 grid Chebyshev거리1 이내를 제외하는 보수적 guard를 적용하면 남는 scene은 **{data['singapore_scenes_remaining_after_grid_neighbor1_exclusion']}개**다. 이 guard는 실제 footprint/비행 경로 검증을 대신하지 않는다.
- sampled JSON의 time은 모두20250805의 날짜 수준이다. frame timestamp·flight/route ID가 없어 경로 단위 독립성은 검증할 수 없다. 위·경도 sampled bounds는 네 city가 멀리 분리됨을 지지하지만 모든 영상 footprint·중복 픽셀 감사까지 완료한 것은 아니다.

현재 가능한 **분할 초안**은 citya train22,500 / cityb validation22,500 / cityd test후보22,500, **cityc 전체22,500은 historical quarantine**이다. 이는 새 전역 도메인 적응 연구용 초안이며 실제로 동결/학습/평가하지 않았다. cityd가 다른 과거 프로젝트에서도 미노출이었는지는 확인이 필요하다. 도시별 domain 차이도 별도 보고해야 한다. 모든 동일 scene·인접 spatial cell·동일 raw source의 2D/3D·s1/s100 파생본은 같은 split에 귀속시키며 한 변형이 다른 split에 들어가지 않게 해야 한다.

**Singapore 개선을 독립적으로 입증하려면 기존225개 grid 밖의 새 Singapore 지역/flight 자료가 필요하다.** 기존 k100~999는 읽기 전용 historical reference로 남기고 epoch 선택·threshold·KD weight·hard mining에 재사용하지 않는다. k0~99도 같은 장면을 공유하므로 독립 test 역할을 하지 못한다. ground truth 위치·heading은 학습 supervision/오프라인 평가에서만 쓰고 실제 추론 입력에서는 금지한다.

[장면 inventory](data_audit/scene_inventory.csv)는 그룹·원본 row·제안 role을 기록하며 `NOT_FROZEN`으로 명시한다. [데이터 감사](data_audit/data_audit.json)에는 columns·metadata hash·지역 bounds·한계를 저장했다. 데이터셋 영상은 추출하거나 복사하지 않았다.

## 9. 다음 GPU 실험 계획 — 실행하지 않음

1. **데이터 gate:** 위 분할을 source-family·공간 buffer·경로·hash/near-duplicate 감사 후 동결한다. 신규 Singapore 평가 지역이 없으면 cross-city 검증과 historical Singapore 참고만 보고 독립적인 Singapore 최종 향상이라고 주장하지 않는다. exact supervision이 없으면 KD pseudo-label 실험으로 범위를 선언한다.
2. **계측 smoke:** 독립 개발5쌍에서 기존 B128 pretrained FP32를 기준으로 raw detector points·descriptor norm·scores·filter 단계별 count·H 원본 및 잔차를 저장한다. GT를 인자로 받지 않는 infer 경계를 유지한다. 내부 MAGSAC 제거는 별도 parity 조건으로 둔다. 새900개 최종 실행은 하지 않는다.
3. **우선 실험1:** 독립 validation에서 threshold와N을 한 변수씩 시험한다. 같은 sample·batch1·scale1·angles[0]·MAGSAC3px,10회 warmup·CUDA sync·5 latency repeats·model load 제외를 유지한다. CI는 고유 샘플 단위 paired 및 scene-cluster bootstrap, 성공은 McNemar와 다중비교 보정으로 보고한다. accuracy·latency·VRAM Pareto와 사전 등록한 선택 규칙을 적용한다.
4. **우선 실험2:** shared-keypoint Teacher target5쌍을 수동/기하 점검한 뒤 Student-only gradient smoke를 계획한다. Detector/Descriptor 파라미터·BN buffer가 불변이고 matching target 모듈만 gradient가 finite인지 확인한다. smoke와pilot은 이번에 실행하지 않았다. supervised 또는 KD adapter는 별도 로컬 모듈로 구현하고 vendor/frozen runner를 수정하지 않는다.
5. **pilot·동결:** batch1, gradient accumulation으로 유효batch 조절,200~1,000step pilot, validation만으로 LR/temperature/weight 및 checkpoint를 고정한다. Student 최종 구조31.78M과 teacher-free inference를 확인하고 정확도뿐 아니라 latency·VRAM·파일bytes를 다시 측정한다. 총 학습 예산과 정확도 허용폭·속도/메모리 목표는 test 접근 전에 등록한다.
6. **새 test:** 독립 scene/city/flight 평가에서만 최종 결론을 낸다. 기존900개를 다시 튜닝하거나 pseudo-label 수집에 넣지 않는다. RTX A6000 결과를 실제 탑재 하드웨어 성능으로 일반화하지 않는다.

## 재현 및 결과물

```bash
cd @RESEARCH_ROOT@
P=@PYTHON@
# CPU-only, 결과 경로는 새 이름으로 지정. GPU/학습 실행기는 아님.
CUDA_VISIBLE_DEVICES='' "$P" -B phase8/scripts/analyze_existing.py --out phase8/existing_analysis_recheck
CUDA_VISIBLE_DEVICES='' "$P" -B phase8/scripts/audit_checkpoint.py --out phase8/model_audit_recheck
CUDA_VISIBLE_DEVICES='' "$P" -B phase8/scripts/audit_data.py --out phase8/data_audit_recheck
CUDA_VISIBLE_DEVICES='' "$P" -B phase8/scripts/test_analysis.py
CUDA_VISIBLE_DEVICES='' "$P" -B phase8/scripts/verify_preservation.py --out phase8/preservation_recheck.json
```

실제 이번 출력은 existing_analysis_v2, model_audit_v2, data_audit다. 초기v1 감사는 비교 이력으로 남겼으며 판단은v2를 사용한다. [checkpoint 구성·비용 하한](model_audit_v2/checkpoint_inventory.json), [데이터 감사](data_audit/data_audit.json), [기존 단계 프로파일](existing_analysis_v2/existing_stage_profile.csv), [원본 보존 검증](preservation.json)을 제공한다. 사용하지 않은 score·H·keypoint 분포는 만들어내지 않았다.

## 공식 자료와 로컬 근거

- [LoMa 공식 소스](https://github.com/davnords/LoMa/blob/main/src/loma/loma.py): architecture와 differentiable matching interface 확인. 실행 대상은 설치된 vendored 소스이며 frozen source hash로 식별한다. 공식main의 체크리스트만으로 완성된 로컬trainer가 있다고 간주하지 않는다.
- [LoMa 논문 §3](https://arxiv.org/html/2604.04931v2#S3): detector 고정, descriptor→matcher 순차 학습과 대응점 정답을 이용하는 학습 설계를 확인했다. 본 문서의 UAV 적응/KD 설계는 제안이며 논문에서 검증된 결과라고 주장하지 않는다.
- [공식 README](https://github.com/davnords/LoMa): 모델 배포 및 training code와 main 통합 상태를 확인했다. 설치/업데이트/clone은 하지 않았다.
- 로컬 `scripts/benchmark.py`, `configs/phase6.json`, installed vismatch `im_models/loma.py`, `base_matcher.py`, `utils.py`, vendored LoMa `loma.py`, `descriptor/dedode.py`, `detector/dad.py` 및 두 공식 checkpoint, 기존 CSV·feature_audit·profile를 직접 확인했다.
'''
    with (P/'REPORT.md').open('x') as f:f.write(report)
    print('Phase8 REPORT.md written from existing results and CPU audits; no GPU/training run.')


if __name__=='__main__':main()
