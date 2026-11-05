# Phase11 — Threshold와 Transformer Pilot 효과 분리 및 Teacher 감사

Phase11 GPU 추론과 원인 분석을 완료했다. **새 학습은 하지 않았다.** 증류로 정확도가 개선됐다는 주장은 아직 지지되지 않는다. 사람 검수 전이므로 Teacher correspondence precision도 미측정이다. 기존 Pilot checkpoint와 공식 가중치, Phase6–10 및 E3·E4 결과를 유지했다.

## 데이터·실행 감사

- 평가 대상: citya 개발 구역 x10..14의 **서로 다른 100개 이미지 / 75개 scene**. 이미지당 latency 5회(500행)는 정확도 표본 500개가 아니다. 같은 scene과 인접 grid의 상관성을 별도로 고려한다.
- Phase9 초기 `dev_pilot.csv`는 100행 중 고유 이미지가 75개였고, Phase10에서 수정했다. **이번에는 `phase10/data_unique100/dev_100.csv`와 `runs_unique100`만 사용**했다. SHA256: `2b7add26041d87a872c86bfa680f50233b80bdfe8b9dce10f8e712338400a7ed`.
- A/B/C는 Phase10의 수정된 코호트 측정을 재사용했다. D(Pilot t0.15)만 RTX A6000 GPU0에서 새로 측정했다. 기존 네 Teacher target에 대해서는 공식/Pilot matcher를 읽기 전용으로 각각 실행해 score/loss를 감사했다. backward와 optimizer step은 모두 0이다.
- 공통 조건: FP32, B128 31,784,303 parameters, keypoints 2048, batch1, scale1.0, angles=[0], MAGSAC++ 3px(원본 지도512 기준), 같은 T1 정답 지도 블록 및 위치 평가. GT heading은 추론 입력에 사용하지 않았다.
- 전처리: UAV256 / 지도512, 기존 p1..p4 블록 구성, JPEG quality97 왕복, 모델 입력 nearest-multiple14=252/518, bilinear antialias. 모델 normalized 좌표를 원래256/512로 되돌리고 −0.5, 기존 위치 변환·clip·no-pose 중심 fallback을 그대로 유지했다. 성공은 **위치 오차 <10m**.
- GPU: RTX A6000 49,140MiB. 기존 CUDA Python 환경을 재사용했으며 패키지 설치·전역 환경 변경은 하지 않았다. D strict load 및 실제 CUDA 추론은 `runs/D_pilot_t015/`에 기록했다.
- citya 원래 train x0..7 / buffer x8..9 / dev x10..14 구분을 유지했다. cityb 및 과거 Singapore는 모델 입력으로 열지 않았다. 과거 보존 대상 이미지는 최종 SHA256 검사만 수행했다.

## 네 조건 비교

아래 latency는 모델 로딩과 진단 기록을 제외한, decoded RGB→전처리/전송→feature/matching→geometry/pose의 CUDA 동기화 E2E이다. ZIP 읽기·decode·JPEG 왕복을 포함한 `disk_e2e_ms`도 원본 CSV에 별도로 보존했다. warm-up10 후 이미지당5회 측정했다. A/B/C와 D는 서로 다른 세션이므로 1ms 안팎 차이를 설정의 속도 효과로 단정하지 않는다.

| 조건 | 성공/100 | 오차 평균 / 중앙값 m | 매칭 평균 / 중앙값 | Inlier 평균 / 중앙값 | 유효 pose | Latency 평균 / Median / P95 ms | FPS | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 공식 t0.10 | 38 | 21.96 / 17.18 | 56.48 / 19.5 | 19.57 / 6 | 92 | 137.21 / 136.26 / 139.53 | 7.29 | 1282.74 |
| B 공식 t0.15 | 41 | 20.16 / 14.69 | 41.92 / 11 | 16.91 / 4.5 | 77 | 137.73 / 136.83 / 139.69 | 7.26 | 1282.74 |
| C Pilot t0.10 | 41 | 21.56 / 18.20 | 67.05 / 22 | 22.81 / 7 | 91 | 138.10 / 137.00 / 140.36 | 7.24 | 1282.74 |
| D Pilot t0.15 | 39 | 20.33 / 15.44 | 51.37 / 13.5 | 19.95 / 6 | 78 | 137.70 / 136.84 / 139.51 | 7.26 | 1282.74 |

모든 조건의 peak reserved는2082MiB다. Pose 없이 중심 fallback으로 성공한 건수는A/B/C/D=1/3/0/2다. 따라서 위치 성공률과 대응점에서 pose·H를 얻은 비율은 구분해야 한다. 수치의 출처는 [비교 CSV](threshold_distillation_comparison.csv)다.

## 짝지은 검정과 효과 분리

| 비교(후자 기준 변화) | 성공률 차이 %p | 95% paired bootstrap CI %p | 실패→성공 / 성공→실패 | McNemar exact p |
| --- | ---: | ---: | ---: | ---: |
| C−A: 같은 t0.1, 학습 여부만 변경 | +3 | [−4, +10] | 8 / 5 | 0.5811 |
| D−B: 같은 t0.15, 학습 여부만 변경 | −2 | [−8, +4] | 4 / 6 | 0.7539 |
| B−A: 공식 모델 threshold 변경 | +3 | [−5, +10] | 9 / 6 | 0.6072 |
| D−C: Pilot threshold 변경 | −2 | [−8, +4] | 4 / 6 | 0.7539 |

두 효과를 같은 threshold 또는 같은 가중치에서 분리해 측정할 수 있다. 그러나 어느 개선도 통계적으로 입증되지 않았고, threshold와 증류가 가산적으로 작용한다고 볼 근거도 없다. 상호작용 `(D−C)−(B−A)`는 −5%p, paired CI [−15,+4], scene CI [−15.09,+4.17], spatial3×3 CI [−11.82,+1.22], 공간 sign-flip p=0.3542이다. 상호작용 자체도 불확실하다.

공식 threshold의 회복9건과 Pilot t0.1의 회복8건 중 공유한 것은3건이다(각각만 회복6/5건). B와C는 모두41%지만 샘플별 성공은 동일하지 않으며 서로7건씩 교체된다. 집계 성공률만으로 개선 원인을 같다고 볼 수 없다.

`analysis/paired_contrasts.csv`에 6개 비교의 McNemar, Holm6 보정(모두1.0), scene-cluster 및 spatial3×3 CI를 저장했다. bootstrap10,000회, seed20261103; 공간 분석 seed20261104. McNemar는 discordant pair 독립성 가정이 있으므로 공간 분석을 함께 보며, 사용한 개발 구역에 대한 탐색 결과로만 해석한다. `paired_continuous_metrics.csv`에는 오차·매칭·inlier·샘플별 평균 latency 변화와 paired/scene CI, 미보정 sign test를 기록했다. 이 다중 탐색 결과도 확증 검정이 아니다.

## Teacher pseudo-label 품질

실제 학습에 사용된 네 pair의 464개 target만 감사했다. 이전에 gate에서 탈락한 pair를 학습 target으로 포함하지 않았다. confidence는 검증된 정확성 확률이 아니다.

| 원본 row | Pseudo-positive | 기하 전 confident | Inlier 비율 | Confidence 중앙값 | UAV/map hull 면적 비율 | 정규화 H condition | 기존 train gate 중심 오차 m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 195 | 420 | 46.43% | 0.824 | 0.764 / 0.188 | 1.025 | 4.42 |
| 2400 | 151 | 493 | 30.63% | 0.709 | 0.864 / 0.184 | 1.138 | 5.17 |
| 5400 | 88 | 356 | 24.72% | 0.489 | 0.643 / 0.150 | 1.049 | 2.40 |
| 11400 | 30 | 126 | 23.81% | 0.308 | 0.400 / 0.089 | 1.141 | 1.16 |

464개 모두 Teacher mutual 조건과 원래 confidence/기하 gate를 만족한다. H는 full-rank이고 점 분포 정규화 condition이1.02~1.14, quad convex/denominator sign 검사를 통과했다. pixel 단위 원시 H condition이 큰 것만으로 퇴화라고 판정하지 않았다. 중복 좌표는 없지만 마지막 pair는30개뿐이며 공간 지원과 신뢰도가 더 낮다. 이 관찰은 학습 target 오류가 확인됐다는 뜻이 아니다.

Inlier, residual, convex hull은 Teacher가 만든 대응점과 H 사이의 **자기 일관성**이다. 반복 지붕·도로·식생, 고도 차이, 잘못된 H가 일관되게 맞는 위험을 배제하지 못한다. 중심 위치 오차가 작아도 각 픽셀 대응이 맞는 것은 아니다. Teacher precision과 유효 대응점 비율은 실제 사람 판정이 없어 공란이다.

### 각 positive의 손실·score 감사

`analysis/per_positive_loss_proxy.csv`는464개 각각의 NLL 기여, KL 기여, Student score/rank/mutual의 전후 변화를 담는다. 기여 합이 기존 `KL+0.1*NLL` 계산과 맞는지 검사했다. Pilot 후410개에서 score 상승 및 NLL 감소, Teacher 제안과의 Student mutual 일치는312→411개다. 네 pair의 KL/NLL도 모두 감소했다.

이는 이미 학습한 네 pair에 대한 target 적합 증가다. 특정 positive가 개발 성공률을 바꿨다는 인과적 영향은 측정하지 않았다. Leave-one-out 재학습은 수행하지 않았다. 낮은 품질 Teacher 점에도 gradient가 갈 수 있다는 위험은 남는다. `target_student_loss_comparison.csv`와 `target_student_eval_completed.json`에 읽기 전용 평가 및 backward0을 기록했다.

## 사람 검수 준비

- [검수 화면](annotations/review.html): 실제 사람이 두 영상을 클릭하고 판정·근거를 저장한 CSV만 출력한다. Teacher 지도점/confidence는 기본적으로 숨긴다. 서버 업로드나 자동 정답 생성은 없다. 입력은 화면을 닫기 전에 내려받아야 한다.
- [검수 프로토콜](annotations/ANNOTATION_PROTOCOL.md): 쌍별 confidence 사분위마다 무작위5개, 총80개. 검수자2명 독립 확인 후 필요 시 제3자 조정. Teacher 오차 허용 기준은 UAV와 지도 각각3 native px, 검수자간 좌표 차이는2px이다.
- `annotation_manifest.csv`: 모든464개 제안과 Teacher confidence/좌표/층화가중치. `review_subset.csv`: 선택된80개. `images/`8장, `overviews/`4장, `patches/`80장. 모든 사람 필드가 미입력이다.
- `independent_landmark_template.csv`: 가시적 고정 지점을 독립적으로 찍기 위한40개 **빈 칸**이다. 사람 대응점40개가 확보된 것이 아니다. 불확실·가림·반복 구조는 제외/유보하고, sparse GT에 없는 점을 오대응으로 처리하지 않는다.
- 추후 precision은 검수 가능한 점의 비율과 함께 층화가중치를 사용해 보고한다. 불확실 항목을 제외해 precision만 높여 보고하지 않는다. 현재 사람 정답 통계는 생성하지 않았다.

## 매칭 부족 원인: 확인한 사실과 미확인 가설

1. **Filtering에 의한 제거는 확인했다.** A→B는1456개, C→D는1568개 대응점이 사라지고 새 점은 추가되지 않는다. 그중 낮은 threshold의 H inlier가357/354개다. 같은 FP32 score가 threshold(0.10,0.15] 구간에서 제거된 것으로 해석할 수 있지만 개별 점의 실제 confidence를 새로 측정한 것은 아니다. 제거된 점을 GT-correct라고 부를 수 없다.
2. **Threshold를 높이면 pose 확보가 줄었다.** 4개 미만 대응점 샘플은 A/C에서4건, B/D에서17건이다. B의 성공률 상승에는 중심 fallback 성공이 포함된다. 매칭 수·inlier 비율 증가만을 위치 정확도 개선으로 바꾸어 해석하지 않는다.
3. **Pilot은 feature를 유지한 채 score를 바꿨다.** frozen detector/descriptor와 입력·keypoint 분포는 동일하며 Transformer만 달라졌다. A→C 평균 match56.48→67.05, inlier19.57→22.81이지만, inlier 증가51개 중 오차 감소25/증가23개(동일3개)다. inlier 증가가 일관된 위치 개선을 보장하지 않는다.
4. **Descriptor의 원인은 미분리다.** frozen B128 raw descriptor와 Teacher 제안의 cosine 순위 중앙값2.5, top1은172/464다. 이것은 raw descriptor의 Teacher 동의도이며 실제 descriptor precision이 아니다. learned matcher와 raw cosine은 서로 다른 경로다. 정확한 픽셀 GT/통제된 ablation 없이 descriptor 구별력 부족과 matcher calibration을 단정적으로 나누지 않는다.
5. **공간 분포도 조건별로 따로 기록했다.** detector의 집계 분포는 네 조건에서 동일하다. 선택된 inlier hull<0.02 샘플은 A/B/C/D=16/30/21/29건이지만 이0.02는 진단용 기준이며 최적화된 gate가 아니다. no-pose를 포함하므로 단일 원인 통계처럼 읽지 않는다.
6. Full은42%지만 완전한 Teacher가 아니다. A 대비 Full만 성공12/B128만 성공8/both-fail50, C 대비11/10/48건이다. Full 실패를 포함한 Teacher 출력을 무조건 정답으로 쓰면 안 된다. 네 조건 전체400행은 `matching_failure_analysis.csv`에 있다. no-pose 중심 fallback 성공과 pose 성공은 별도 열을 따른다.

## 후속 확대 계획 — 실행하지 않음

현재는 **확대 학습을 정당화할 만큼 target precision과 일반화 효과가 확인되지 않았다.** 우선80개 사람 검수로 반복 구조/가림/저신뢰 target의 오류를 확인하고, 오류가 확인되면 양·step 확대보다 target mask를 먼저 수정한다. geometry 탈락이 곧 오류라는 가정도 피한다.

조건부 설계는 `analysis/followup_training_plan.json`에 저장했다.

- 공식 B128부터 다시 시작하고 Detector·DeDoDe-B·projection·positional encoder·head와 buffer를 동결한다. Transformer11,255,040개만 학습하고 전체31,784,303개 및 Student 단독 추론 구조를 유지한다.
- no-training / NLL-only / masked KL-only / KL+0.1NLL을 같은 데이터·순서·seed·budget으로 비교한다. unknown point를 negative로 만들지 않는다. Teacher confidence와 쌍의 검수 품질로 가중하고 공간 집중/기하 이상을 기록한다. mask 기준은 새 training QC에서 동결한다.
- 원래 train x0..7 안에서 fit x0..3, 제외 buffer x4..5, inner-val x6..7을 제안한다. 과거 네 Pilot/QC scene과 inner-val의 과거 학습 scene7,9 주변 Chebyshev 반경2를 제외하면 **metadata 기준 fit57scene/5700행, inner-val20scene/2000행 후보**다. 이미지 확보·학습 실행 수가 아니다. 인접 영상/비행 경로·near-duplicate 검증을 통과하기 전에는 독립성 보증이 아니다.
- 예산 초안은 batch1/max200steps,20steps마다 inner-val,patience3이다. 성공률→평균오차→이른 step 순으로 checkpoint를 선택하며 공통 fixed-step 결과도 비교한다. 이 초안은 실행 승인이 아니며 새 GPU 학습을 시작하지 않았다. 외부 개발100쌍은 탐색용으로 유지한다.
- 기존 Phase10 cached-feature 학습의 약1.235초/step, peak2863MiB는 자원 참고값일 뿐 새 실험 측정값이 아니다. live Teacher·더 많은 keypoint 비용은 별도 측정해야 한다. target 생성 비용과 학습/추론 비용을 분리한다.
- 독립 테스트는 이번에 열지 않는다. 향후 Full 대비1%p 이내라는 주장은 새로운 동일 평가에서 paired CI 하한까지 확인해야 한다. 기존 citya 개발 또는 Singapore 결과로 확증하지 않는다.

## 실행·분석 명령

실제 사용한 환경과 D 실행 명령은 다음과 같다. 기존 결과 경로는 보호되어 있으므로 재실행 시 **새로운 out 경로**를 사용한다. GPU 점유를 먼저 확인하고 장시간 추론은 tmux에서 실행한다. 아래에는 학습 명령이 없다.

```bash
cd @RESEARCH_ROOT@
P=@PYTHON@
nvidia-smi

# 실제 Phase11 D 실행: tmux 세션 loma-phase11에서 완료
"$P" -B phase11/scripts/measure.py \
  --manifest phase10/data_unique100/dev_100.csv \
  --out phase11/runs/D_pilot_t015 \
  --model b128 --condition D_pilot_t015 --threshold 0.15 --keypoints 2048 \
  --checkpoint phase10/training/pilot_B128.pth --gpu 0

# 기존 추론을 CPU만으로 재분석. 새 출력 디렉터리를 사용한다.
CUDA_VISIBLE_DEVICES='' "$P" -B phase11/scripts/analyze.py \
  --out phase11/reanalysis_v2
```

`audit_targets.py` → `prepare_review.py` → 읽기 전용 `target_student_eval.py` → `analyze.py` → `continuous_contrasts.py` → `finalize_report.py` → `verify.py` 순으로 결과를 만들었다. 최초 생성 스크립트들은 기존 결과가 있으면 거부하며 원본을 덮어쓰지 않는다. 사람 검수 준비 CSV만 최초 검수 전 선택/UI 정리 중 수정했다. 재분석 결과는 기존 측정4조건을 사용하며 추가 GPU를 실행하지 않는다.

필수 결과는 `teacher_target_audit.csv`, `threshold_distillation_comparison.csv`, `matching_failure_analysis.csv`, `analysis/phase11_summary.json`이다. 상세 paired 전환600행, threshold 제거200행, per-positive loss464행과 데이터 원본 hash는 함께 보존한다.

## 검증·한계 및 결론

`analysis/preservation_final.json`에서 Phase6–10 artifact, runtime43개, 팀 프로젝트264파일, 원래 이미지2000장, 공식4가중치, Pilot checkpoint와 target4개를 SHA256 대조했다. 비교 조건별100고유샘플/500timing행/75scene 및 strict<10m 규칙, 이미지/GT 동일성, 464/80 미검수 상태, PNG92개와 Python AST를 검사했다. UI는 실제 브라우저 조작 테스트를 수행하지 않았으며 정적 guard·데이터·이미지만 검사했다. 새 가중치 파일·학습·Git 작업은 없다. 종료 후 GPU0은15MiB/0%로 연산 프로세스가 없었다.

**현재 우선순위는 사람 검수로 Teacher target의 precision과 판정 가능 비율을 확인한 뒤, 공간 분리된 inner-val에서 NLL/KL과 mask의 효과를 분리하는 것이다.** threshold 조정과 Pilot의 개발 개선은 통계적으로 입증되지 않았으며, B128 매칭 부족의 descriptor/matcher 원인은 아직 미분리다. 기존 경량 구조는 유지됐지만 대규모 증류 확대 또는 최종 정확도 개선을 주장할 단계는 아니다.
