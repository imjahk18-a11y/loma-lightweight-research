# Phase12 — Teacher Target 검수·Mask·Loss Ablation 준비

검수 도구와 실제 사람 레이블 분석기, Mask 비교 및 손실 비교 설계를 준비했다. **사람 검수는 아직 0건이며 Teacher precision과 정확도 개선은 미측정이다. 실제 학습·GPU 추론·Git 작업은 하지 않았다.** 기존 Phase6–11, 공식 가중치와 Pilot checkpoint를 유지했다.

## 1. 기존80개 후보의 대표성

기존80개는 최종 Teacher pseudo-positive464개 안에서 pair별 confidence 순위 사분위마다5개씩 뽑은 표본이다. 따라서 confidence 범위는 층화했지만 모든 후보가 기하 통과점이다. 이 표본만으로 MAGSAC 탈락점 precision을 비교할 수 없다.

| 원본 row | 최종 기하 통과 모집단 | 기존 검수 표본 | 추가 패널 표본 |
| --- | ---: | ---: | ---: |
| 0 | 195 | 20 | 64 |
| 2400 | 151 | 20 | 63 |
| 5400 | 88 | 20 | 58 |
| 11400 | 30 | 20 | 36 |

pair당20개를 가중치 없이 합치면 작은 pair11400이 과대표집된다. `legacy80.csv`에 기존 `Nh/nh` 가중치를 유지했다. 이 표본은 네 pair의464개에 대한 조건부 평가용이며 전체 도시를 대표하지 않는다. 네 pair 자체가 과거 Teacher·기하·중심 GT gate로 선택됐다는 편향도 남는다.

공간적 대표성도 완전하지 않다. pair별4×4 셀을 합산하면 기존80개는 모집단의 UAV54개 점유 셀 중40개, 지도27개 중22개에 후보가 있다. 이는 점유 셀 포함 여부이지 위치 정확도나 지상 면적 커버리지 통계가 아니다.

## 2. 추가 검수 패널

기존 네 pair의 저장된 Teacher similarity를 CPU에서 읽어, **confidence>0.1인 row-best 후보2001개**를 구성했다. 원래 Teacher와 동일한 bounds·mutual·MAGSAC 절차를 재계산했고 저장된 H와 최종464개 집합이 일치함을 확인했다. 원본 가중치나 모델을 실행하지 않았다.

- 추가 표본은 `(pair, 최종 기하 통과 여부, confidence 구간, UAV2×2 영역)`별 최대2개씩 무작위 비복원 추출한221개다. 구간은[0.1,0.3),[0.3,0.5),[0.5,0.8),[0.8,1.0], 실제 후보는 엄격히>0.1이다. 정렬된 층마다 seed20261112+층번호를 사용했다. 새 선정에 위치 GT·성공 여부는 사용하지 않았다.
- 추가 패널221개는 MAGSAC inlier109 / outlier88 / 미제출24개를 포함한다. 비-mutual 후보는 원래 MAGSAC에 들어가지 않아 False가 아니라 **not evaluated**다. 역방향3px 검사까지 통과한 최종 geometry와 MAGSAC raw mask도 구분했다.
- 기존80개와22개가 겹치므로 고유 검수 작업은 **279개**다. 같은 점은 한 번 검수해도 되지만 두 패널의 모집단과 가중치는 별도다. 단순히301개를 합산하거나 겹친 점을 두 번 집계하지 않는다.
- 추가 패널은 UAV62개 점유4×4 셀 중57개, 지도33개 중29개를 포함한다. 모든 미세 영역을 빠짐없이 커버한 것은 아니다. 모든 후보의 추출확률은 양수이며 알려진 층화가중치를 보존했다.
- 낮은 confidence≤0.1, 다른 pair·장면의 품질은 검증하지 못한다. 전체 Teacher로 확장하려면 이후 새로운 citya 학습 scene의 QC 표본이 더 필요하다. 이번에는 새 이미지 쌍의 GPU Target을 생성하지 않았다.

자료는 `analysis/representativeness.csv`, `spatial_coverage4x4.csv`, `preparation.json`과 `annotations/` manifest에 있다. 기하 통과율과 사람 precision을 같은 지표로 쓰지 않는다.

## 3. 실제 사람이 검수하는 방법

기존 `phase11/annotations/review.html`은 변경하지 않았다. 새 기능은 [Phase12 검수 화면](annotations/review.html)에 구현했고, 원래8장의 citya 입력 PNG는 symlink로 재사용한다. 대용량 데이터·가중치를 복사하지 않았다.

기능: 원본 모델 입력 링크, native keypoint 좌표/인덱스, UAV·지도 확대2/4/8/16배, Teacher confidence·mutual·MAGSAC·최종 geometry 표시, Correct/Incorrect/Uncertain, 검수자 ID/역할/실제 시점/근거 저장, CSV·JSON 내보내기, ID별 로컬 초안 및 본인 JSON 이어하기. Teacher 지도점과 confidence는 기본적으로 가리며 공개 여부를 기록한다. pending 항목에는 레이블이 없고 내보내지도 않는다.

Remote-SSH에서는 아래처럼 **annotations 디렉터리만** 로컬 바인드로 제공할 수 있다. VS Code의 Ports에서8765를 전달한 뒤 브라우저로 `http://127.0.0.1:8765/review.html`을 연다. 이 서버는 이번 작업에서 상시 실행하지 않았다.

```bash
cd @RESEARCH_ROOT@
P=@PYTHON@
"$P" -m http.server 8765 --bind 127.0.0.1 --directory phase12/annotations
```

자세한 [검수 기준](annotations/PROTOCOL.md)을 먼저 읽는다. 실제 두 사람은 서로 독립적으로 같은 후보를 확인하고 다른 사람의 파일을 보지 않는다. 두 기록의 좌표는 각 영상≤2px, 판정도 일치해야 합의된다. 다르면 실제 제3자 조정을 요구한다. Correct는 Teacher와 사람이 식별한 동일 지점의 거리가 UAV·지도 각각≤3 native px이고, Incorrect는 같은 UAV query를 식별했으나 지도 오차>3px인 경우다. 불확실·가림·반복 패턴은 Uncertain으로 보존한다.

사람이 내려받은 파일은 `phase12/human_reviews/`에 검수자별로 보관한다. 브라우저 localStorage는 팀 공유 저장소가 아니므로 반드시 내보내야 한다. 코드가 검수자의 자가 선언을 넘어 실제 사람의 신원을 보증하는 것은 아니다.

## 4. 사람 레이블 품질 분석 실행기

```bash
# 실제 사람이 내려받은 두 파일이 준비된 이후에만 실행한다.
CUDA_VISIBLE_DEVICES='' "$P" -B phase12/scripts/analyze_reviews.py \
  --reviews phase12/human_reviews/reviewer1.json \
  --reviews phase12/human_reviews/reviewer2.json \
  --out phase12/analysis/human_qc_v1

# 충돌을 직접 확인한 제3자의 파일이 있으면 --reviews를 한 번 더 추가한다.
# 기존 Phase11 실제 CSV의 decision alias도 읽을 수 있다.
```

분석기는 실제 사람 선언·ID·역할·시점·가시성·좌표·3px 기준을 검사한다. 단일 검수자·충돌·미입력은 최종 레이블로 만들지 않는다. 같은 ID의 충돌한 중복 export도 자동으로 최신 선택하지 않는다. 완결되지 않은 항목은 `pending_conflicts.json`에 남는다. 새 출력 경로만 사용하며 기존 결과를 덮어쓰지 않는다.

`quality_by_group.csv`는 전체/쌍별/confidence/MAGSAC 여부/UAV·지도 공간 영역별로 표본수, 최종 판정수, Correct/Incorrect/Uncertain, 미검수 수, precision과 CI, 반복 패턴 오류 비율을 출력한다. `human_consensus.csv`, `scope.json`, `mask_comparison.csv`도 생성한다.

- precision = Correct/(Correct+Incorrect). Uncertain과 미검수는 negative가 아니다. Uncertain 비율·유효 Correct 비율·판정 가능한 비율을 함께 보고해야 한다.
- 원 표본과 추가 패널을 각각 층화가중치로 분석한다. 부분 검수는 응답 편향이 남는 기술 통계이며 완성된 패널의 대표 추정치처럼 사용하지 않는다.
- 표본수와 unweighted Wilson95%, 가중 precision/Kish 유효표본 Wilson95%를 제공한다. 이 CI는 pair·공간 상관을 반영하지 못하는 **근사 민감도 지표**이며 전체 도시의 독립 precision CI가 아니다. 반복 패턴 오류 비율은 사람이 틀렸다고 확인한 점 중 반복 구조 표시가 있는 비율이며 원인 확증이 아니다.
- 실제 레이블이 없으면 precision·오답 포함률·Uncertain 비율 등 사람 품질 지표는 공란이다. 현재 `analysis/pending_review/`가 이 상태다. 미검수100%는 작업 상태이며 Teacher의 Uncertain 비율이나 오류율이 아니다.

현재는 아래 명령만 CPU로 실행해 사람 판정이 없을 때 precision을 만들지 않는 동작을 확인했다.

```bash
CUDA_VISIBLE_DEVICES='' "$P" -B phase12/scripts/analyze_reviews.py \
  --out phase12/analysis/pending_review
```

## 5. Target Mask 비교 준비

| 전략 | 정의 | 선택된 pseudo 후보 수 | 사람 오답 포함률 | 사람 Uncertain 비율 |
| --- | --- | ---: | --- | --- |
| A | row-best confidence>0.1 + 기존 영상 bounds | 2001 | | |
| B | A + mutual | 1395 | | |
| C | B + 기존 MAGSAC/역방향 consistency | 464 | | |
| D | C + 검수로 보정한 confidence-bin mask | | | |

A/B/C는 후보 selector이며 GT-positive 레이블이 아니다. 선택되지 않은 점도 자동 negative가 아니다. D는 실제 사람 검수 후에만 보정할 수 있도록 비워 뒀다. `configs/calibration_template.json`은 미동결 빈 설계다.

`analyze_reviews.py --calibration <frozen_rule.json>`은 실제 사람 export SHA256, 보정에 사용한 pair ID, 동결 여부 및 허용 confidence bin을 요구한다. D의 사람 품질 평가는 그 보정 pair를 통째로 제외한 다른 pair에서만 계산한다. 같은 네 pair로 보정한 rule을 전체 Teacher에서 일반화됐다고 부르지 않는다. 새로운 scene으로 검증하기 전 D가 우수하다는 결론을 내리지 않는다. 현재 보정 fitting이나 rule 선택은 하지 않았다.

## 6. NLL / KL Ablation 설계와 안전한 loss

`configs/nll_only.json`, `kl_only.json`, `nll_kl.json`에 통제 설정을 작성했다. 모두 **execution_permitted=false**다. 학습 실행기는 추가하지 않았다.

- 동일한 공식 B128 초기 checkpoint와 keypoint/input/preprocessing을 사용한다. 기존 Pilot을 초기값으로 쓰지 않는다. 전체31,784,303 / Transformer-only11,255,040 parameter를 유지하고 Detector·Descriptor·projection·posenc·head·나머지 buffer를 동결한다. 기존 `phase9/adapter.py`를 참조하며 원본 wrapper를 수정하지 않는다.
- 공통 초안: batch1, FP32(no AMP/TF32), AdamW lr1e−5/WD0.01/clip1.0, seed20261112, 같은 데이터 순서·최대24개 새 scene의 학습 pair·고정100steps를 비교한다. NLL 가중치0.1 / KL1.0 / temperature1을 손실별로 동일하게 유지한다. 계수는 기존 Pilot의 참고값이며 새롭게 최적화한 것이 아니다.
- 공통 fixed-step checkpoint를 주 비교로 삼고20step 검증·patience3의 조기 선택 결과는 부 비교로 둔다. 실제 GPU 실행 전에 subset·순서·target mask hash와 주/부 프로토콜을 확정해야 한다. 현재 해당 hash는 공란이다.
- `scripts/losses.py`의 hard NLL은 **검수된 Correct와 Incorrect cell만** 분모에 넣는다. 미검수 cell을 암묵적 hard negative로 쓰지 않는다. KL도 QC 승인 support 내부에서 Teacher/Student 분포를 다시 정규화하며 Teacher는 detach한다. 전체 Teacher 출력을 무조건 정답으로 사용하지 않는다.
- **중요한 신호 부족:** 현재 row-best 검수에서는 같은 query의 확정된 대안 negative가 없을 수 있다. positive 하나뿐이면 해당 NLL 방향은0이며 정보 없는 batch는 skip한다. 이 경우 같은 query의 대안 대응점 추가 검수 또는 품질 검증된 soft support가 필요하다. 이를 미검수 negative로 채워 학습량을 부풀리지 않는다.
- 모델/학습은 실행하지 않았으며 합성 작은 CPU tensor에서만 unknown gradient=0, Teacher detach, empty-mask skip 및 손실별 분리를 검사했다. 이 검사는 실제 학습 성공을 의미하지 않는다.

## 7. 공간 분리 및 누수 점검

개발 구역 내부에 완충 영역을 두고 metadata manifest를 만들었다. 새로운 이미지 추출이나 학습은 없다.

| 용도 | 구역 | metadata 후보 행 / scene |
| --- | --- | ---: |
| 학습 자격 후보 | 원래 train x0..3, 기존 QC/Pilot scene 제외 | 5700 / 57 |
| 개발 설정 검토 | dev x10 | 1500 / 15 |
| 제외 buffer | dev x11..12 | 3000 / 30 |
| 개발 inner-validation | dev x13..14 | 3000 / 30 |

원래 train/dev 완충 x8..9도 유지했다. 서로 다른 역할 간 sample·scene·source-family ID 중복은0이다. GT heading과 위치 정답은 새 eligibility manifest에 넣지 않았다. 그러나 비행 경로 및 pixel near-duplicate 검사는 미완료다. 이전 개발100개는 모든 개발 scene에 걸쳐 있었으므로 이 inner-validation도 과거 관찰된 지역이다. 학습 설정의 내부 선택용으로만 사용하고 새 독립 평가·확증 성능이라고 주장하지 않는다.

5700행은 metadata 자격 목록이며 전체 학습 지시가 아니다. 실제 학습 pair는 아직0개 준비됐고, 계획 초안도 새24개 scene 이하의 소규모 검증부터다. 전체12000쌍 학습은 하지 않으며 cityb와 과거 Singapore도 사용하지 않는다.

## 8. 다음 GPU 학습의 필수 조건 및 경량 구조 유지

1. 실제 두 사람 검수와 충돌 조정이 완료되어야 한다. 판정 가능 비율과 precision의 불확실성을 확인하고 mask 채택 기준을 새 training QC에서 사전 동결한다.
2. 기존 네 pair와 다른 학습 scene에서 충분한 신뢰 target, informative NLL 대안 또는 승인된 KL support를 확보해야 한다. 현재 0개이므로 학습할 수 없다.
3. 공간 분할뿐 아니라 near-duplicate/비행 경로를 점검하고, 동일한 pair 순서·target mask·inner-validation subset·loss 계수·budget hash를 세 조건에 고정한다.
4. 실제 학습을 허용하는 후속 요청과 GPU 자원 점검 이후에만 실행한다. Peak VRAM/step 및 전체 시간/동결 상태를 기록하고 같은 조건에서 Student를 재평가한다.

학습은 Transformer weight만 바꾸고 inference 모듈이나 parameter를 추가하지 않는다. Teacher·검수·calibration은 오프라인에서만 사용한다. Student의31.78M 구조를 유지하되 **속도 유지 여부는 추후 같은 GPU·동일 입력의 동기화 benchmark로 다시 확인**해야 한다. 이번 단계에서 새로운 정확도·latency 개선을 측정한 것은 아니다.

## 검증 및 주요 파일

- 합성 CPU 단위검사20개 통과: 검수자/시점/좌표/합의, Uncertain 분리, unknown-gradient 차단, 손실 ablation 등. 실제 사람 통계로 저장하지 않았다.
- VS Code에 기존 설치된 Node로 생성된 UI의 JavaScript 구문 및 메모리 DOM의 load/save/사람 확인/Uncertain/이동 로직을 검사했다. 실제 브라우저 렌더·사람 검수 완료를 주장하지 않는다.
- `scripts/verify.py`로 Phase6–11 및 runtime·팀 프로젝트·공식/Pilot hash, 표본과 층화가중치, blank precision, disabled 학습 설정을 확인했다. 결과는 `analysis/verification.json`에 있다.
- 재현용 스크립트: `prepare.py`(CPU Teacher cache/MAGSAC/표본) → `design.py`(UI/분할/config) → `analyze_reviews.py`(실제 검수 이후). 최초 생성 스크립트는 기존 파일이 있으면 거부한다. 기존 출력에 그대로 반복 실행하지 않는다.
- 최종 안내: `analysis/phase12_summary.json`, `analysis/preparation.json`, `analysis/split_audit.json`, `analysis/ablation_readiness.json`, `analysis/pending_review/`.

현 단계의 우선순위는 실제279개 고유 후보의 독립 검수와 target 신뢰성 확인이다. 정답 검수 없이 학습량을 늘리거나 Teacher precision·B128 정확도 개선을 만들어 보고하지 않는다.
