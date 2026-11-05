# Phase11 사람 검수 절차 — 아직 정답 없음

현재 464개는 Teacher pseudo-positive이고, 사람 판정은 0건이다. `review_subset.csv`의 80개와 `independent_landmark_template.csv`의 40칸은 검수 준비물이다. 미입력 칸을 오대응·정답·측정값으로 집계하지 않는다. AI의 이미지 렌더 확인도 사람 정답 검수에 포함하지 않는다.

## 대상 선정과 좌표

- 실제 Phase10 학습에 사용된 citya 원본 row 0, 2400, 5400, 11400의 네 쌍만 다룬다. 기존 Teacher gate를 통과한 선택 집합이므로 전체 데이터의 Teacher 품질을 대표하지 않는다.
- 각 쌍의 confidence 순위 사분위마다 5개씩, 총 20개를 무작위 비복원 추출했다. seed는 `20261104 + original_row + quartile`이다. `stratum_population_n / stratum_review_n`을 추정 가중치로 보존했다. 신뢰도가 낮은 점도 검수한다.
- CSV 좌표는 실제 모델 입력 JPEG97을 복원한 UAV 256×256 / 지도 512×512의 **0 기반 픽셀 중심**이다. normalized 좌표에서 기존 −0.5 변환을 이미 적용했다. 화면 배율을 다시 곱하지 않는다. overview의 UAV 표시만 2배이며 CSV는 원래 크기다.
- 패치 그림은 UAV 32px / 지도 48px 영역을 각각 192px로 확대한 보조 자료다. 회색은 영상 밖이다. 판정은 전체 영상의 주변 맥락까지 확인한다.

## 사전 판정 기준

1. 서로 독립적인 두 사람이 `review.html`을 각자의 브라우저/파일에서 연다. 다른 검수자의 판정을 보지 않는다. 검수자 ID, 역할, 실제 일시, 지점 종류, 시점 차이, 반복 구조, 가림과 판정 근거를 기록한다. 실명 대신 팀 내부 검수자 ID를 사용해도 된다.
2. 기본 화면에서 Teacher 지도 위치와 confidence는 숨긴다. 주황 UAV query와 동일한 고정 지점을 양쪽에서 직접 찾아 클릭한다. Teacher 위치 공개 여부도 제출 CSV에 남긴다. overview와 patch는 Teacher를 드러내므로 독립 클릭 전에 보지 않는 것이 원칙이다.
3. 건물의 고유한 모서리, 도로의 고정된 교차점 등 양쪽에서 확실히 식별되는 점만 사용한다. 수목·그림자·이동 물체·가려진 점·반복 지붕·높이/시점 차이로 대응이 불분명한 지점은 `unverifiable`로 남긴다. H로 투영한 위치를 수작업 좌표로 사용하지 않는다.
4. `proposed_correct`: 동일 지점이라는 시각적 근거가 있고 Teacher 제안점과 사람 클릭의 거리가 **UAV와 지도 각각 ≤3 native px**이다. `proposed_incorrect`: UAV query와 같은 지점(≤3px)을 양쪽에서 식별했으나 Teacher 지도점 오차가 >3px다. UAV query 자체를 식별하지 못하면 오대응으로 단정하지 말고 `unverifiable`로 기록한다.
5. 두 사람의 클릭은 각 영상에서 ≤2px 이내이며 판정도 일치해야 합의로 취급한다. 초과·충돌 시 세 번째 사람이 원본을 다시 보고 조정한다. 가림이나 반복 구조가 남으면 최종 `unverifiable`이다. 원래 두 기록과 조정 기록을 모두 보존한다. 한 사람의 CSV는 `single_human_review_not_adjudicated`이며 최종 GT가 아니다.
6. UI는 실제 사람 검수 선언, 두 이미지 로드, 판정·근거·반복 구조 기입과 좌표 허용치를 확인한다. 판정을 자동으로 생성하지 않는다. 화면을 닫으면 메모리의 입력이 사라지므로 CSV를 자주 내려받고, 검수자별 별도 파일로 저장한다. 기존 준비 CSV를 덮어쓰지 않는다.

## 수작업 landmark subset

40개 빈 칸(쌍마다 최대 10개)에 Teacher 표시와 독립적으로 식별한 가시적 고정 지점의 좌표와 설명을 입력한다. 10개를 억지로 채우지 않는다. 두 사람 합의/조정 전에는 GT로 부르지 않는다. 이 sparse landmark 집합에 없는 Teacher 점을 틀렸다고 판정하면 안 된다. Teacher precision의 주된 표본은 위 80개 query별 검수이며, 별도 landmark는 허용 오차 및 기하 오차를 점검하는 보조 기준이다.

## 검수 후에만 가능한 통계

- 검수 가능한 항목 중 precision = weighted correct / weighted (correct + incorrect). 동시에 가시적 판정 가능 비율 = weighted (correct + incorrect) / weighted all proposals를 보고한다. 제외된 불확실 항목 수와 이유를 반드시 함께 쓴다.
- 유효 대응점 비율은 가시적·합의된 correct / 전체 proposal이며 precision과 구분한다. 불확실 항목을 모두 incorrect/correct로 놓은 보수적 범위도 제시한다. 층별 가중치 `Nh/nh`로 네 쌍의 모집단 수 차이를 반영한다. 가시 항목만 남겨 전체 precision처럼 쓰지 않는다.
- 쌍별 결과와 층화 표본의 불확실성을 함께 보고한다. 네 쌍 자체는 무작위 전체 표본이 아니므로 전체 Teacher에 대한 독립 신뢰구간 또는 독립 검증 성능이라고 주장하지 않는다.
- 실제 두 검수자 기록과 합의가 없으면 precision·유효 대응점 비율·수작업 재투영 오차는 **공란**이다. 현재 단계는 이 상태다. 사람 통계 계산기는 실행하지 않았다.

검수 완료 후에도 수작업 subset은 target 품질을 검증하는 용도다. 기존 citya 개발 100쌍에서 관찰한 개선을 독립 테스트 성능으로 바꾸지 않는다. cityb와 과거 Singapore는 열지 않는다.
