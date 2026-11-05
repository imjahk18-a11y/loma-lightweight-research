# Reproducing archived results

## 1. 재현 수준

| 작업 | 이 Export만으로 가능? | 외부 필요 사항 |
|---|---|---|
|저장된 Singapore/citya 통계 재계산|가능, CPU Python 환경 필요|core packages|
|Adapter/loss/cache/review 단위검사|가능, CPU|core packages + torch|
|검수 HTML/판정 기능|코드 포함; 영상은 제외|권한 있는 원본 ZIP에서8개 영상 로컬 복원|
|Singapore k/GT/영상 재구성|manifest·복구도구 포함|원본 ZIP, OpenCV4.12.0; 출력 JPEG SHA 검증|
|Full/B128 GPU smoke·새 timing|조건부 가능|권한 있는 팀 `imatch` checkout, 공식 VisMatch/LoMa, weights, dataset|
|과거 Pilot 추론|기존 Pilot weight 미포함|자체20step 재학습 또는 권한 있는 별도 보관본 필요|
|Phase12 NLL/KL 새 학습|이번 범위에서 실행 불가|사람 검수·새 QC·분할/순서 동결·추가 학습 허용 필요|

GPU inference/학습을 이번 Export 작업에서 다시 실행하지 않았다. 기존 연구 Python 환경을 사용해 CPU 검사를 수행했다. `requirements-core.txt`와 `requirements-gpu.txt`는 관측한 버전 목록이며 새로운 빈 환경 전체 설치를 검증했다는 뜻이 아니다. VisMatch는 다양한 선택적 모델의 의존성도 선언하므로 공통 분석 목적만으로 모든 GPU 의존성을 설치할 필요는 없다.

## 2. CPU: 모델/데이터 없이 통계 및 단위검사

Python3.11, numpy2.2.6/scipy1.15.3/pandas2.2.3, torch2.8.0, OpenCV4.12.0, Pillow12.0.0 환경에서:

```bash
python -B tools/prepare_workspace.py --work .reproduce/offline
python -B tools/run_cpu_checks.py --work .reproduce/offline --out .reproduce/cpu_checks
python -B tools/reanalyze_results.py --work .reproduce/offline --out .reproduce/reanalysis
```

`run_cpu_checks`는6개 독립 프로세스에서60개 검사를 실행한다. 원래 runtime 절대경로와 source hash 동등성을 요구하는4개 검사는 포함하되 이 offline suite에서는 제외했다. 원본 보존 검사는 별도의 SHA 검증으로 수행한다. Phase6 statistics의 source-identity callback은 **archive script hash만** 기록하도록 연결했다. 통계나 추론 알고리즘을 변경하지 않았고, 이를 과거 GPU runtime 재인증으로 해석하지 않는다.

재계산은 Phase7 Singapore900개 표와 Phase11 citya2×2 표의 모든 필드를 저장된 CSV와 비교한다. Phase11 분석에는 Teacher/descriptor tensor cache가 아니라 이미 저장된 대응점 진단 JSONL만 필요하다. 분석 출력은 새 디렉터리만 사용한다.

## 3. 외부 데이터 준비

원본 ZIP은 [공식 배포](https://huggingface.co/datasets/HaoyZhou/bearinguav)에서 사용 권한을 확인해 준비한다. 원본 이미지를 이 저장소에 복사하지 않는다. 공개 데이터 카드에 다운로드 가능하다는 사실을 제3자 위성영상 재배포 허가로 해석하지 않는다.

```bash
ZIP=/path/to/Bearing_UAV_90K.zip

# 원본 source row와 k 매핑, GT를 유지하고1,000개만 복구
python -B tools/restore_singapore.py --zip "$ZIP" \
  --out .local/singapore --limit 1000

# 처음에는5개만 검증 가능. samples.csv는 원래1000행을 유지하며 영상만부분복구됨.
# python -B tools/restore_singapore.py --zip "$ZIP" --out .local/singapore_smoke --limit 5
```

복구도구는 source JPG와 최종 JPEG의 저장된 SHA를 검사한다. k·GT를 새로 생성하지 않는다. 원래 harness export는 없어 **그 원본과의 픽셀 동일성은 미검증**이다. 여기서 인증하는 것은 Phase6~12에서 사용한 Method-B 재구성 bytes다. `datasets/singapore/export_provenance.json`의 당시 미확인 상태 필드도 역사적 기록으로 보존했다.

citya manifest는 `phase9/data_v2/`와 보완100개 `phase10/data_unique100/`에 있다. `data_v1`과 Phase10 `runs/`의 초기중복 코호트는 감사 기록이며 최종 비교에 섞지 않는다. cityb `test_locked.csv`는 분할 metadata일 뿐 모델 평가 허용이 아니다.

## 4. 공식 모델 가중치

다운로드 주소와 SHA256은 `configs/weights.expected.json`에 있다. Full, B128뿐 아니라 초기화가 요구하는 DaD/DINOv2도 구분했다. 완전한 strict 모델 state를 로드하며 임의 초기화된 descriptor로 실험하지 않는다. 이 단계는 로컬에서 **파일 확인만** 한다.

```bash
python -B tools/check_weights.py \
  --full-cache /path/to/official-weight-cache \
  --b128-cache /path/to/B128-weight-cache
```

다운로드는 JSON의 공식 URL을 사용하고 기존 파일을 덮어쓰지 않는다. [LoMa release](https://github.com/davnords/storage/releases/tag/loma), [DaD](https://github.com/Parskatt/dad), [DINOv2](https://github.com/facebookresearch/dinov2)의 이용 조건을 각각 확인한다. Python 환경이나 tensor/model cache를 Git에 넣지 않는다.

## 5. 권한 있는 외부 코드 연결 및 새 GPU run

`imatch.geometry`, `imatch.metrics`, `imatch`의 다른 소스가 팀 checkout에 필요하다. 이 코드의 standalone 재배포 라이선스를 찾지 못해 Export에서 제외했다. 사용 권한 있는 checkout의 경로를 인자로 넘기며, 이 도구가 해당 checkout을 수정하지는 않는다.

```bash
python -B tools/prepare_workspace.py \
  --work .reproduce/gpu_v1 \
  --reference-project /path/to/authorized-team-checkout \
  --reference-experiment /path/to/authorized-team-checkout/experiments/2026-11-06_scale_ransac \
  --original-e3e4-project /path/to/authorized-original-e3e4-project \
  --singapore-data "$PWD/.local/singapore" \
  --dataset-zip "$ZIP" \
  --weights-cache /path/to/official-weight-cache \
  --b128-weights-cache /path/to/B128-weight-cache \
  --vismatch-root /path/to/site-packages/vismatch \
  --freeze-new-runtime

cd .reproduce/gpu_v1
python -B scripts/run_matrix.py --phase smoke --out runs/reproduction_smoke_v1 --gpu 0
```

`prepare_workspace`는 `phase9/common.py`의 ZIP 위치 해석 한 줄만 일반화한다. 영상·기하·통계 알고리즘은 바꾸지 않는다. `--freeze-new-runtime`은 새 source/config hash를 기록하고, 당시 freeze는 repository와 `historical_provenance/`에 남긴다. 과거 측정 기록을 새로운 runtime에서 생성한 것처럼 바꾸지 않는다. 원본 보존 검사 스크립트 중 private 환경 전체를 요구하는 것은 이동본에서 그대로 통과한다고 주장하지 않는다.

향후 GPU 자원 사용을 허용받고 smoke가 통과한 경우에만 새 출력 경로로 개발/최종 재현을 진행한다:

```bash
python -B scripts/run_matrix.py --phase development --out runs/reproduction_dev_v1 --gpu 0

# 기존 조건을 그대로 재현할 경우만. final을 보고 새로운 설정을 튜닝하지 않는다.
python -B scripts/run_matrix.py --phase final --out runs/reproduction_final_v1 --gpu 0 \
  --freeze analysis/reproduction_freeze.json --execute-final
```

원본 연구에 사용한 이미 알려진 평가셋의 재실행이며 새 독립 테스트가 아니다. Runner는 다른 compute process가 있는 GPU를 거부하고 OOM/실패 결과를 보존한다. 본학습/장시간 실험은 자동으로 시작하지 않는다.

## 6. 수작업 검수 UI

```bash
# archive 영상 대신 로컬에서8개 영상 복원. 대응점 판정은 만들지 않음.
python -B tools/restore_review_images.py --work .reproduce/offline --zip "$ZIP"
python -m http.server 8765 --bind 127.0.0.1 \
  --directory .reproduce/offline/phase12/annotations
```

브라우저에서 `http://127.0.0.1:8765/review.html`. Remote SSH는 localhost port-forward를 사용한다. 실제 사람이 내보낸 파일은 local workspace에만 저장하고 원본 미검수 metadata와 구분한다. 불확실함은 `Uncertain`으로 보존한다. 두 독립 검수와 실제 조정 전에는 precision을 계산하지 않는다.

```bash
# 아직 사람 파일이 없을 때: 모든 precision 공란인지 확인
python -B .reproduce/offline/phase12/scripts/analyze_reviews.py --out .reproduce/no_human_review

# 실제 두 사람 검수가 끝난 뒤에만 사용
python -B .reproduce/offline/phase12/scripts/analyze_reviews.py \
  --reviews /path/to/actual_reviewer1.json --reviews /path/to/actual_reviewer2.json \
  --out .reproduce/review_qc_v1
```

Phase10 target/Pilot caches는 제외했으므로 target 생성과학습을 재실행하려면 **새 실험 workspace·새 target gate/검토·추가 학습 허용**이 필요하다. 역사적 승인 JSON을 새로운 pseudo-label의 승인으로 재사용하지 않는다. Phase12의 세 loss config는 계속 `execution_permitted=false`다.

## 7. 향후 개인 Private remote 연결

이 작업은 로컬 초기 커밋까지만 수행한다. 원격은 아직 없고 URL을 추측하지 않는다.

```bash
# 실제 개인 저장소를 Private로 준비한 후 값 지정
PRIVATE_REPO_URL='여기에_실제_개인_Private_저장소_URL'
git remote add origin "$PRIVATE_REPO_URL"
git remote -v
# GitHub에서 owner와 Private visibility를 확인한 뒤
git push --set-upstream origin main
```

팀 저장소에 push하지 않는다. Force push·자동 PR·자동 merge는 사용하지 않는다. clone/원격 생성도 이번 작업에서는 하지 않았다.
