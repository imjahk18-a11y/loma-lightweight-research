# Phase8: B128 accuracy recovery research

[분석 보고서](REPORT.md)에 실패 비교, 재학습 없는 후보, Matching-only fine-tuning, offline score distillation, 누수 감사 및 후속 GPU 계획을 정리했다.

이번 단계는 기존 CSV 분석·CPU checkpoint inventory·ZIP 메타데이터 감사만 수행한다. 학습·새 GPU 추론·Git 작업은 수행하지 않는다. Phase6/7과 공식 가중치는 보존한다.

- 최종900개는 탐색적 분석 전용이며 새 설정 선택이나 학습에 재사용하지 않는다.
- `existing_analysis_v2/sample_pairs.csv`: 두 B128 조건별 동일900개 비교, 총1,800개의 비교 행. 고유900개를1,800개 독립 표본으로 취급하지 않는다.
- `existing_analysis_v2/group_summary.csv`: 실패 분류별 match·inlier·오차·heading 통계.
- `existing_analysis_v2/existing_stage_profile.csv`: 기존 개발100개 프로파일 재집계.
- `model_audit_v2/checkpoint_inventory.json`: 공식 가중치 hash·모듈 파라미터·학습 tensor 저장량 하한.
- `data_audit/scene_inventory.csv`: 900개 scene의 분할 후보. **NOT_FROZEN**, 비행 경로 독립성 미검증.
- `data_audit/data_audit.json`: 90K 메타데이터·historical1000 mapping 감사.
- `preservation.json`: 기존 파일 SHA256 보존 검증.

`scripts/`의 재현 명령은 REPORT에 있다. 각 분석기는 기존 출력 경로 사용을 거부한다. 초기 v1 감사는 이력으로 보존하며 보고서는 v2를 사용한다. 향상 성능·학습 peak VRAM·학습 시간은 아직 실측하지 않았다.
