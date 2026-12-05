# [Archive] MEAN and Sample4Geo GPS distance post-analysis

1738개 검색 결과의 블록 중심과 원래 UAV GPS를 WGS84 거리로 사후 채점. MEAN <10/20/32m 0.3452/2.8193/7.5949%, Sample4Geo 0.8631/3.1646/7.0196%. 새 모델 추론이 아닌 기존 결과 후속 계산이고 position_ranking_valid=False. 원본 좌표 및 per-sample 위치는 복사하지 않는다.

## Provenance and scope

- Original team PR: https://github.com/yijuuuun/trone-imatch/pull/34
- Pinned source: https://github.com/yijuuuun/trone-imatch/blob/9d891f22811847e054634092659f53acd4a83bf8/results/kaggle_2026-11-14/meter_accuracy_2026-11-15/retrieval_meter_summary.csv
- Source blob SHA: `67bb535be3331851412eef0fe3fd4822e8b48655`
- [Archived results](comparison.csv): original aggregate table unchanged.
- Retrospective personal archive of previously reported work, not a new experiment or team-repository contribution. Original authorship preserved by reference.
- No team implementation, images, coordinates, weights, or private caches copied. Original code and reproduction available by reference subject to access and rights.
- No rerun during transfer.
