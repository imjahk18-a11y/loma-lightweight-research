# [Archive] Kaggle pretrained model diagnostic benchmark

Tesla T4, FP32, batch1, 1738장, 3회 반복. Bearing-UAV, MEAN, Sample4Geo 완료; 해당 RUN의 iMatch는 not_completed. Bearing 평균 91.97ms, MEAN 15.50ms, Sample4Geo 38.38ms로 측정 범위가 다르며 position_ranking_valid=False. 이전 iMatch 결과와 후속 거리 계산을 통합한 팀 PR #35는 https://github.com/yijuuuun/trone-imatch/pull/35 에 있으며 별도 신규 실험으로 세지 않는다. 기존 iMatch 1738장 p50 4505.185ms와 <10m 8.975834%는 이전 실행이며 평균은 FPS 역산 근사값이다. Fine-tuning은 개인 저장소 기존 PR #1에 이미 보관되어 중복하지 않는다.

## Provenance and scope

- Original team PR: https://github.com/yijuuuun/trone-imatch/pull/33
- Pinned source: https://github.com/yijuuuun/trone-imatch/blob/329f0997589e188eb1259809ef180e79db3095af/results/kaggle_2026-11-14/run_20261114T034717155134Z/comparison.csv
- Source blob SHA: `d796d236101be19055c19e53d2845f0d60ed421f`
- Consolidated follow-up report: https://github.com/yijuuuun/trone-imatch/blob/041346041946227ebfe9ba8140c5d8ef0a5f2946/results/kaggle_2026-11-14/README.md
- [Archived results](comparison.csv): original aggregate table unchanged.
- Retrospective personal archive of previously reported work, not a new experiment or team-repository contribution. Original authorship preserved by reference.
- No team implementation, images, coordinates, weights, or private caches copied. Original code and reproduction available by reference subject to access and rights.
- No rerun during transfer.
