# [Archive] LoMa 4 versus 8 direction paired ablation

동일 정밀도×heading pilot의 20개 샘플(19 scene). 8→4방향에서 FP32 1.964배, FP16 2.005배 가속. 성공 전환 0건, 위치 이동은 발생. 별도 정밀도 분석과 동일 pilot을 공유하며 독립 반복으로 취급하지 않는다.

## Provenance and scope

- Original team PR: https://github.com/yijuuuun/trone-imatch/pull/25
- Pinned source: https://github.com/yijuuuun/trone-imatch/blob/25115b25852e2f69c315d08ee27d34af20e306c9/week2/F/results/pilot20/heading_ablation.csv
- Source blob SHA: `3ea7114a56f08582365c5ac2bcfc1c2aa0762fd3`
- [Archived results](comparison.csv): original table unchanged.
- Retrospective personal archive of previously reported work; not a new experiment or team contribution. Original authorship preserved by reference.
- No team implementation, images, coordinates, weights or private caches copied. Original code and reproduction available by reference subject to access and rights.
- No rerun during transfer.
