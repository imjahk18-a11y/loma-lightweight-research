# [Archive] LoMa FP32 versus FP16 precision ablation

동일 20개 Oracle T1 개발 샘플의 정밀도×heading factorial pilot. 8방향 FP32→FP16 평균 1828.1→832.7ms, 4방향 930.9→415.2ms, 성공률은 각 70→65%. 한 표본 차이로 정확도 동등성 입증 아님. Heading 분석과 동일 pilot을 공유하며 독립 실행으로 중복 집계하지 않는다.

## Provenance and scope

- Original team PR: https://github.com/yijuuuun/trone-imatch/pull/25
- Pinned source: https://github.com/yijuuuun/trone-imatch/blob/25115b25852e2f69c315d08ee27d34af20e306c9/week2/F/results/pilot20/precision_comparison.csv
- Source blob SHA: `5c9d9fa162993b22d691d4b55d343c444d4e4b66`
- [Archived results](comparison.csv): original table unchanged.
- Retrospective personal archive of previously reported work; not a new experiment or team contribution. Original authorship preserved by reference.
- No team implementation, images, coordinates, weights or private caches copied. Original code and reproduction available by reference subject to access and rights.
- No rerun during transfer.
