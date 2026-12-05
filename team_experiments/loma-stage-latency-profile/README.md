# [Archive] LoMa feature and transformer stage latency profiling

6조건별 5개 샘플의 별도 stage profiling. feature extraction, transformer, MAGSAC 및 profile end-to-end 시간 측정. FP32/8에서 feature wall 약 1450~1541ms, FP16/4에서 약 329~360ms. 프로파일링 측정은 전체 20샘플 일반 latency와 구분하며 임베디드 성능이 아니다.

## Provenance and scope

- Original team PR: https://github.com/yijuuuun/trone-imatch/pull/25
- Pinned source: https://github.com/yijuuuun/trone-imatch/blob/25115b25852e2f69c315d08ee27d34af20e306c9/week2/F/results/pilot20/latency_breakdown.csv
- Source blob SHA: `798ed0d2c20f28e2423de1d98cbfe18910c4c157`
- [Archived results](comparison.csv): original table unchanged.
- Retrospective personal archive of previously reported work; not a new experiment or team contribution. Original authorship preserved by reference.
- No team implementation, images, coordinates, weights or private caches copied. Original code and reproduction available by reference subject to access and rights.
- No rerun during transfer.
