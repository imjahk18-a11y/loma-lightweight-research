# [Archive] iMatch R1 map feature cache and prediction parity

UAV-VisLoc 92구간, 1,112프레임, 1,020 평가걸음. 4방향·inlier 15 조기종료·VIO seed 2026. 전체 951.87→660.11초, 지도 특징 추출 2883→1112회. 최종 오차 중앙값 21.2m 유지, 원본 보고서상 시간 이외 걸음별 기록 모두 일치. 같은 세션 조건당 1회. 실행 ID 20261120T043958325213Z. 프레임 간 캐시는 별도 미검증 후보.

## Provenance and scope

- Original team PR: https://github.com/yijuuuun/trone-imatch/pull/59
- Pinned source: https://github.com/yijuuuun/trone-imatch/blob/2db021a7d7310e9b734fcd7f62028f08b378f949/results/r1-map-cache-4dir/comparison.csv
- Source blob SHA: `fee3598999a414e6cfa3d97948aacd784e1d1499`
- [Archived comparison](comparison.csv) contains the original aggregate CSV unchanged.
- This is a retrospective personal archive of previously reported team-project results, not a new experiment, not a new team-repository contribution. The original authorship and source history are preserved by reference.
- No team implementation, imagery, coordinates, weights, private data, or per-frame records are copied. For original code, settings, and logs refer to the original PR subject to its access/license conditions.
- No GPU or CPU experiment rerun was performed during this transfer. No claim of embedded-device or live-flight validation.
