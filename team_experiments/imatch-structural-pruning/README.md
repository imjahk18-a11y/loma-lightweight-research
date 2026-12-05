# [Archive] iMatch R1 structural pruning ablation

UAV-VisLoc 92구간, 1020 평가걸음. DINOv2 MLP 폭 4096→3072/2048, 추가 학습 없음. 원본/25%/50% 모델 파라미터 341.5/291.2/240.8M, 전체 재생 994.8/1148.9/1085.0초. 경량화에도 항법 속도 개선 실패. 조건별 1회 실행 ID 20261119T235648009355Z. 두 pruning 조건은 하나의 ablation으로 보존.

## Provenance and scope

- Original team PR: https://github.com/yijuuuun/trone-imatch/pull/57
- Pinned source: https://github.com/yijuuuun/trone-imatch/blob/c7c46949c153fc5f419c3238cd2af65ef56f397b/results/r1-pruning-4dir/comparison.csv
- Source blob SHA: `4acaafc0da60eb25b91c4f349581c4cd45e91564`
- [Archived comparison](comparison.csv) contains the original aggregate CSV unchanged.
- This is a retrospective personal archive of previously reported team-project results, not a new experiment, not a new team-repository contribution. The original authorship and source history are preserved by reference.
- No team implementation, imagery, coordinates, weights, private data, or per-frame records are copied. For original code, settings, and logs refer to the original PR subject to its access/license conditions.
- No GPU or CPU experiment rerun was performed during this transfer. No claim of embedded-device or live-flight validation.
