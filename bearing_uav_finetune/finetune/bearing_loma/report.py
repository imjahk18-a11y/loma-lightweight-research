"""Render only measured artifacts; never import historical project results."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import binomtest
from .common import HERE,dump,sha

def readcsv(p):
    with Path(p).open() as f:return list(csv.DictReader(f))

def main(a):
    art=Path(a.artifacts);test=art/'test_gpu_128_v1';train=art/'train_gpu_128_v1';labels=art/'labels_gpu_128_v1'
    compare=readcsv(test/'comparison.csv');run=json.loads((test/'run.json').read_text());best=json.loads((train/'best.json').read_text())
    lr=json.loads((labels/'index.json').read_text())['records'];approved=[r for r in lr if 'artifact'in r]
    public=readcsv(test/'public_loma_b.csv');ft=readcsv(test/'bearing_finetuned.csv')
    assert [r['id'] for r in public]==[r['id'] for r in ft]
    ok=lambda rs:np.array([r['success_under10m']=='True' for r in rs])
    x,y=ok(public),ok(ft);wins=int((~x&y).sum());losses=int((x&~y).sum())
    p=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.
    paired=dict(n=len(x),finetuned_only_success=wins,public_only_success=losses,
                paired_mcnemar_exact_p=p,delta_percentage_points=float((y.mean()-x.mean())*100))
    dump(test/'paired_comparison.json',paired)
    before=json.loads((train/'fixed_cohort_loss_before.json').read_text());after=json.loads((train/'fixed_cohort_loss_after.json').read_text())
    initial=json.loads((train/'validation_initial.json').read_text())
    val=[json.loads(s) for s in (train/'validation.jsonl').read_text().splitlines()]
    selected=next(r for r in val if r['step']==best['step'])['summary']
    params=json.loads((train/'parameters.json').read_text());total=sum(r['numel'] for r in params);nt=sum(r['numel'] for r in params if r['trainable'])
    verified=json.loads((art/'verification_gpu_v1.json').read_text())
    f=lambda r,k:f'{float(r[k]):.3f}'
    pct=lambda r,k:f'{100*float(r[k]):.2f}%'
    lines=['# 실제 실행 결과 (2026-11-13, Asia/Seoul)','',
           '**제한 데이터 미세조정 및 독립 도시 표본 비교를 실제 실행했다. 전체 90K 학습이나 45K test 전수 평가는 아니다.**',
           '',f'학습 도시 128개 공간 그룹을 사전 선택해 {len(approved)}쌍({dict(Counter(r["city"] for r in approved))}), {sum(r["n_labels"] for r in approved):,}개 pseudo 대응점을 승인했다. teacher는 고정 공개 LoMa-B다. 감독 신호는 기하 검증된 pseudo-label이며 실제 3D GT가 아니다.',
           '',f'4쌍·20-step 파일럿 후 60쌍·200 optimizer steps로 확대했다. gradient accumulation=4이므로 800 pair presentations다. detector/descriptor와 처음 8개 transformer를 동결하고 마지막 transformer/head {nt:,}개 파라미터를 학습했다. 전체 {total:,}, 동결 {total-nt:,}개. 이름별 목록은 `artifacts/train_gpu_128_v1/parameters.json`에 있다.',
           '',f'고정 학습 cohort 평균 loss: 시작 {np.mean([r["loss"] for r in before]):.6f} → step200 {np.mean([r["loss"] for r in after]):.6f}. 선택 checkpoint(step{best["step"]}) loss {verified["selected_checkpoint_fixed_cohort_mean_loss"]:.6f}. 이는 teacher-label 학습 여부이며 독립 GT 정확도 지표가 아니다.',
           '',f'checkpoint는 validation 64장(도시별 32)의 raw <10m 성공률, 동률 시 raw 평균 오차로 선택했다. 공개 모델 validation 성공률 {initial["success_under10m"]*100:.2f}%, 선택 step{best["step"]} {selected["success_under10m"]*100:.2f}%, raw 평균 {selected["raw_mean_m"]:.3f}m. test 결과로 재선택하지 않았다.',
           '',f'선택 checkpoint: `{best["checkpoint"]}`  ',f'SHA256: `{run["checkpoint_sha256"]}`','',
           '## 같은 시험 표본의 주 비교','',
           'Singapore/SF 각 64장, 서로 다른 공간 그룹에서 한 장씩 선택한 총 128장. 같은 seed로 평가 전에 samples.csv를 고정했다. UAV 256px / map 512px, 512 keypoints, 8방향·inlier>=15 조기 종료, MAGSAC 3px/2000/.995, RTX A6000 1개, FP32, batch=1. 각 모델 2회 warmup 후 모든 표본 전후 CUDA synchronize를 적용했다. 두 모델 모두 완전히 동일한 iMatch 경로다. 정답 coarse block 제공 조건이며 GPS 중심 crop이나 도시 전체 retrieval 평가가 아니다.','',
           '| 모델 | 도시 | n | <10m 성공률 | raw 평균 m | raw 중앙 m | pose 미출력 실패율 | heading 평균 ° | heading 유효율 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in compare:
        lines.append(f'| {r["model"]} | {r["city"]} | {r["n"]} | {pct(r,"success_under10m")} | {f(r,"raw_mean_m")} | {f(r,"raw_median_m")} | {pct(r,"failure_rate")} | {f(r,"heading_mean_deg")} | {pct(r,"heading_valid_rate")} |')
    lines += ['', '| 모델 (전체 128장) | 대응점 평균 | inlier 평균 | 각도 평균 | 시간 평균 s | p50 s | p95 s | heading 중앙 ° |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in compare:
        if r['city']=='ALL':lines.append(f'| {r["model"]} | {f(r,"mean_matches")} | {f(r,"mean_inliers")} | {f(r,"mean_angles")} | {f(r,"latency_mean_s")} | {f(r,"latency_p50_s")} | {f(r,"latency_p95_s")} | {f(r,"heading_median_deg")} |')
    lines += ['',f'짝지은 성공률 변화: **{paired["delta_percentage_points"]:+.2f}%p**. 미세조정 모델만 성공 {wins}, 공개 모델만 성공 {losses}, McNemar exact p={p:.4g}. 표본 128장의 관측 결과로, 통계적 일반화나 전체 45K 성능을 보장하지 않는다.','',
              '**판정: 10m 미만 성공률 개선은 확인되지 않았다.** raw 평균/중앙 위치 오차는 소폭 줄었지만 평균 heading 오차와 추론 시간은 악화되었다. 이 결과로 공개 모델을 미세조정 모델로 교체할 근거는 부족하다. 기존 기본 LoMa 경로는 유지했다.','',
              '## 기존 평가 규칙과 분리','',
              '| 모델 (전체) | legacy clip/중앙대체 평균 m | legacy 중앙 m | legacy 범위초과/미출력 실패율 | raw 유효표본만 평균 m |',
              '|---|---:|---:|---:|---:|']
    for r in compare:
        if r['city']=='ALL':lines.append(f'| {r["model"]} | {f(r,"legacy_clip_center_mean_m")} | {f(r,"legacy_clip_center_median_m")} | {pct(r,"legacy_failure_rate")} | {f(r,"valid_only_mean_m")} |')
    lines += ['', 'raw 미출력은 Infinity로 전체 분모에 남기며 성공=false다. 위 raw 평균/중앙값도 실패를 제거하지 않는다. heading 오차는 유효 heading에서 계산하고 유효율은 전체 분모다. latency는 파일 decode/weight load를 제외하고 전체 회전·특징·매칭·기하·pose를 포함한다. validation cache의 시간을 이 표에 사용하지 않았다. CSV에 모든 표본 원시 예측과 오차가 있다.','',
              '## 실제 검증과 산출물','',
              '- `artifacts/splits_v1/`: 고정 24K train / 9K validation / 12K buffer / 45K test manifest, metadata/manifest SHA, 공간·중복 검사 통과.',
              '- `artifacts/audit_gpu_v1/`: 환경·소스 commit·weights/data SHA256·카메라 정보 및 지오메트리 부재 조사.',
              '- `artifacts/labels_gpu_128_v1/`: 고정 teacher label tensors, 모든 회전별 승인/거절 이유, 이미지 overlay, 승인 index와 해시.',
              '- `artifacts/train_gpu_pilot_v1/`, `resume_gpu_pilot_v1/`, `resume_equivalence.json`: 실 gradient/optimizer update, 15→20-step 재개가 uninterrupted 결과와 **완전 일치(max diff=0)**.',
              '- `artifacts/train_gpu_128_v1/`: 200-step 로그, 매 25 step checkpoint, validation 표본 목록·step별 CSV, best.json, 파라미터 이름·개수, gradient 검사.',
              '- `artifacts/test_gpu_128_v1/`: 동일 128표본 목록, 모델별 raw CSV, comparison.csv, 설정·해시·timing run.json, paired comparison.',
              '- `artifacts/verification_gpu_v1.json`: 선택 checkpoint strict load, 동결 matcher 변경 없음, NaN/잘못된 label 중단, disposable 모델의 FP16 AMP backward/optimizer step 통과, 실패 분모 검사.',
              '', '## 한계와 실행하지 않은 범위','',
              '정확한 depth/K/R/t/mesh/실측 대응점은 원본에서 찾지 못해 실제 3D supervised 학습은 실행하지 않았다. 고정 teacher의 자가 일관성은 독립 기하 정답을 대신하지 못한다. 승인 데이터가 Taipei 56 / Tokyo 4로 치우쳐 있어 대규모 장시간 학습을 정당화하지 않고 제한된 200-step 실험으로 끝냈다. 기존 scene의 외관상 오매칭, 건물 평면 선택 편향, 사전학습 데이터와 시험 도시 중복 가능성은 남아 있다.','',
              'train 24,000장 전체의 라벨 생성, 전체 matcher/backbone 학습, 45,000 test 전수 평가는 실행하지 않았다. 추가 실행 명령과 조건은 README에 있다. 이후 학습 설정은 이번 test 결과로 선택하지 않아야 한다. 정확한 3D 감독이 필요하면 calibration과 depth/mesh 또는 검증된 대응점 라벨을 별도로 확보해야 한다. 과거 프로젝트 성능 수치는 어디에도 새 결과로 사용하지 않았다.','']
    (HERE/'REPORT.md').write_text('\n'.join(lines))
    dump(art/'implementation_sha256.json',{str(p.relative_to(HERE)):sha(p) for p in HERE.rglob('*') if p.is_file() and p.suffix in ('.py','.json') and 'artifacts' not in p.parts})
    print(json.dumps(paired,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--artifacts',default=str(HERE/'artifacts'));main(p.parse_args())
