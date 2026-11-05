"""Render measured results only. No missing pilot metrics are invented."""
import csv
import json
import statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase10'


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def main():
    summary=json.loads((P/'analysis/phase10_summary.json').read_text());settings=summary['settings'];smoke=summary['smoke']
    targets=read(P/'teacher_target_audit.csv');pilot=read(P/'pilot_comparison.csv');trained=summary['pilot_training']
    names={'dev_b128':'B128 baseline','dev_t005':'Threshold0.05','dev_t015':'Threshold0.15','dev_t020':'Threshold0.20',
           'dev_n1536':'N1536','dev_n1024':'N1024','dev_n3072':'N3072'}
    table='| 조건 | N / threshold | 성공 <10m | 평균 / 중앙 오차 m | match / inlier 중앙값 | latency 평균 / Median / P95 ms | FPS | Peak allocated MiB | 복구 / 악화 | Holm p |\n| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: |\n'
    for r in settings:
        p=r.get('mcnemar_Holm_p','');pv=f'{float(p):.4g}' if p!='' else '—'
        table+=f"| {names[r['condition']]} | {r['keypoints']} / {r['threshold']} | {r['success_count']}/100 ({r['success_pct']:.1f}%) | {r['mean_error_m']:.2f} / {r['median_error_m']:.2f} | {r['median_matches']:g} / {r['median_inliers']:g} | {r['mean_latency_ms']:.2f} / {r['median_latency_ms']:.2f} / {r['P95_latency_ms']:.2f} | {r['FPS']:.2f} | {r['peak_allocated_MiB']:.1f} | {r['recovered']} / {r['regressed']} | {pv} |\n"
    target_table='| 원본 row | mutual / confident | symmetric inlier | policy pseudo-positive | 중심 오차 m | policy 채택 | pilot≥20 |\n| --- | ---: | ---: | ---: | ---: | --- | --- |\n'
    for r in targets:
        err=f"{float(r['raw_center_error_m']):.2f}" if r['raw_center_error_m'] else '—'
        target_table+=f"| {r['row']} | {r['mutual_count']} / {r['confident_mutual_count']} | {r['symmetric_inliers']} | {r['pseudo_positives']} | {err} | {r['policy_accepted']} | {r['pilot_pair_min20_passed']} |\n"
    pilot_table='| 모델 | 성공 <10m | 평균 / Median / P95 ms | Peak MiB | Params | Checkpoint MB | 상태 |\n| --- | ---: | --- | ---: | ---: | ---: | --- |\n'
    for r in pilot:
        if r['status'].startswith('not_executed'):
            pilot_table+='| Pilot B128 | | | | | | target 품질 gate로 미실행 |\n';continue
        pilot_table+=f"| {r['condition']} | {float(r['success_pct']):.1f}% | {float(r['mean_latency_ms']):.2f} / {float(r['median_latency_ms']):.2f} / {float(r['P95_latency_ms']):.2f} | {float(r['peak_allocated_MiB']):.1f} | {int(r['parameters']):,} | {float(r['checkpoint_bytes'])/1e6:.3f} | 개발100개 실측 |\n"
    profile=read(P/'analysis/smoke_stage_latency.csv')
    stages='| 단계 | Full FP32 ms | B128 FP32 ms |\n| --- | ---: | ---: |\n'
    for stage in ['detector0','descriptor0','detector1','descriptor1','matching','internal_magsac','outer_magsac']:
        vals=[next(r for r in profile if r['model']==model and r['stage']==stage) for model in ['smoke_full','smoke_b128']]
        stages+=f"| {stage} | {float(vals[0]['mean_wall_ms']):.3f} | {float(vals[1]['mean_wall_ms']):.3f} |\n"
    pilot_text=''
    if trained:
        logs=read(P/'pilot_training_log.csv');first=logs[0];last=logs[-1]
        pilot_text=f"""FP32 AdamW 실제 **{trained['optimizer_steps']} steps**, 고유 학습쌍 **{trained['unique_training_pairs']}개**를 수행했다. 총31,784,303개 중 Transformer11,255,040개만 학습했다. LR1e−5, weight decay0.01, seed20261103, clip norm1, batch1, raw gradient1000 초과 시 중단 규칙을 사용했다.\n\n최대 allocated peak는 **{max(float(r['peak_allocated_mib']) for r in logs):.1f}MiB**, 평균 step 시간은 **{st.mean(float(r['step_sec']) for r in logs):.3f}s**였다. KL/NLL·각 component norm·전체 clipping 전후 norm을 CSV에 분리 저장했다. 서로 다른 쌍을 순환하므로 첫/마지막 batch loss 차이를 곧바로 학습 곡선 개선으로 해석하지 않는다. frozen parameter와 BN buffer가 모두 불변이고 Transformer state tensor만 바뀐 것을 확인했다. 새 checkpoint strict reload는 missing/unexpected0이다. Teacher는 이 학습 프로세스에 로드하지 않았고 offline target만 사용했다.\n"""
        paired=read(P/'analysis/pilot_paired/comparison.csv')[0]
        full=next(r for r in read(P/'analysis/Full_reference_paired/comparison.csv') if Path(r['candidate']).name=='dev_pilot_student')
        b=next(r for r in pilot if r['condition']=='dev_b128');s=next(r for r in pilot if r['condition']=='dev_pilot_student')
        pilot_text+=f"""\n학습은 캐시된 Student features와 Teacher score를 사용했으므로 위 VRAM/step 시간은 온라인 영상 feature extraction·Teacher 실행 비용을 포함하지 않는다. 실제 raw total gradient norm 범위는{min(float(r['total_gradient_L2_before_clip']) for r in logs):.3f}~{max(float(r['total_gradient_L2_before_clip']) for r in logs):.3f}였고 clipping 후 norm≤1이었다.\n
성공률은 pretrained B128 대비 **+{float(paired['accuracy_delta_pp']):.1f}%p**, 복구{paired['recovered']}개/악화{paired['regressed']}개다. 고유 sample paired95%CI **[{float(paired['paired_ci95_low_pp']):.2f}, {float(paired['paired_ci95_high_pp']):.2f}]%p**, scene CI[{float(paired['scene_cluster_ci95_low_pp']):.2f},{float(paired['scene_cluster_ci95_high_pp']):.2f}], spatial CI[{float(paired['spatial3x3_ci95_low_pp']):.2f},{float(paired['spatial3x3_ci95_high_pp']):.2f}], McNemar p={float(paired['mcnemar_exact_p']):.4f}다. **유의한 정확도 개선은 입증하지 못했다.**\n
Full 대비 point gap은{float(full['accuracy_delta_pp']):.1f}%p지만 paired95%CI는 **[{float(full['paired_ci95_low_pp']):.2f},{float(full['paired_ci95_high_pp']):.2f}]%p**다. 따라서 “Full 대비 하락1%p 이내”를 통계적으로 입증하지 못했다. 평균 오차는{float(b['mean_error_m']):.2f}→{float(s['mean_error_m']):.2f}m로 줄었지만 중앙값은{float(b['median_error_m']):.2f}→{float(s['median_error_m']):.2f}m로 늘었고 no-pose는{b['no_pose_count']}→{s['no_pose_count']}개다. 개선이 모든 지표에서 일관된 것은 아니다.\n"""
    else:
        gate=summary['target_gate']
        pilot_text=f"""**학습 미실행, optimizer steps0.** 5쌍 중 policy 채택{gate['policy_accepted']}쌍, 사전 pilot 기준(서로 다른3scene, 각20개 이상 pseudo-positive)을 충족하는 쌍은{gate['pilot_eligible']}개였다. 품질 기준을 사후에 낮추거나 다른 쉬운 학습쌍으로 바꾸지 않았다. pilot_training_log.csv는 헤더만 있고, Pilot accuracy·latency·VRAM·checkpoint 수치는 공란이다. GPU backward와 실제 학습 안정성은 이번 실행으로 검증되지 않았다. Phase9의 CPU 합성 feature gradient 검사와 구분한다.\n"""
    report=f'''# Phase10 — 실제 GPU 검증 및 조건부 Transformer-only pilot

**상태: {summary['status']}**. 연구 목적은 경량 구조를 유지한 개선 가능성과 학습 안정성 확인이다. 새로운 최종 모델/독립 테스트 성과를 주장하지 않는다. 기존 Phase6~9·공식 가중치·팀 프로젝트를 수정하지 않았고 Git 작업도 하지 않았다.

## 환경과 실행 범위

research-host, GPU0 RTX A6000 49,140MiB, driver580.178.04, 기존 Python3.11.3/PyTorch2.8.0+cu126/CUDA runtime12.6을 사용했다. 실행 전 compute process는 없고 GPU15MiB였다. driver의 CUDA13.0 표시는 toolkit/runtime과 다르다. nvcc는 PATH에 없었지만 `/usr/local/cuda-12.2/bin/nvcc`에서 Toolkit12.2.128을 확인했다. 설치/서버 환경 변경 없이 기존 CUDA PyTorch를 사용했다. 기존20개 CPU 테스트·ZIP5쌍 decode·공식4개 가중치 SHA256·frozen43개 source·Phase6~9 artifact를 먼저 검증했다.

`phase9/data_v2/dev_smoke.csv`5쌍과 `train_smoke.csv`5쌍은 그대로 사용했다. 개발100행에서는 중복25행을 발견해 최초 inference 결과를 최종 표에서 제외했다. 원래 고유75쌍을 유지하고, 같은 개발 영역의25개 scene에서 사용하지 않은 영상1개씩을 고정SHA256 규칙으로 추가해 **고유100쌍/75scene** manifest를 만들었다. 선택에는 GT·모델 예측·오차를 사용하지 않았다. 모든 조건을 이 고정100쌍에서 다시 평가했고 **pilot을 재학습하지 않았다**. 최초 결과는 `runs/`에, 최종 비교는 `runs_unique100/`에 보존했다. [중복 원인·보완 기록](analysis/cohort_repair.json).

전부 citya이며 학습 x0~7 / 완충 x8~9 / 개발 x10~14를 준수했다. cityb 모델 추론·학습은0개, 과거 Singapore900개 재평가도0개다. 75개 기존 영상은 s083이고 추가25개는 다른 variant다. 무작위 전체개발 표본이나100개의 독립 scene이라고 주장하지 않는다.

scale1, angles[0], batch1, FP32/TF32 off, keypoint baseline2048, MAGSAC3px를 유지했다. GT heading은 추론 입력이 아니다. 이미지/GT/hash·Method B JPEG97·252²/518² 전처리와 원본 좌표 복원/−0.5 offset, clip/중앙 대체 평가 규칙은 동일하다. 성공은 위치 오차<10m이며 no-pose도 중앙 대체 규칙에 따라 성공할 수 있어 no_pose_count를 별도 기록했다. 정답 블록 T1 조건으로 실제 항법 블록 검색 속도는 측정하지 않았다.

## 실제5쌍 GPU smoke

Full/B128 모두 실제 CUDA 로드, DaD keypoint, Descriptor, NxM score, correspondence, Homography·finite pose 생성, FP32 Linear/Conv dtype 및 NaN/Inf 검사를 통과했다. 두 모델 모두5개 finite pose를 반환했다. Full은5개 중{smoke[0]['success_count']}개, B128은{smoke[1]['success_count']}개가10m 기준에 성공했다. **smoke 통과는 프로그램 동작 검증이며 정확도 양호를 뜻하지 않는다.** 5개 결과로 개선을 결론 내리지 않는다.

5회 반복 headline 평균은 Full{smoke[0]['mean_latency_ms']:.2f}ms, B128{smoke[1]['mean_latency_ms']:.2f}ms다. Full match/inlier 중앙값은{smoke[0]['median_matches']:g}/{smoke[0]['median_inliers']:g}, B128은{smoke[1]['median_matches']:g}/{smoke[1]['median_inliers']:g}다. 샘플별 결과는 [smoke_results.csv](smoke_results.csv)에 있다. 별도의 profiling pass에서 측정한 단계별 평균은 아래와 같다. detector/descriptor의0은 UAV,1은 지도다. 별도 pass의 동기화 overhead를 headline에 합치지 않는다.

{stages}

## 개발100쌍 — 설정 탐색 결과

조건별 보완된 같은 고유100개에5회 latency 반복이며 정확도 표본은500개가 아니다. 25개 scene은 두 영상을 포함하여 scene/spatial cluster 통계도 함께 보고한다. 모델 초기화·warmup10회·채점/CSV·공간 진단은 headline에서 제외했고 CUDA 동기화를 사용했다. mean/Median/P95는 decoded RGB-to-pose 기준, ZIP 읽기/decode/JPEG roundtrip 포함 E2E는 별도 컬럼이다. Peak는 torch allocated이고 reserved도 CSV에 있다. driver 전체 메모리와 구분한다.

{table}

[settings_comparison.csv](settings_comparison.csv)에 오차·inlier비율·공간 hull/occupancy·H rank/condition number·no-pose를 함께 기록했다. [샘플별 전환](analysis/settings_sample_transitions.csv)과 [짝지은 통계](analysis/settings_paired/comparison.csv)를 제공한다. 고유 sample paired bootstrap10,000회, scene 및3×3 spatial-block CI, McNemar와Holm6 보정, spatial paired sign-flip 민감도 분석을 적용했다. 유의하지 않은 차이를 향상이라고 부르지 않는다. 인접 scene 의존성·제한된 variant·소표본 개발 데이터 한계가 남는다.

Threshold를 낮춰 correspondence가 늘어도 실제 위치 정확도가 좋아진다는 보장은 없었다. Keypoint와 threshold를 동시에 바꾸지 않았다. 전체 Full/B128 차이나 특정 후보 우열은 개발 탐색 결과이며 독립 평가/채택 설정으로 확정하지 않는다. 기존 Singapore73.78/67.33/66.00%는 다른 데이터의 참고값일 뿐 이 표와 직접 성능 차이를 계산하지 않는다.

## Teacher target 생성과 품질

학습용 사전 고정5쌍을 실제 CUDA로 처리했다. Full의 동결 DaD 한 번으로 두 Descriptor에 동일 keypoint/order를 공급했다. Teacher256차원·Student128차원의 원래 Descriptor/projection을 사용하며 score shape는 둘 다1×2048×2048이다. 실제 shared-keypoint hash, dtype/finite, 양방향 mutual, confidence 분포, symmetric geometry와공간 coverage를 기록했다. Teacher는 torch.inference_mode에서 계산했다.

{target_table}

원래 policy(confidence0.1, MAGSAC3px, symmetric inlier≥8, ratio≥0.2, 두 영상 hull≥2%)와 **Teacher 추론 후 training GT 중심 오차<10m** gate를 유지했다. 실제 모델 입력에는 위치·heading GT를 넣지 않았다. policy를 통과해도20개 미만인 쌍은 pilot에서 제외했다. 최소3scene 품질 조건은 target 생성 전에 기록했다. [상세 audit](analysis/target_detailed_audit.json), [CSV](teacher_target_audit.csv), [시각 검수 그림](targets/review_contact_sheet.png)에 원본 row와 제외 결과를 보존했다.

RANSAC은 Teacher 자신의 H에 대한 일관성이고 중심 정답은 pixel correspondence GT가 아니다. 따라서 true matching precision 수치는 공란이다. 특히 높은 confidence나 일관된 잘못된 건물 매칭이 전파될 수 있다. accepted query만 KD mask를 받고 나머지 unmatched는 unknown(−1), BCE/dustbin supervision은 사용하지 않는다. 시각 검수 역시 정확한 픽셀 GT 검증을 대신하지 않는다.

## 학습 pilot과 전후 비교

{pilot_text}

{pilot_table}

[pilot_comparison.csv](pilot_comparison.csv), [pilot_training_log.csv](pilot_training_log.csv)를 제공한다. Student 추론에는 Teacher가 없고, 학습했다면 원래 baseline 설정0.1/N2048로 평가한다. 설정 탐색의 최고값과 학습을 동시에 섞지 않았다. 모델 구조와 파라미터 수는 유지하며 파일bytes의 작은 차이는 serialization metadata 차이일 수 있어 경량화 개선으로 해석하지 않는다. 전체 Teacher 강도·Descriptor 정보 손실·작은 학습쌍 수 때문에 정확도 회복은 보장되지 않는다.

## 판단과 다음 우선순위

이번 결과는 경량 B128의 실제 GPU 동작과 설정 민감도를 보여준다. 정확도 회복 여부는 개발100개에서의 탐색이며 독립 test 개선 증거는 아니다. Teacher 품질과 신뢰할 수 있는 pseudo labels가 먼저 확보되어야 하며, target 기준을 완화해서 학습을 강행하지 않는다. 다음 순서는 수작업 대응점 subset/원본3D projection 정보로 Teacher 품질 평가 → 독립 개발 데이터에서 설정/target 채택률 검증 → 승인된 작은 training budget → 모델·설정 동결 후 신규 독립 평가다. 새 Singapore 지역/flight 자료가 없으므로 Singapore 일반화 향상을 확증할 수 없다. RTX A6000 결과를 탑재 하드웨어로 일반화하지 않는다.

## 실행·재현

```bash
cd @RESEARCH_ROOT@
P=@PYTHON@
# 실제 실행은 최초 loma-phase10, 보완 후 loma-phase10-unique100에서 job별 로그를 분리했다.
# 기존 출력 경로로 재실행하지 않는다. 새 실험은 경로를 새로 정하고 실행 범위를 검토한다.
# CPU에서 고유100쌍의 행 선택 규칙 재현(새 폴더).
# CUDA_VISIBLE_DEVICES='' "$P" -B phase10/scripts/prepare_unique100.py --out phase10/cohort_reproduce
# GPU 추론 예시: 실제로 재실행하려면 새 출력 경로를 사용한다.
# "$P" -B phase10/scripts/infer.py --manifest phase10/data_unique100/dev_100.csv --model b128 --condition baseline --out phase10/runs_reproduce/baseline --gpu 0
```

최초 명령·시간은 [controller.log](analysis/controller.log), 최종100쌍 재평가는 [controller_repaired.log](analysis/controller_repaired.log), 조건은 [protocol.json](analysis/protocol.json)에 보존했다. 원본 source와 결과는 덮어쓰지 않고 Phase10 하위만 작성했다. 신규 의존성 설치·다른 GPU 프로세스 종료·Git 명령은 수행하지 않았다. [전체 요약](analysis/phase10_summary.json), [최종 보존 검사](analysis/preservation_final.json).
'''
    with (P/'README.md').open('x') as f:f.write(report)
    print('Measured Phase10 report generated; unexecuted pilot values left blank')


if __name__=='__main__':main()
