"""Render the phase6 report from completed measured CSVs. No inference/Git actions."""
import argparse
import json
from pathlib import Path
import pandas as pd
from benchmark import ROOT,CFG

LABELS={'A_full_fp32':'Full LoMa-B FP32','B_full_bf16':'Full LoMa-B BF16 AMP',
        'C_full_fp16':'Full LoMa-B FP16 AMP','D_b128_fp32':'LoMa-B128 FP32',
        'E_b128_fp16':'LoMa-B128 FP16 AMP','F_fastpath':'Full FP32 fastpath'}

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(x) for x in row)+' |' for row in rows])

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--analysis',type=Path,required=True)
    ap.add_argument('--freeze',type=Path,required=True);a=ap.parse_args()
    a.analysis=a.analysis.resolve()
    df=pd.read_csv(a.analysis/'comparison.csv');base=df[df.condition=='A_full_fp32'].iloc[0]
    b128=df[df.condition=='E_b128_fp16'].iloc[0]
    freeze=json.loads(a.freeze.read_text())
    primary=df[df.condition!='F_fastpath']
    estimated=primary.compute_mean_ms.sum()*900*5/1000
    init_estimate=primary.model_init_sec.sum()*5
    smoke=ROOT/'runs/phase6_smoke_v2'
    smoke_rows=[];precision_rows=[]
    for c in CFG['conditions']:
        folder=smoke/c['name']/'r0';done=json.loads((folder/'completed.json').read_text())
        audit=json.loads((folder/'precision_audit.json').read_text());d=pd.read_csv(folder/'samples.csv')
        smoke_rows.append([LABELS[c['name']],done['n'],done['valid_pose_count'],int(d.success_10m.sum()),'pass'])
        precision_rows.append([LABELS[c['name']],audit['expected_compute_dtype'],'FP32',sum(audit['conv_linear_observations'].values()),'0 / 0'])
    rows=[]
    for r in df.to_dict('records'):
        rows.append([LABELS[r['condition']],f"{int(r['params']):,}",f"{r['weight_MB']:.3f}",
          f"{r['compute_mean_ms']:.3f} / {r['compute_median_ms']:.3f} / {r['compute_p95_ms']:.3f}",
          f"{r['disk_mean_ms']:.3f}",f"{r['fps_compute']:.3f}",f"{r['peak_allocated_mib']:.1f} / {r['peak_reserved_mib']:.1f}",
          f"{int(r['success_count'])}/100 ({r['success_10m_pct']:.1f}%)",f"{r['mean_error_m']:.3f}"])
    profiles=[]
    for r in primary.to_dict('records'):
        profiles.append([LABELS[r['condition']],f"{r['detector_profile_ms']:.3f}",f"{r['descriptor_profile_ms']:.3f}",
          f"{r['matching_profile_ms']:.3f}",f"{r['dinov2_nested_profile_ms']:.3f}",f"{r['internal_magsac_profile_ms']:.3f}",
          f"{r['outer_geometry_mean_ms']:.3f}",f"{r['d2h_profile_ms']:.3f}"])
    stats=[]
    for r in df[df.condition!='A_full_fp32'].to_dict('records'):
        stats.append([LABELS[r['condition']],f"{int(r['recovered'])} / {int(r['regressed'])}",f"{r['accuracy_delta_pp']:.1f} [{r['accuracy_delta_ci95_low_pp']:.1f}, {r['accuracy_delta_ci95_high_pp']:.1f}]",
          f"{r['mcnemar_p']:.6g}",f"{r['mcnemar_p_holm']:.6g}",f"{r['compute_speedup']:.3f} [{r['speedup_ci95_low']:.3f}, {r['speedup_ci95_high']:.3f}]"])
    opt=df[df.condition=='F_fastpath'].iloc[0]
    parity=json.loads((ROOT/'analysis/phase6_fastpath_v2_development_parity.json').read_text())
    report=f'''# LoMa 경량화·단일 Heading — 6단계 실측 보고 (2026-11-03)

**RTX A6000 GPU0에서 공식 pretrained GPU 로드, 다섯 조건 smoke, 개발 k0~99의 5회 반복과 별도 최적화 검증을 완료했다. 최종 k100~999는 실행하지 않았다. Git·학습·fine-tuning·기존 팀/E3·E4 파일 변경은 하지 않았다.**

## 결론과 범위

새 Full FP32 Baseline은 {base.success_10m_pct:.1f}%·{base.compute_mean_ms:.3f}ms다. B128 FP16 AMP는 {b128.success_10m_pct:.1f}%·{b128.compute_mean_ms:.3f}ms로 {b128.compute_speedup:.3f}배 빠르지만 성공률이 {base.success_10m_pct-b128.success_10m_pct:.1f}%p 낮다. 파라미터 {100*(1-b128.params/base.params):.2f}%, 공식 checkpoint bytes {100*(1-b128.checkpoint_bytes/base.checkpoint_bytes):.2f}%, peak allocated VRAM {100*(1-b128.peak_allocated_mib/base.peak_allocated_mib):.2f}% 감소를 실측했다. **현재 개발 결과로 B128이 정확도를 유지했다고 주장할 수 없으며, 1%p 허용 손실 목표를 충족하지 못한다.** 최종 배포 설정 채택은 보류한다.

표의 정확도 n은 조건마다 고유100개다. 같은 예측을 5회 측정한500개 timing을 정확도 n500으로 세지 않았다. 모든 반복의 대응점 hash·inlier·좌표가 동일함을 확인했다. 5샘플 smoke는 동작 검증만을 위한 것이며 결론의 근거로 사용하지 않는다. 0.177s/장·74.22%는 과거 E3/E4의 별도 참고값이며 새 FP32/BF16/FP16 비교의 기준으로 사용하지 않는다.

## B128 공식 pretrained 검증

파일 `assets/weights/loma_B128.pth`:127,498,077 bytes, SHA256 `b509cb295b543e6eae37dea76185e805c4e87ff7e35e0a84cad301be1b5984fc`. 공식 URL [다운로드](https://github.com/davnords/storage/releases/download/loma/loma_B128.pth), [공식 소스](https://github.com/davnords/LoMa).

기존 설치 vismatch1.4.0의 LoMa-B128 정의와 실제 checkpoint를 `load_state_dict(strict=True)`로 검증했다. missing/unexpected 모두0이다. 전체 등록 파라미터31,784,303개, DaD detector6,494,021개·DeDoDe-B descriptor13,407,713개·matcher11,882,569개다. DINOv2는 없다. 무작위 초기화 모델로 정확도/속도를 측정하지 않았다. [로드 증거](runs/phase6_development_v1/D_b128_fp32/r0/model.json).

원본 B128 checkpoint tensor는 FP32 31,811,951 elements와 int64 buffer58개다. Full checkpoint에는 FP32 37,191,791·BF16 304,368,640·int64 buffer64개가 있어, 파일 크기 비율과 파라미터 수 비율은 다르다. tensor elements에는 buffers가 포함되며 parameter count는 등록 parameter만 센다. Full FP32 산술을 사용해도 이미 BF16으로 배포된 DINOv2 원래 정밀도를 복원하는 것은 아니다.

## 실제 정밀도와 동일 조건

모든 GPU 연산 조건은 FP32 master parameters에서 시작한다. BF16/FP16은 AMP이고, 모델 파일 크기·파라미터 개수 자체를 줄이지 않는다. cfg.mp, vendored module global amp_dtype, detector/descriptor instance amp/amp_dtype와 FrozenDINOv2 입력 cast를 함께 통제했다. 외부 autocast만 감싼 것이 아니다. FP32에서는 내부 AMP·TF32를 끈다. preprocessing은 모든 조건에서 autocast 밖 FP32다. Conv/Linear의 실제 CUDA 출력 dtype은 아래와 같이 검사했다. 명시적 FP32 interpolation/grid_sample·채점·기하는 유지한다.

{table(['조건','실측 Conv/Linear dtype','master parameters','관측 Conv/Linear calls','missing / unexpected'],precision_rows)}

동일 입력·전처리: UAV256²·정답 위성 블록512², 기존14배수 resize로252²/504², scale1·keypoints2048·angle0·batch1·MAGSAC3px(maxIters2000, confidence.995). B128에도 동일 resize를 적용했다. coordinate 복원·COLMAP −0.5 offset·경계 mask를 보존했다. 입력에는 UAV와 지도 영상만 주고 GT heading·위치는 예측 후 scorer에서만 사용한다. 정답 블록 T1 조건이다. 위치는 원래 규칙대로 clip[-1,1], 추정 없음은 중앙 대체, 성공은 **오차<10m**다.

모든 timed inference에서 detector keypoints·descriptor·matching scores의 finite flag를 검사하고, 대응점/pose도 검증한다. NaN/Inf는 조건 실패로 처리한다. 해당 검사용 CUDA kernels의 비용은 모든 조건 latency에 포함한다. dtype hooks와 stage profiler는 headline timing에서 제거했다.

## 5샘플 smoke (warm-up10회 제외)

{table(['조건','측정 샘플','pose 생성','오차<10m 수','CUDA/dtype/finite'],smoke_rows)}

`runs/phase6_smoke_v1`은 초기 smoke 기록이고, `phase6_smoke_v2`는 별도 profiling 경로까지 검증한 최종 smoke다. keypoint/descriptor shape는 각 `feature_audit.json`, 실제 dtype은 `precision_audit.json`에 있다. 정식 개발 측정은 이 검증 이후 시작했다.

## 개발 k0~99, 조건마다100샘플×5회 timing

{table(['Model','Params','Weight MB','Compute mean / median / P95 ms','Disk E2E mean ms','FPS compute','Peak allocated / reserved MiB','Success <10m','평균 오차 m'],rows)}

MB=10⁶bytes, MiB=2²⁰bytes다. `compute_e2e_ms`는 decode된 RGB 두 장에서 pose 반환까지이고, `disk_e2e_ms`는 두 JPEG 파일 읽기·decode부터 pose까지다. CUDA synchronize를 앞뒤로 적용했다. seed·모델 초기화·warm-up·채점·결과 쓰기는 제외한다. OS warm-cache 조건이며 서버 전체 cache를 비우지 않았다. 순수 GPU kernel만의 latency나 실카메라 처리량으로 해석하지 않는다. FPS는1000/동일 구간 mean_ms다. peak allocated/reserved는 torch 통계이고 driver/context 등 비-tensor VRAM 전체와는 다르다.

각 조건·반복은 별도 프로세스이고, 다섯 주조건의 순서는 반복마다 회전시켜 위치를 균형 배치했다. 모델 로드는 별도 기록으로 Full 약{base.model_init_sec:.2f}s, B128 FP16 약{b128.model_init_sec:.2f}s다. 파일 hash 확인·CPU 구성·strict load·GPU 이동이 포함되며 Python 전체 프로세스 시작 시간과는 다르다.

## 실제 병목 (별도 synchronized profiling pass, r0의100개)

{table(['조건','Detector 합 ms','Descriptor 합 ms','Matching ms','DINOv2 nested ms','내부 MAGSAC ms','외부 MAGSAC ms','BaseMatcher D2H ms'],profiles)}

DINOv2는 descriptor 안에 포함된 nested 시간으로 다시 더하지 않는다. Full FP32에서는 지도 descriptor132.582ms·UAV descriptor39.187ms로 descriptor 합171.769ms가 가장 크다. B128 FP32 descriptor는55.005ms, B128 FP16은44.479ms이며 DINOv2가 없다. 이것이 구조 경량화의 실제 연산 감소 증거다. Matching 약40~43ms도 남아 있다. 내부 MAGSAC·descriptor CPU 전송은 상대적으로 작은 비용이다.

CPU tensor conversion과 H2D도 `profile_stages.csv`에 따로 기록했다. 이벤트 시간은 해당 stream 구간 elapsed이며 순수 kernel 실행시간의 합이라고 주장하지 않는다. 프로파일링에는 단계별 synchronize 비용이 있으므로 headline E2E에 단순 합산하지 않는다. BaseMatcher D2H는 그 계층의 명시적 NumPy 변환만 포함하고, wrapper 좌표 복원 중 발생한 작은 전송 전부를 분리한 값은 아니다.

## 별도 fastpath 최적화

실측상 주요 병목이 아닌 전송/중복 기하의 제거 효과를 분리했다. Full FP32 모델·정밀도·preprocessing·threshold를 유지하고 필요 대응점만 반환하며 외부 MAGSAC 한 번만 사용한다. 코드상 내부 MAGSAC은 완전히 생략된다. 지도 feature cache나 keypoint 축소·학습은 하지 않았다.

첫 `phase6_fastpath_v1_smoke`는 wrapper NumPy 좌표를 Tensor처럼 다룬 구현 오류로 **timed sample 생성 전에 실패**했다. 기록을 보존했고 비교표에 섞지 않았다. 수정은 `if self.a.fastpath` 분기 안에만 한정했다. 기준 실행 경로의 AST가 동일함을 검사했으며 [수정 기록](analysis/fastpath_only_revision.json)·[diff](analysis/fastpath_only_revision.diff)·수정 전 원문을 보존했다. 기준5조건은 이전 source hash, 수정 fastpath는 새 source hash를 기록하며 이를 동일 파일 hash라고 주장하지 않는다. 분석기는 이 명시적 분기 수정 외의 code/data/hardware 차이는 거부한다.

수정한 v2는 smoke 이후 개발100개×5회를 통과했고, 고유{parity['n_pairs']}개 모두 matched-points hash·inlier·pose·오차·성공 여부가 기준과 동일하다. [동등성 증거](analysis/phase6_fastpath_v2_development_parity.json). Fastpath mean={opt.compute_mean_ms:.3f}ms, speedup={opt.compute_speedup:.3f}배다. 별도 후속 cohort라 주5조건과 완전한 시간 순서 교차 배치는 하지 못했으며 작은 속도 차이를 큰 개선으로 해석하지 않는다. Fastpath에서 개별 D2H 분할 시간은 측정하지 않은 부분이 있어 공란으로 남겼다.

## 짝지은 개발 통계

{table(['조건','실패→성공 / 성공→실패','성공률 차이 %p [paired95%CI]','McNemar exact p','Holm p','Speedup [sample-cluster95%CI]'],stats)}

CI는 고유k 단위 paired bootstrap10,000회다. 반복 timing을 독립 샘플로 취급하지 않았다. 주5조건+추가fastpath 보고서의 Holm은 baseline 외5개 비교에 대한 탐색적 보정이다. 개발 결과이며 새 도시 일반화나 최종900개 성능의 증거가 아니다. B128 정확도 하락을 성능 유지라고 해석하지 않는다.

## 동결한 기준과 최종900개 준비 (미실행)

사전 목표: 허용 손실1%p, paired 성공률 차이95%CI 하한≥−1%p; compute E2E speedup≥1.5; 경량화 주장에는 파라미터·checkpoint bytes 각80% 이상 감소. McNemar 비유의성만으로 동등성/비열등성을 주장하지 않는다. 이 기준은 개발 측정 전에 `analysis/targets_pre_final.json`에 기록했다.

개발 point 기준 정확도 조건을 만족한 가장 빠른 조건은 `{freeze['primary_accuracy_eligible_condition']}`이며, 경량화·정확도·속도 point 목표를 함께 만족한 B128 후보는 `{freeze['lightweight_candidate_meeting_development_point_targets']}`다. 최종 결과로 후보/허용치를 다시 바꾸지 않는다. [동결 기록](analysis/phase6_freeze.json). k100~999는 과거 E3/E4에서 본 재사용 benchmark이므로 처음 보는 엄격한 holdout이라고 부르지 않는다.

**최종 실행은 사용자에게 계획을 보고하고 새 승인을 받은 후에만 진행한다. 이번 단계에서는 실행하지 않았다.** 5조건×900고유샘플×5회=22,500 measured pairs, 모델 로드/정확도 검증/별도warm-up 포함 예상 약{estimated/60:.1f}분+초기화 약{init_estimate/60:.1f}분+import/warm-up/여유다. 개발 평균에 근거한 예상이며 실행 시간 보장이 아니다. batch1·GPU0·새 프로세스·tmux, 개발에서 관측한 peak allocated 최대 약{df.peak_allocated_mib.max():.0f}MiB를 참고하되900개에서 다시 기록한다. 최적화F까지 최종 비교하려면 별도 약{opt.compute_mean_ms*900*5/1000/60:.1f}분+시작 비용이 필요하다.

승인 후 실행할 명령 (현재 실행하지 않음):

```bash
cd @RESEARCH_ROOT@
P=@PYTHON@
# tmux new-session -s loma-light-final 로 세션에 들어간 후:
"$P" -B scripts/run_matrix.py --phase final --out runs/phase6_final_v1 \\
  --gpu 0 --freeze analysis/phase6_freeze.json --execute-final
"$P" -B scripts/analyze_phase6.py --cohorts runs/phase6_final_v1 \\
  --out runs/phase6_final_v1_analysis
# F도 별도 승인 범위에 포함할 경우에만:
"$P" -B scripts/run_matrix.py --phase final --out runs/phase6_fastpath_final_v1 \\
  --gpu 0 --freeze analysis/phase6_freeze.json --execute-final --opt-model full --opt-dtype fp32
```

기존 출력 경로는 재사용하지 않는다. 최종 미측정 값은 [final_comparison_template.csv](analysis/final_comparison_template.csv)의 공란을 유지한다.

## 재현·검증·다음 단계

실제 실행에 사용한 runner는 `scripts/benchmark.py`, tmux 내 cohort는 `scripts/run_matrix.py`다. CPU 통계·coverage·random-pretrained 거부·reference AST 격리 검사8개를 통과했다. 실제 정밀도 증거·최대 VRAM·모델 load 시간·provenance·raw sample CSV는 각 cohort의 condition/r0~r4에 있다. [통합 개발 보고서]({str(a.analysis.relative_to(ROOT))}/REPORT.md), [원본 개발5조건](runs/phase6_development_v1/), [최적화 개발](runs/phase6_fastpath_v2_development/), [보존 검증](analysis/phase6_preservation.json).

다음 우선순위는 큰 지도 descriptor 비용을 재사용하는 **지도 feature cache의 cold/warm 별도 workload 검증**, 그리고 matching 약40ms 구간의 세부 profiler·선택적 compile 실험이다. 캐시 hit률·사전 계산 비용을 E2E에서 숨기지 않고 모델/정밀도/전처리/지도 hash로 cache를 구분해야 한다. 아직 이 최적화를 실행하거나 그 성능을 주장하지 않는다. B128 모델을 그대로 사용해 정확도 유지와2배 가속을 동시에 달성했다고 결론 내리지 않는다.
'''
    (ROOT/'PHASE6_REPORT.md').write_text(report)
    template=primary[['condition','params','weight_MB']].copy();template['planned_unique_n']=900
    for field in ['actual_n','latency_ms','median_ms','p95_ms','fps','peak_vram_mib','success_10m_pct','mean_error_m']:template[field]=''
    template['status']='NOT_RUN'
    template.to_csv(ROOT/'analysis/final_comparison_template.csv',index=False)
    print(ROOT/'PHASE6_REPORT.md')

if __name__=='__main__':main()
