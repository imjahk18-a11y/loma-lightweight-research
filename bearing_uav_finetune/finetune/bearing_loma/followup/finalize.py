"""Render measured follow-up artifacts with test/validation roles explicit."""
import importlib.metadata as md
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ..common import HERE,dump,sha
from ..data import rows,write_rows

ART=HERE/'artifacts';OUT=ART/'followup_v1'

def main():
    protocol=json.loads((OUT/'protocol.json').read_text())
    unchanged={f:sha(ART/'test_gpu_128_v1'/f)==digest for f,digest in protocol['source_test'].items()}
    assert all(unchanged.values())
    paired=rows(OUT/'test_paired_cities.csv');metrics=rows(OUT/'test_city_metrics.csv');pseudo=json.loads((OUT/'pseudo_cities.json').read_text())['cities']
    replay=json.loads((OUT/'heading_replay.json').read_text());assert replay['all_replays_match']
    selection=json.loads((OUT/'validation_selection.json').read_text());val=rows(OUT/'validation_followup_metrics.csv');exposure=json.loads((OUT/'training_exposure.json').read_text())
    benchmark=json.loads((OUT/'benchmark/run.json').read_text());speed=benchmark['pipeline_summary'];compute=benchmark['cuda_summary'];rounds=rows(OUT/'benchmark/pipeline_rounds.csv')
    paired_round=[]
    for mode in ('fixed_angle0','adaptive'):
        for repeat in range(5):
            pp={r['model']:float(r['mean_seconds']) for r in rounds if r['mode']==mode and int(r['repeat'])==repeat}
            paired_round.append(dict(mode=mode,repeat=repeat,public_mean_s=pp['public'],finetuned_mean_s=pp['old_finetuned_step100'],delta_s=pp['old_finetuned_step100']-pp['public']))
    paired_path=OUT/'benchmark/paired_rounds.csv'
    if paired_path.exists():
        assert rows(paired_path)==[{k:str(v) for k,v in r.items()} for r in paired_round]
    else:write_rows(paired_path,paired_round)
    # Original single-run test timing decomposition is descriptive, separate from repeated validation measurements.
    old=json.loads((ART/'test_gpu_128_v1/run.json').read_text())['summary'];a=next(r for r in old if r['city']=='ALL' and r['model']=='public_loma_b');b=next(r for r in old if r['city']=='ALL' and r['model']=='bearing_finetuned')
    old_a,old_b=a,b
    ca=a['latency_mean_s']/a['mean_angles'];cb=b['latency_mean_s']/b['mean_angles']
    old_decomp=dict(observed_delta_s=b['latency_mean_s']-a['latency_mean_s'],angle_delta=b['mean_angles']-a['mean_angles'],
                    angle_count_component_s=(b['mean_angles']-a['mean_angles'])*ca,
                    per_angle_cost_component_s=b['mean_angles']*(cb-ca),
                    caution='Original test timing was one pass; arithmetic decomposition is not causal and residual is NOT pure neural network time.')
    dump(OUT/'benchmark/original_test_descriptive_decomposition.json',old_decomp)
    # Display baseline + position-best of each arm, without mistaking it for guarded final selection.
    show=[('public',0)]
    for arm in ('natural','city_balanced'):
        gg=[r for r in val if r['city']=='ALL' and r['arm']==arm]
        top=max(gg,key=lambda r:(float(r['success_under10m']),-float(r['raw_mean_m'])))
        show.append((arm,int(top['step'])))
    chosen=selection['selected'];show.append((chosen['arm'],chosen['step']))
    show=list(dict.fromkeys(show))
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for arm,color in [('natural','#4f83bf'),('city_balanced','#c98338')]:
        gg=sorted([r for r in val if r['city']=='ALL' and r['arm']==arm],key=lambda r:int(r['step']))
        axes[0].plot([int(r['step']) for r in gg],[float(r['success_under10m'])*100 for r in gg],'-o',label=arm,c=color)
        axes[1].plot([int(r['step']) for r in gg],[float(r['heading_mean_deg']) for r in gg],'-o',label=arm,c=color)
    base=selection['public_baseline']['validation']['ALL']
    axes[0].axhline(base['success_under10m']*100,ls='--',color='black',label='public baseline');axes[1].axhline(base['heading_mean_deg'],ls='--',color='black',label='public baseline')
    axes[0].set(xlabel='Optimizer step',ylabel='Position success <10m (%)',title='Validation ONLY: location');axes[1].set(xlabel='Optimizer step',ylabel='Mean heading error (degrees)',title='Validation ONLY: heading (lower better)')
    for ax in axes:ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(OUT/'validation_followup.png',dpi=180);plt.close(fig)
    pct=lambda x:f'{float(x)*100:.2f}%'
    f=lambda x:f'{float(x):.3f}'
    lines=['# 추가 분석 및 작은 후속 실험 — 실제 실행 결과','',
           '기존 시험 결과 분석은 보고용이다. **새 학습 설정·checkpoint 선택은 고정된 Tokyo/Taipei validation 64장만 사용했다. 새 후속 모델은 Singapore/SF test에서 평가하지 않았다.** `protocol.json`을 시험 상세 분석 전에 작성해 두 sampler·동일 optimizer·20 steps·heading guard·속도 측정 조건을 고정했다. 공개 LoMa-B 기준선과 기존 프로젝트 기본 matcher는 유지했다.','',
           '## 1. 기존 시험 결과의 도시별 paired comparison','',
           '| 도시 | n | 둘 다 성공 | 공개만 성공 | 미세조정만 성공 | 둘 다 실패 | 정확 McNemar p |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in paired:lines.append(f'| {r["city"]} | {r["n"]} | {r["both_success"]} | {r["public_only"]} | {r["finetuned_only"]} | {r["both_fail"]} | {f(r["mcnemar_exact_p"])} |')
    lines += ['', '정확 양측 McNemar 검정은 discordant 표본 수에 대한 Binomial(n,0.5) exact 검정이다. 성공률이 같아도 성공 표본이 같지 않다. Singapore에서 3장씩 서로 바뀌었으며, 전체 성공 집합의 대칭 차이는 6장이다. p=1은 두 모델의 동등성을 증명하지 않는다.','',
              '| 모델 | 도시 | <10m | raw 평균/중앙 m | heading 평균/중앙 ° | heading 유효율 | pose 미출력율 |',
              '|---|---|---:|---:|---:|---:|---:|']
    for r in metrics:
        lines.append(f'| {r["model"]} | {r["city"]} | {pct(r["success_under10m"])} | {f(r["raw_mean_m"])}/{f(r["raw_median_m"])} | {f(r["heading_mean_deg"])}/{f(r["heading_median_deg"])} | {pct(r["heading_valid_rate"])} | {pct(r["failure_rate"])} |')
    lines += ['', '모든 표본별 성공 변화·위치/heading 변화·대응점/inlier·탐색 횟수는 [test_paired_samples.csv](test_paired_samples.csv)에 있다. raw 미출력 실패를 분모에서 제거하지 않았고, 기존 legacy clipping 수치는 [test_city_metrics.csv](test_city_metrics.csv)에 별도 열로 남겼다.','',
              '![기존 test paired error](test_paired.png)','',
              '## 2. Heading 악화 표본 시각화','',
              'heading 절대 오차 증가 >=30°인 6장을 전부 보고했다. 모두 Singapore이며, 기존 두 모델만 재실행한 12개 예측은 원래 위치·heading 오차를 1e-4 이내에서 모두 재현했다. 새 학습 모델이나 새 추론 규칙으로 재평가하지 않았다.','',
              '| ID | 공개→기존 FT 선택 각도 | inlier | heading 오차 ° | 위치 오차 m |',
              '|---|---:|---:|---:|---:|']
    rr=replay['records']
    for case in json.loads((OUT/'heading_cases.json').read_text())['cases']:
        sid=case['id'];a=next(r for r in rr if r['id']==sid and r['model']=='public_loma_b');b=next(r for r in rr if r['id']==sid and r['model']=='bearing_finetuned')
        lines.append(f'| {Path(sid).stem} | {a["selected_angle"]}→{b["selected_angle"]} | {a["n_inlier"]}→{b["n_inlier"]} | {a["heading_error_deg"]:.2f}→{b["heading_error_deg"]:.2f} | {a["position_error_m"]:.2f}→{b["position_error_m"]:.2f} |')
    lines += ['', '6장 모두 FT inlier 5~8개이고 8방향 탐색을 소진했다. 15는 현재 파이프라인의 **조기 종료 기준**이며 최종 예측의 최소 inlier 기준은 4다. 따라서 조기 종료하지 못해도 불안정한 H가 유효 pose로 보고된다. 선택 각도 변화뿐 아니라 같은 0°에서 대응점과 H가 바뀌어 heading이 크게 뒤집힌 사례도 있다. 일부는 작은 inlier 공간 지지, 중심 외삽 또는 국소 반사(det<0)가 관찰된다. 이는 저지지 호모그래피의 불안정성과 부합하는 진단이지, 독립 3D 대응점 GT로 입증한 인과 결론은 아니다. 이 시험 관찰로 inlier 임계값이나 heading 필터를 변경하지 않았다.','',
              '[대표 PNG](heading_visualizations/01_blk_8_3_s_084_v3d.png) · [대표 PDF](heading_visualizations/01_blk_8_3_s_084_v3d.pdf) · [각도별 CSV](heading_per_angle.csv) · [H 지지·반사 진단](heading_replay_cases.csv). `heading_visualizations/`에 6장 전부의 PNG/PDF와 각도별 원시 대응점·mask·H NPZ가 있다. 초록=inlier, 옅은 빨강=나머지 대응점, 파랑=GT 방향, 노랑=예측 방향(같은 GT 중심에서 방향만 비교).','',
              '![대표 heading 악화](heading_visualizations/01_blk_8_3_s_084_v3d.png)','',
              '## 3. Pseudo-label 승인·거절·다양성','',
              '| 도시 | 승인/후보 | 승인율 | 시도한 각도 수 | low_inliers | 고신뢰 점 부족 | split-fit 불안정 | photometric 실패 | 공간 지지 부족 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for city in ('Tokyo','Taipei'):
        r=pseudo[city];d=r['attempt_reason_counts'];lines.append(f'| {city} | {r["approved"]}/{r["candidates"]} | {pct(r["approval_rate"])} | {r["attempts"]} | {d.get("low_inliers",0)} | {d.get("too_few_high_confidence",0)} | {d.get("unstable_split_fit",0)} | {d.get("photometric_consistency_failed",0)} | {d.get("poor_spatial_coverage",0)} |')
    lines += ['', 'low_inliers의 조건별 분해(각도 시도 기준): '+str({city:pseudo[city].get('low_inliers_breakdown',{}) for city in ('Tokyo','Taipei')})+'. count는 최소 16점, ratio는 최소 0.5 조건이다.']
    lines += ['', '거절 사유는 **각도별 시도 기준**이며 한 이미지가 여러 사유를 가질 수 있다. 이미지 기준 사유 존재 수와 첫 0° 시도 결과도 `pseudo_cities.json`에 분리했다. Tokyo는 64장 중 58장이 적어도 한 각도에서 low_inliers를 보였고, 첫 0°에서도 49장이 이 사유로 거절됐다. 저신뢰라는 설명만으로 단순화할 수 없으며, confidence 기준을 낮추면 기하적으로 일관되지 않은 대응점을 늘릴 위험이 있다. confidence>=0.5, 16점, inlier ratio>=0.5, 대칭/일관성 2px, grid/hull 기준은 모두 유지했다.','',
              '| 도시 | 고유 승인 block | 2×3 coarse 영역 | 승인 탐색 각도 | 대응점 수 중앙 | confidence 중앙값의 중앙 | 대칭 잔차 중앙 px | map hull 중앙 |',
              '|---|---:|---:|---|---:|---:|---:|---:|']
    for city in ('Tokyo','Taipei'):
        r=pseudo[city];q=r['approved_label_quality'];lines.append(f'| {city} | {r["unique_approved_blocks"]} | {r["coarse_2x3_block_regions"]} | {r["approved_angles"]} | {q["n_labels"]["median"]:.0f} | {q["confidence_median"]["median"]:.5f} | {q["symmetric_residual_px"]["median"]:.3f} | {q["map_hull"]["median"]:.3f} |')
    lines += ['', 'Tokyo 승인 4장은 block (2,1),(2,2),(2,7),(0,7)에 있으며 앞 두 block은 서로 인접한다. GT heading은 약 -177.49°,22.66°,0.74°,-41.12°다. 3장은 탐색 0°, 1장은 225°에서 승인됐다. Taipei는 55장이 0°, 1장이 270°에서 승인됐다. 늦은 각도의 승인율은 앞 각도 실패에 조건부이며 각도 자체의 난이도 비교로 해석하면 안 된다.','',
              '실제 장면 contact sheet와 공간/heading 분포를 확인했다. Tokyo 승인 표본은 건물 지붕·도로가 있는 4개 렌더 장면으로, 고층 건물의 원근/가림이나 식생·저텍스처 장면 전체를 대표하지 못한다. edge density와 grayscale 분산은 장면 proxy일 뿐 의미 분류나 건물 높이의 측정값은 아니다. 3D GT 부재 때문에 낮은 대칭 잔차만으로 의미적 정답을 보증하지 않는다.','',
              '![공간·회전·라벨 품질](pseudo_diversity.png)','',
              '[Tokyo 장면](scenes_Tokyo.jpg) · [Taipei 장면](scenes_Taipei.jpg) · [128개 후보 분석](pseudo_candidate_analysis.csv) · [승인 라벨 품질](pseudo_label_quality.csv).','',
              '## 4. 작은 후속 실험 — validation만 사용','',
              '같은 공개 LoMa-B·동일 승인 60쌍·last block/head·LR 1e-5·FP32·accumulation 4·20 optimizer steps(80 pair presentations)를 사용했다. natural은 기존 순서, balanced는 도시별 해시 순서로 Tokyo/Taipei를 번갈아 뽑는다. 새 라벨 생성이나 threshold 완화는 하지 않았다.','',
              '| 샘플러 | Tokyo 입력/고유 이미지 | Taipei 입력/고유 이미지 |',
              '|---|---:|---:|']
    for arm,r in exposure.items():lines.append(f'| {arm} | {r["Tokyo"]["draws"]}/{r["Tokyo"]["unique_images"]} | {r["Taipei"]["draws"]}/{r["Taipei"]["unique_images"]} |')
    lines += ['', '**균형이 개선된 것은 입력 노출 수이며 Tokyo 장면 수는 4개 그대로다.** Tokyo 반복 사용과 같은 예산 내 Taipei 장면 노출 감소(56→40)가 함께 발생한다. 이 작은 비교를 순수한 도시 균형 효과나 일반화 개선의 증명으로 해석하지 않는다. 학습 순서와 표본은 각 run의 `training_draws.csv`에 고정되어 있다.','',
              '선택 규칙은 전체 및 두 도시 각각의 <10m 성공률·heading 유효율·평균 heading 오차가 공개 baseline보다 악화되지 않아야 한다. 통과 후보 중 전체 성공률→raw 평균 위치 오차→heading 평균 순으로 고르고 공개 baseline도 후보로 둔다. 기존과 같은 64장(도시별 32), 매 5 step checkpoint만 사용했다.','',
              '| 모델/step | 도시 | <10m | raw 평균 m | heading 평균 ° | baseline 대비 heading ° | guard 통과 |',
              '|---|---|---:|---:|---:|---:|---|']
    for arm,step in show:
        for r in val:
            if r['arm']==arm and int(r['step'])==step:
                lines.append(f'| {arm}/{step} | {r["city"]} | {pct(r["success_under10m"])} | {f(r["raw_mean_m"])} | {f(r["heading_mean_deg"])} | {float(r["heading_delta_vs_public"]):+.3f} | {r["guard_eligible"]} |')
    lines += ['',f'**Validation 최종 후보: {chosen["arm"]} step {chosen["step"]}.** 균형 sampler의 위치 성공률 최고점 step5는 60.94%지만 heading 평균이 24.48°→31.35°(Tokyo 41.34°→55.07°)로 나빠져 거절됐다. 균형 sampler의 4개 checkpoint 모두 guard를 통과하지 못했다. natural step15는 성공률 59.38%, heading 22.78°로 validation 후보가 됐다. 이는 64장·한 seed·한 번의 작은 실험에서 얻은 선택 결과다. 새 후보의 독립 test 성능을 주장하지 않으며, 프로젝트 기본 공개 모델은 교체하지 않았다.','',
              '개별 run의 `best.json`은 기존 위치 우선 진단값이다. **이번 후속 실험의 최종 선택은 [validation_selection.json](validation_selection.json)**이 정의한다. test 결과 파일이나 속도 표를 이 selector가 읽지 않는다. [전체 validation 지표](validation_followup_metrics.csv), [표본별 heading 변화](validation_heading_paired.csv), [학습 노출 수](training_exposure.json), `train_natural/`와 `train_city_balanced/`의 로그·checkpoint·gradient 검사가 남아 있다.','',
              '![Validation 위치와 heading](validation_followup.png)','',
              '## 5. 반복 속도 측정과 연산/탐색 분리','',
              '기존 public/step100 두 모델을 같은 validation 8장(도시별 4)에서 각각 5회 반복했다. 모델·mode별 3회 warmup 후 AB/BA 순서를 번갈아 실행했다. 동일 RTX A6000 UUID, FP32, batch1, TF32 off, CUDA 전후 동기화이며 학습/다른 GPU 진단은 끝난 뒤 실행했다. RGB는 미리 읽되 전체 pipeline 안에서 feature cache를 사용하지 않았다. 파일 I/O와 weight load는 제외했다. 원래 시험 128장과 다른 표본이므로 절대 시간을 직접 대체하지 않는다.','',
              '| 모드 | 모델 | 관측 수 | 평균 s | p50 s | p95 s | 평균 탐색 각도 | 각도당 전체 비용 s |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in speed:lines.append(f'| {r["mode"]} | {r["model"]} | {r["n"]} | {r["mean"]:.4f} | {r["p50"]:.4f} | {r["p95"]:.4f} | {r["mean_angles"]:.3f} | {r["cost_per_angle_s"]:.4f} |')
    lines += ['', '| CUDA stream elapsed | 모델 | 반복 수 | 평균 ms | p50 ms | p95 ms |',
              '|---|---|---:|---:|---:|---:|']
    for r in compute:lines.append(f'| {r["mode"]} | {r["model"]} | {r["n"]} | {r["mean"]:.3f} | {r["p50"]:.3f} | {r["p95"]:.3f} |')
    lines += ['', 'matcher_only는 같은 cached keypoint/descriptor 값, 512×512 대응 행렬, 고정 tensor shape에서 feature 추출·MAGSAC·탐색을 제외해 CUDA event로 측정했다(도시별 한 입력, 5 blocks×100 passes). detector_descriptor_pair는 GPU에 미리 놓인 UAV/map tensor로 검출·기술 연산을 측정했다(5×3 passes×2입력). 이는 stream elapsed 시간이며 profiler의 kernel duration 합계와 동일하다고 주장하지 않는다.','',
              f'기존 test 단일 측정의 평균 각도는 {old_a["mean_angles"]:.3f}→{old_b["mean_angles"]:.3f}, 전체 시간 차이는 {old_decomp["observed_delta_s"]:+.5f}s였다. 공개 모델의 각도당 비용을 고정한 산술 분해에서 각도 수 증가분은 {old_decomp["angle_count_component_s"]:+.5f}s, 나머지 각도당 비용 차이는 {old_decomp["per_angle_cost_component_s"]:+.5f}s다. 나머지는 신경망 연산만이 아니라 CPU 기하·전송·GPU 상태·파이썬 overhead도 포함하므로 학습으로 신경망이 느려졌다는 증거로 쓰지 않는다.','',
              f'새 반복 validation 측정의 분해: {benchmark["decomposition"]}. 각 round의 paired 차이는 [paired_rounds.csv](benchmark/paired_rounds.csv), 모든 표본의 시간·각도·선택 각도는 [pipeline_repeats.csv](benchmark/pipeline_repeats.csv), CUDA 반복 원자료는 [cuda_compute_repeats.csv](benchmark/cuda_compute_repeats.csv), GPU UUID/온도/clock과 조건은 [run.json](benchmark/run.json)에 있다.','',
              '## 재현 명령과 검증','',
              '저장소 루트, 동일 `.venv-gpu/bin/python`을 사용하며 GPU 명령은 GPU가 노출된 셸에서 실행한다. Matplotlib 3.10.8을 추가했다. 기존 데이터·가중치·시험 CSV·기존 checkpoint는 덮어쓰지 않았다.','',
              '```bash',
              'PY=/home/gpu_02/loma-week2-20261110/.venv-gpu/bin/python',
              'F=/tmp/bearing-followup-new',
              'mkdir "$F"',
              'cp finetune/bearing_loma/artifacts/followup_v1/protocol.json "$F/protocol.json"',
              '$PY -m finetune.bearing_loma.followup.analyze --out "$F"',
              '$PY -m finetune.bearing_loma.train --config finetune/bearing_loma/configs/followup_natural.json --labels finetune/bearing_loma/artifacts/labels_gpu_128_v1 --splits finetune/bearing_loma/artifacts/splits_v1 --out "$F/train_natural" --device cuda --validation-n 64',
              '$PY -m finetune.bearing_loma.train --config finetune/bearing_loma/configs/followup_city_balanced.json --labels finetune/bearing_loma/artifacts/labels_gpu_128_v1 --splits finetune/bearing_loma/artifacts/splits_v1 --out "$F/train_city_balanced" --device cuda --validation-n 64',
              '$PY -m finetune.bearing_loma.followup.select_validation --out "$F"',
              '$PY -m finetune.bearing_loma.followup.diagnose --out "$F"',
              '$PY -m finetune.bearing_loma.followup.benchmark --out "$F"',
              '$PY -m finetune.bearing_loma.followup.finalize --out "$F"',
              '```','',
              '새 report 디렉터리를 쓰면 protocol/heading_cases.json도 먼저 생성·복사하고 경로를 일관되게 지정한다. 실행 도구들은 기존 출력 덮어쓰기를 막으므로 재실행에는 새 출력 경로가 필요하다. 분석/selector의 기본 입력은 이 실험 산출물 경로로 고정되어 있으며 다른 run을 비교할 때 경로와 프로토콜도 새 버전으로 고정해야 한다.','',
              '## 확대 전 판단','',
              '도시별 학습 노출 수만 균등화하는 확대는 지지되지 않는다. Tokyo 승인 표본의 고유 공간·장면·회전 지지가 좁고 승인율이 낮으며, 이번 균형 실험은 위치 성공률 상승과 heading 악화를 동시에 보였다. 다음 데이터 확보는 **train 도시 안의 미탐색 공간/촬영 그룹을 늘리되 현 품질 기준을 유지**하는 방향이어야 한다. 새 기준·추론 안정화가 필요하다면 train/validation에서 별도 검증하고, 이 시험 진단을 바탕으로 직접 선택하지 않는다. 이번에는 장시간 전체 학습을 시작하지 않았다.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    package_versions={name:md.version(name) for name in ('torch','torchvision','numpy','scipy','matplotlib','opencv-python-headless')}
    dump(OUT/'reproducibility.json',dict(versions=package_versions,original_test_unchanged=unchanged,
                                        implementation_sha256={str(p.relative_to(HERE)):sha(p) for p in list((HERE/'followup').glob('*.py'))+[HERE/'train.py']},
                                        config_sha256={p.name:sha(p) for p in (HERE/'configs').glob('followup*.json')},
                                        protocol_sha256=sha(OUT/'protocol.json'),test_diagnosis_used_for_selection=False))
    print('Report:',OUT/'REPORT.md');print('selected',chosen['arm'],chosen['step'])

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(OUT));a=p.parse_args();OUT=Path(a.out);main()
