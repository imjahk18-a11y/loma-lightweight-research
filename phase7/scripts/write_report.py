"""Render completed final900 results and separate development-cache measurements."""
import json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'phase7'
LABEL={'A_full_fp32':'Full FP32','B_full_bf16':'Full BF16 AMP','C_full_fp16':'Full FP16 AMP','D_b128_fp32':'B128 FP32','E_b128_fp16':'B128 FP16 AMP'}

def md(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])

def main():
    final=pd.read_csv(P/'final_analysis/final_comparison.csv')
    cache=pd.read_csv(P/'cache_development_analysis/cache_comparison.csv')
    conditional=pd.read_csv(P/'cache_development_analysis/conditional_latency.csv')
    costs=pd.read_csv(P/'cache_development_analysis/cache_costs.csv')
    proof=json.loads((P/'cache_development_analysis/parity.json').read_text())
    reuse=json.loads((P/'analysis/map_reuse.json').read_text())
    validation=json.loads((P/'final_analysis/final_validation.json').read_text())
    base=final[final.condition=='A_full_fp32'].iloc[0]
    b128=final[final.condition=='E_b128_fp16'].iloc[0]
    table=[];stats=[];io=[]
    for row in final.to_dict('records'):
        table.append([LABEL[row['condition']],f"{row['params']/1e6:.3f}M",f"{row['weight_MB']:.3f}",
            f"{row['compute_mean_ms']:.3f} / {row['compute_median_ms']:.3f} / {row['compute_p95_ms']:.3f}",
            f"{row['fps_compute']:.3f}",f"{row['peak_allocated_mib']:.1f} / {row['peak_reserved_mib']:.1f}",
            f"{int(row['success_count'])}/900 ({row['success_10m_pct']:.3f}%)",f"{row['mean_error_m']:.3f}"])
        stats.append([LABEL[row['condition']],f"{row['accuracy_delta_pp']:.3f} [{row['accuracy_delta_ci95_low_pp']:.3f}, {row['accuracy_delta_ci95_high_pp']:.3f}]",
            f"[{row['accuracy_delta_mapcluster_ci95_low_pp']:.3f}, {row['accuracy_delta_mapcluster_ci95_high_pp']:.3f}]",
            f"{int(row['recovered'])}/{int(row['regressed'])}",f"{row['mcnemar_p']:.6g}",
            '—' if row['condition']=='A_full_fp32' else f"{row['mcnemar_p_holm']:.6g}",f"{row['compute_speedup']:.3f}"])
        io.append([LABEL[row['condition']],f"{row['disk_mean_ms']:.3f} / {row['disk_median_ms']:.3f} / {row['disk_p95_ms']:.3f}",f"{row['io_mean_ms']:.3f}",f"{row['model_init_sec']:.3f}"])
    cache_rows=[]
    for row in cache.to_dict('records'):
        cache_rows.append([row['dtype'],row['mode'],f"{row['mean_compute_ms']:.3f} / {row['median_compute_ms']:.3f} / {row['p95_compute_ms']:.3f}",
            f"{row['mean_disk_e2e_ms']:.3f}",f"{row['fps_compute']:.3f}",
            'N/A' if row['mode']=='uncached' else f"{row['cache_hit_pct']:.1f}%",f"{row['speedup_same_precision_reference']:.3f}",
            f"{row['gpu_peak_allocated_mib']:.1f}",f"{row['max_cache_payload_mib']:.3f}",f"{row['success_10m_pct']:.1f}%"])
    warm=[]
    for row in conditional[conditional['mode']=='online'].to_dict('records'):
        warm.append([row['dtype'],row['subset'],int(row['unique_queries']),int(row['timing_rows']),
            f"{row['mean_compute_ms']:.3f} / {row['median_compute_ms']:.3f} / {row['p95_compute_ms']:.3f}",f"{row['reference_same_query_mean_ms']:.3f}",
            f"{row['speedup_same_query_subset']:.3f}",f"{row['peak_allocated_mib']:.1f}"])
    build=[]
    for row in costs.to_dict('records'):
        build.append([row['dtype'],row['mode'],f"{row['mean_reference_total_compute_ms_per_pass']:.2f}",f"{row['mean_workload_total_compute_ms_per_pass']:.2f}",
            f"{row['mean_net_saved_ms_per_pass_including_miss_builds']:.2f}",f"{row['mean_map_build_gpu_ms_per_pass']:.2f}",
            f"{row['mean_cache_clone_store_gpu_ms_per_pass']:.2f}",f"{row['mean_key_hash_cpu_ms_per_pass']:.2f}",int(row['actual_snapshot_file_bytes'])])
    # Interpret frozen engineering targets, not a new accuracy threshold after observing final.
    all_met=final.loc[final.all_lightweight_targets_met,'condition'].tolist()
    accuracy_compatible=final.loc[final.accuracy_noninferiority_primary_margin_met].sort_values('compute_mean_ms')
    fastest=LABEL[accuracy_compatible.iloc[0].condition]
    recommendation='동결된 경량화·정확도·속도 목표를 모두 만족한 B128 후보가 없어, 정확도 우선 기준은 Full FP32로 유지한다.' if not all_met else f'동결 목표를 만족한 사전 선언 후보는 {all_met}이며, 개발에서 동결한 주 후보와 구분해 검토한다.'
    report=f'''# LoMa Phase7 — 최종900개 및 지도 feature cache 실측 (2026-11-03)

**최종 k100~999의 다섯 조건×5회 latency 측정과, 이후 별도의 캐시 개발 k0~99 실험을 완료했다. 최종 정확도 n은 조건당900개이고 4,500개가 아니다. Git·학습·fine-tuning·기존 프로젝트/데이터/가중치/Phase6 결과 수정은 하지 않았다.**

## 판단

{recommendation} 정확도 기준(성공률 차이95% paired CI 하한≥−1%p)을 만족하는 사전 선언 조건 중 가장 빠른 것은 **{fastest}**다. 이는 그 조건이 모든 속도·크기 목표도 만족한다는 뜻이 아니다. 원래 목표는 compute1.5배 이상 가속, 경량화 주장에는 파라미터·checkpoint bytes80% 이상 감소였다. [동결 기록](../analysis/phase6_freeze.json)을 바꾸지 않았다.

B128 FP16 최종 성공률은 {b128.success_10m_pct:.3f}%이고 Full FP32는 {base.success_10m_pct:.3f}%다. 속도비는 {b128.compute_speedup:.3f}배다. B128의 정확도 손실을 숨기거나 이 모델이 우수한 최종 모델이라고 주장하지 않는다. 개발에서 선택한 F_fastpath는 요청한 최종5조건에 포함되지 않아900개 결과를 만들지 않았다. 그100개 개발 결과를 최종900개 실측으로 표시하지 않는다.

## 최종 정확도·크기·latency·VRAM

조건: RTX A6000 GPU0, batch1, 동일 Singapore900개, angle0·scale1·MAGSAC3px·keypoints2048. UAV256²/지도512²→기존14배수 resize252²/504², 동일 좌표 복원/−0.5 offset. GT heading은 추론에 입력하지 않는다. 원래 clip[-1,1]·추정없음=중앙 대체 규칙, 성공은 **위치 오차<10m**다.

{md(['Model','Params','Weight MB','Compute mean / median / P95 ms','FPS compute','Peak allocated / reserved MiB','Success <10m','평균 오차 m'],table)}

5회 반복은 속도 측정용으로 총22,500개 timing row다. 정확도와 오차는 동일900개 예측 한 벌을 사용하며 반복 간 대응점 hash·inlier·좌표 동일성을 확인했다. 공식 pretrained strict load missing/unexpected0, 실제 Conv/Linear dtype 감사와 feature/score/좌표 finite guard를 통과했다.

Full BF16/FP16은 **FP32 master parameters를 사용하는 AMP**다. 내부global·instance autocast/dtype와 FrozenDINOv2 입력 dtype까지 통제했고 FP32에서는 AMP/TF32를 껐다. 원본 Full checkpoint의 DINOv2 tensor304,368,640개는 BF16 저장이므로 FP32 산술이 원래 가중치 정밀도를 복원하는 것은 아니다. 파라미터 수와 파일 크기를 혼동하지 않는다. AMP 자체는 원본 파일 크기를 줄이지 않는다.

MB=10⁶bytes, MiB=2²⁰bytes다. VRAM은 torch의 tensor allocated/reserved peak이며 driver/context 전체 메모리와 다르다. 모델·warm-up·채점·CSV 저장은 headline latency에서 제외한다. finite 검사용 CUDA 비용은 모든 조건에 포함하며 stage profiler/dtype hooks는 headline timing에 넣지 않았다. 조건은 프로세스별로 분리했고 반복별 Latin order로 순서를 바꿨다.

## 파일 I/O 및 초기화 분리

{md(['Model','Disk E2E mean / median / P95 ms','I/O mean ms','model init mean sec'],io)}

Compute E2E는 이미 decode된 RGB 두 장에서 pose 반환까지, Disk E2E는 두 JPEG 파일 읽기·decode부터 pose까지다. CUDA synchronize를 앞뒤로 적용했다. OS warm-cache 조건이고 서버 cache를 비우지 않았다. model init에는 체크포인트 검증·CPU 구성·strict load·GPU 이동이 포함되며 Python 전체 startup과 다르다. FPS는 해당 mean latency의 역수이며 실제 카메라/항법 loop 처리량으로 일반화하지 않는다.

## 정확도 손실 신뢰구간과 짝지은 검정

차이는 조건−Full FP32이고, 음수는 성공률 하락이다. primary CI는 고유k900개 paired bootstrap10,000회다. McNemar exact를 같은k에 적용하고 baseline 외4개 비교에는 Holm 보정했다. 같은 지도에 여러UAV 샘플이 있어 map-pixel cluster bootstrap을 보조 민감도 분석으로 추가했다. 보조CI로 원래 채택 기준을 바꾸지 않았다. CI는 비율의 동시구간이 아니며 McNemar 비유의성은 동등성 증명이 아니다.

{md(['Model','성공률 차이 %p [primary95%CI]','map-cluster95%CI','복구/악화','McNemar p','Holm4 p','Compute speedup'],stats)}

최종 결과를 본 뒤 threshold·scale·heading·keypoint·precision을 재튜닝하지 않았다. `analysis/phase6_freeze.json`의 hash와 설정을 그대로 사용했다. k100~999는 E3/E4에서 이미 사용한 재사용 benchmark로, 완전히 새로 수집한 미노출 test set이라고 주장하지 않는다.

## 지도 feature cache 가능성·실제 적용 범위

전체 1,000개에는 서로 다른 UAV 영상 1,000개와 고유 지도 블록 223개가 있다. 이는 지도 재사용 가능성의 정적 증거이며 항법 적중률의 증거는 아니다. 개발 100개에는 고유 지도 84개가 있고, 원래 k 순서와 빈 LRU64에서는 과거 요청에 의한 적중이 15회다. GT 위치와 Heading은 key 계산이나 캐시 채우기에 사용하지 않았다. 모델·checkpoint/code·정밀도·전처리·keypoint 설정과 **현재 받은 RGB 지도 픽셀**로 key를 계산한다.

캐시 값은 지도 DaD keypoints와 **matching 이전** DeDoDe descriptors다. UAV feature와 pair-dependent transformer 결과, 위치 추정값은 캐시하지 않는다. 같은 위성 픽셀·모델 버전·전처리·정밀도가 다시 요청될 때만 재사용한다. 이 구조는 실제 항법에서 map selector가 같은 지도 블록을 다시 요청할 경우에 사용할 수 있다.

단, 현재는 T1이 정답 블록을 제공한다. random evaluation k는 실제 flight time 순서가 아니며 trajectory/selector log가 없다. **정답 블록을 미리 알아 미래 요청을 prefill하거나 hit가 많아지도록 순서를 정렬하지 않았다. 아래 hit율과 속도는 T1 요청열 조건부 결과이고 실제 항법 성능이 아니다.** 실제 적용에는 GT를 사용하지 않는 selector가 전달한 tile ID/version과 실시간 요청 trace로 다시 검증해야 한다.

## 별도 개발100개 cache 비교 — BF16/FP16

최종 평가가 정상 완료된 뒤 수행한 별도 개발 실험이다. 조건마다 고유 100샘플을 5회 측정했고 batch 1, angle 0, MAGSAC 3px와 동일 모델·정밀도를 유지했다. 미적용은 캐시를 사용하지 않고, cold는 매 요청 전에 캐시를 비우며, online은 빈 LRU64에서 원래 k 순서를 따른다. 캐시를 끈 상태에서 10회 warm-up한 뒤 다시 완전히 비웠다. 용량은 64 entry와 payload 256MiB 한도로 고정했다.

{md(['Precision','Mode','Compute mean / median / P95 ms','Disk mean ms','FPS','Hit rate','Speedup vs same precision','Peak allocated MiB','Max cache payload MiB','Dev success'],cache_rows)}

각 dtype의 캐시미적용 예측이 원래 Phase6 동일정밀도 예측과 같음을 확인했고, cold/online도 uncached의 모든100개×5회에서 matched points hash·inlier·pose·오차·성공이 동일하다: **{proof['all_pairs_identical']}**. 이 정확성 검증은 cache개발100개에 대한 것이며 cache를 최종900개에 적용해 측정한 정확도라고 표시하지 않는다. 모델 FP16/BF16 자체의 최종 정확도 차이는 위900개 표를 따른다.

별도 untimed unit에서는 같은 현재요청을2회 호출해 miss→hit와 동등성을 검사한 뒤 cache를 다시 비웠다. 그unit의100%hit를 benchmark나 navigation hit-rate에 포함하지 않았다. 캐시가 hit해도 현재 구현은 지도 파일 읽기/H2D/resize를 유지하고 detector/descriptor만 생략하므로, 다른 최적화 효과를 섞지 않았다.

## 자연발생 cold miss / warm hit 분리

{md(['Precision','Online subset','고유 queries','Timing rows','Mean / median / P95 ms','동일 query uncached mean ms','동일 subset speedup','Peak allocated MiB'],warm)}

warm-hit 속도는 과거에 이미 요청한 블록에 한정된다. 그것을 모든 요청의 처리 시간으로 제시하지 않는다. online 전체 평균은 miss/build 비용과실제15%적중률을 모두포함한다. P95도이표의작은고유부분집합조건부값이며실제비행latency tail을입증하지않는다.

## 구축 비용·저장 공간·메모리

아래 total은 개발100개 순서 전체당평균ms다. map build GPU시간은 miss에서 필요한feature계산시간으로 baseline도첫요청에서필요한비용이다. 추가clone/hash비용과구분하며 net saved에서build를두번빼지않았다.

{md(['Precision','Mode','uncached total ms','workload total ms','net saved ms','miss map-build GPU ms','clone/store GPU ms','key hash CPU ms','대표 disk snapshot bytes'],build)}

캐시는 GPU-resident LRU이고 디스크에서 feature를 불러오는persistent lookup은 구현하지 않았다. 대표 실제entry를timing후직렬화해파일bytes와직렬화시간을기록했다. 이는모델가중치나원본영상복사가아니다. 출력descriptor가FP32이므로 AMP FP16이라고cachepayload가절반이되는것은아니다. GPUpayload와torch peak,대표disk저장량을구분했다. CPUindex/audit metadata는 shallow bytes로별도기록했고전체프로세스RAM측정이라고부르지않는다.

캐시는 모델의 파라미터 수나 파일 크기를 줄이지 않는다. Warm hit에서는 지도 feature 계산을 생략할 수 있지만 전체 stream에서는 GPU entry 보관 때문에 최대 VRAM이 늘 수 있다. 정확도를 보존하는 연산 재사용과 모델 경량화를 구분한다.

## 재현 및 보존

```bash
cd @RESEARCH_ROOT@
P=@PYTHON@
# 아래는 이미 실행한 최종 명령. 기존출력경로로다시실행하지않는다.
# "$P" -B scripts/run_matrix.py --phase final --out runs/phase6_final_v1 \\
#   --gpu 0 --freeze analysis/phase6_freeze.json --execute-final
# 새분석경로로재계산할때:
"$P" -B phase7/scripts/analyze_final.py --run runs/phase6_final_v1 --out phase7/final_analysis_new
"$P" -B phase7/scripts/analyze_cache.py --cohort phase7/runs/cache_development_v1 --out phase7/cache_analysis_new
```

캐시GPU재실행은`cache_matrix.py --stage smoke --out <새경로>`→`analyze_cache.py`의parity통과후`--stage development --smoke <검증된smoke>`순서다. cold/warm/context source hashes, raw CSV, CUDA dtype/strict-load·finite검사와cohort별로그를모두보존한다. 데이터/가중치는기존경로를읽고캐시featuresnapshot만새phase7결과에쓴다. Git명령·commit·push·PR·서버환경설치·다른프로세스종료는하지않았다.

최종원본: `../runs/phase6_final_v1/`. 통계: [final_comparison.csv](final_analysis/final_comparison.csv), [paired_statistics.csv](final_analysis/paired_statistics.csv), [map-cluster sensitivity](final_analysis/map_cluster_sensitivity.csv). Cache: [전체](cache_development_analysis/cache_comparison.csv), [cold/warm](cache_development_analysis/conditional_latency.csv), [비용](cache_development_analysis/cache_costs.csv), [parity](cache_development_analysis/parity.json). [보존·최종검증](analysis/phase7_verification.json).

## 다음 최적화 우선순위와 한계

1. 실제항법의GT-free selector 요청 trace를수집하고tile/version key로causal hit율·miss비용·전체E2E를재측정한다. raw픽셀hash·mapH2D까지생략하는최적화는별도검증한다.
2. Full 모델의FP32 master와추론전용BF16/FP16저장방식을분리검증해memory와반복cast비용을줄이는조건을개발데이터에서시험한다. critical normalization/좌표FP32는보존하고weights/출력parity를검증해야한다. 이번동결최종설정을바꿔재평가하지않는다.
3. matching구간의세부kernel/CPUlaunch비용과선택적compile을별도조건으로검증한다. 캐시·모델구조·정밀도를한번에바꾸지않는다.

RTX A6000 결과를 실제 드론 탑재 SoC·Jetson·소형 GPU의 속도, 전력, 열, 메모리 성능으로 일반화하지 않는다. 이번 평가는 single heading, 정답 블록 T1, Singapore 재사용 benchmark 조건이며 실제 항법 성공률은 측정하지 않았다. B128의 정확도 손실과 캐시의 메모리 비용을 함께 보고한다.
'''
    (P/'REPORT.md').write_text(report)
    (P/'README.md').write_text('# LoMa Phase7 로컬 실험\n\n[최종900개 및 cache 실측 보고서](REPORT.md)를 따른다. Phase6 동결파일과 이전 결과는 그대로 보존했다. Git 작업은 수행하지 않는다.\n')
    print(P/'REPORT.md')

if __name__=='__main__':main()
