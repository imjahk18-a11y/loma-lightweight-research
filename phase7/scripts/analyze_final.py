"""Frozen final comparison: 900 unique paired samples, five latency repetitions."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark import CFG,source_identity,sha,dump
from analyze_phase6 import read,summarize

def cluster_interval(base,candidate,map_keys,seed=20261107):
    diff=candidate.success_10m.astype(float)-base.success_10m.astype(float)
    group=pd.DataFrame({'delta':diff.to_numpy(),'map':map_keys})
    sums=group.groupby('map').delta.sum().to_numpy();counts=group.groupby('map').delta.count().to_numpy()
    rng=np.random.default_rng(seed);index=rng.integers(0,len(sums),size=(10000,len(sums)))
    boot=100*sums[index].sum(1)/counts[index].sum(1)
    return np.quantile(boot,[.025,.975]),len(sums)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=ROOT/'runs/phase6_final_v1')
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    matrix,conditions,failed=read(a.run)
    freeze=json.loads((ROOT/'analysis/phase6_freeze.json').read_text())
    if matrix['phase']!='final' or matrix['kmin']!=100 or matrix['kmax_exclusive']!=1000 or matrix['repetitions']!=5:raise ValueError('Wrong final range or repeat count')
    if matrix['source_hashes']!=freeze['source_hashes'] or freeze['protocol']!=CFG or source_identity()!=freeze['source_hashes']:raise ValueError('Frozen inference code/config differs')
    if failed or set(conditions)!={c['name'] for c in CFG['conditions']}:raise ValueError(f'Final condition missing/failed: {failed}')
    for name,r in conditions.items():
        if len(r['accuracy'])!=900 or len(r['timings'])!=4500:raise ValueError('Latency repetitions inflated unique n or sample coverage is wrong')
        if r['identity']['source_hashes']!=freeze['source_hashes']:raise ValueError('Unfrozen child source')
    summarize([a.run],a.out)
    primary=pd.read_csv(a.out/'comparison.csv')
    maps=pd.read_csv(ROOT/'phase7/analysis/map_identity_manifest.csv').set_index('k').loc[list(range(100,1000)),'map_pixel_sha256'].to_numpy()
    baseline=conditions['A_full_fp32']['accuracy'];sensitivity=[]
    for name,r in conditions.items():
        ci,n=cluster_interval(baseline,r['accuracy'],maps)
        sensitivity.append({'condition':name,'n_unique_queries':900,'n_map_clusters':n,
            'accuracy_delta_mapcluster_ci95_low_pp':float(ci[0]),'accuracy_delta_mapcluster_ci95_high_pp':float(ci[1]),
            'role':'supplementary dependence sensitivity; frozen primary per-k paired CI not replaced'})
    pd.DataFrame(sensitivity).to_csv(a.out/'map_cluster_sensitivity.csv',index=False)
    primary=primary.merge(pd.DataFrame(sensitivity),on='condition',how='left')
    primary['accuracy_noninferiority_primary_margin_met']=primary.accuracy_delta_ci95_low_pp.ge(-1.)
    primary['compute_speed_target_met']=primary.compute_speedup.ge(1.5)
    primary['lightweight_size_target_met']=(primary.params<=341523567*.2)&(primary.checkpoint_bytes<=757888113*.2)
    primary['all_lightweight_targets_met']=primary.accuracy_noninferiority_primary_margin_met & primary.compute_speed_target_met & primary.lightweight_size_target_met
    primary.to_csv(a.out/'final_comparison.csv',index=False)
    dump(a.out/'final_validation.json',{'unique_n_per_condition':900,'timing_n_per_condition':4500,
        'total_timing_rows':22500,'repeated_predictions_identical':True,'frozen_code_configuration_preserved':True,
        'frozen_file_sha256':sha(ROOT/'analysis/phase6_freeze.json'),'primary_test':'exact McNemar paired by k, Holm4 correction',
        'primary_intervals':'10,000 paired query bootstrap; latency repeats clustered by k',
        'supplementary_intervals':'10,000 paired map-cluster bootstrap due reused satellite blocks',
        'frozen_accuracy_margin_pp':1.,'frozen_speed_target':1.5,
        'development_primary_candidate':freeze['primary_accuracy_eligible_condition'],
        'development_primary_candidate_in_final_five':freeze['primary_accuracy_eligible_condition'] in conditions,
        'candidate_or_threshold_retuned_after_final':False,'lightweight_conditions_passing_all_frozen_targets':primary.loc[primary.all_lightweight_targets_met,'condition'].tolist(),
        'F_fastpath_final_run':'not requested/executed; development result cannot be labeled final900',
        'navigation_hardware_generalization':False})
    print(primary[['condition','success_count','success_10m_pct','compute_mean_ms','compute_median_ms','compute_p95_ms','accuracy_delta_pp','accuracy_delta_ci95_low_pp','accuracy_delta_ci95_high_pp','mcnemar_p_holm','all_lightweight_targets_met']].to_string(index=False))

if __name__=='__main__':main()
