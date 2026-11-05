"""Exact parity and causal hit accounting for development-only feature-cache cohorts."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark import dump
from map_reuse import lru_trace

def load(cohort):
    matrix=json.loads((cohort/'matrix.json').read_text())
    complete=json.loads((cohort/'completed.json').read_text())
    if not complete['complete'] or complete['failed_conditions']:raise ValueError('A cache condition failed')
    result={}
    for condition in matrix['conditions']:
        dtype,mode=condition['dtype'],condition['mode'];frames=[];metadata=[]
        shared=None
        for repeat in range(matrix['repetitions']):
            folder=cohort/f'{dtype}_{mode}'/f'r{repeat}'
            done=json.loads((folder/'completed.json').read_text())
            probe=json.loads((folder/'cache_unit.json').read_text())
            model=json.loads((folder/'model.json').read_text())
            prov=json.loads((folder/'provenance.json').read_text())
            if not done['complete'] or not all(probe[k] for k in ['first_miss','second_hit','predictions_identical']):raise ValueError('Untimed real cache-hit unit check failed')
            if not model['pretrained_loaded'] or any(model['strict_keys'].values()):raise ValueError('Model checkpoint not strictly validated')
            identity={k:prov[k] for k in ['cache_policy','cache_context','reference_runtime_hashes','extension_sources','final_frozen_file_sha256']}
            if shared is not None and shared!=identity:raise ValueError('Cache code/precision/context changed across repetitions')
            shared=identity
            if prov['GT_pose_or_heading_used_by_inference'] or prov['future_map_features_prefilled']:raise ValueError('Oracle or future-prefilled cache not allowed')
            d=pd.read_csv(folder/'samples.csv')
            if list(d.k)!=list(range(matrix['n'])) or d.repetition.ne(repeat).any():raise ValueError('Wrong/duplicate development queries')
            if not np.isfinite(d[['compute_e2e_ms','disk_e2e_ms','position_error_m']]).all().all():raise ValueError('Invalid measurements')
            expected=lru_trace(list(d.map_pixel_sha256),64)
            if mode=='online' and list(d.cache_hit)!=[x['cache_hit'] for x in expected]:raise ValueError('Online hit pattern is not causal LRU')
            if mode!='online' and d.cache_hit.any():raise ValueError('Cold/reference mode hit an unexpected cache entry')
            if not done['cache_empty_after_warmup']:raise ValueError('Warmup leaked map entries into measurements')
            if mode=='uncached':
                reference_name='B_full_bf16' if dtype=='bf16' else 'C_full_fp16'
                original=pd.read_csv(ROOT/'runs/phase6_development_v1'/reference_name/f'r{repeat}'/'samples.csv').iloc[:matrix['n']]
                if not d.matched_sha256.equals(original.matched_sha256) or not d.n_inl.equals(original.n_inl) or not np.allclose(d[['pred_x','pred_y','pred_theta']],original[['pred_x','pred_y','pred_theta']],atol=1e-9,rtol=0,equal_nan=True):
                    raise ValueError('Cache-study uncached baseline differs from the original same-precision backend')
            frames.append(d);metadata.append(done)
        baseline=frames[0].set_index('k')
        for frame in frames[1:]:
            other=frame.set_index('k')
            if not baseline.matched_sha256.equals(other.matched_sha256) or not baseline.n_inl.equals(other.n_inl) or not np.allclose(baseline[['pred_x','pred_y','pred_theta']],other[['pred_x','pred_y','pred_theta']],atol=1e-9,rtol=0,equal_nan=True):
                raise ValueError('Repeated cache/reference predictions differ')
        result[(dtype,mode)]={'data':pd.concat(frames,ignore_index=True),'metadata':metadata,'identity':shared}
    return matrix,result

def parity(results):
    checks=[]
    for dtype in ['bf16','fp16']:
        baseline=results[(dtype,'uncached')]['data'].set_index(['repetition','k']).sort_index()
        for mode in ['cold','online']:
            if results[(dtype,'uncached')]['identity']!=results[(dtype,mode)]['identity']:raise ValueError('Cache and reference code/context differ')
            candidate=results[(dtype,mode)]['data'].set_index(['repetition','k']).sort_index()
            if not baseline.index.equals(candidate.index):raise ValueError('Unpaired cache comparison')
            exact=baseline.matched_sha256.equals(candidate.matched_sha256) and baseline.n_inl.equals(candidate.n_inl) and baseline.success_10m.equals(candidate.success_10m)
            exact=exact and bool(np.allclose(baseline[['pred_x','pred_y','pred_theta','position_error_m']],candidate[['pred_x','pred_y','pred_theta','position_error_m']],atol=1e-9,rtol=0,equal_nan=True))
            checks.append({'dtype':dtype,'mode':mode,'n_pairs':len(candidate),'unique_queries':candidate.index.get_level_values('k').nunique(),'identical':exact})
    return {'all_pairs_identical':all(x['identical'] for x in checks),'checks':checks,'navigation_claim':False}

def summarize(cohort,out):
    matrix,results=load(cohort);proof=parity(results)
    dump(cohort/'parity.json',proof)
    if not proof['all_pairs_identical']:raise ValueError('Feature cache changed prediction')
    out.mkdir(parents=True,exist_ok=False)
    rows=[];conditional=[];costs=[]
    for (dtype,mode),record in results.items():
        d=record['data'];reference=results[(dtype,'uncached')]['data'].set_index(['repetition','k']).sort_index()
        paired=d.set_index(['repetition','k']).sort_index()
        reps=matrix['repetitions'];accuracy=d[d.repetition==0]
        row={'dtype':dtype,'mode':mode,'unique_queries':matrix['n'],'timing_rows':len(d),'repetitions':reps,
            'mean_compute_ms':float(d.compute_e2e_ms.mean()),'median_compute_ms':float(d.compute_e2e_ms.median()),'p95_compute_ms':float(d.compute_e2e_ms.quantile(.95)),
            'fps_compute':float(1000/d.compute_e2e_ms.mean()),'mean_disk_e2e_ms':float(d.disk_e2e_ms.mean()),
            'success_10m_pct':float(accuracy.success_10m.mean()*100),'mean_error_m':float(accuracy.position_error_m.mean()),
            'gpu_peak_allocated_mib':float(d.gpu_peak_allocated_mib.max()),'gpu_peak_reserved_mib':float(d.gpu_peak_reserved_mib.max()),
            'cache_hits_per_pass':float(d.cache_hit.sum()/reps) if mode!='uncached' else None,
            'cache_hit_pct':float(d.cache_hit.mean()*100) if mode!='uncached' else None,
            'max_cache_entries':int(d.cache_entries.max()),'max_cache_payload_mib':float(d.cache_payload_bytes.max()/2**20),
            'mean_uav_features_gpu_ms':float((d.uav_detector_gpu_ms+d.uav_descriptor_gpu_ms).mean()),
            'mean_map_features_gpu_ms':float((d.map_detector_gpu_ms+d.map_descriptor_gpu_ms).mean()),
            'mean_matching_gpu_ms':float(d.matching_gpu_ms.mean()),'mean_key_hash_ms':float(d.key_hash_cpu_ms.mean()),
            'speedup_same_precision_reference':float(reference.compute_e2e_ms.mean()/d.compute_e2e_ms.mean())}
        rows.append(row)
        for label,mask in [('cold_miss',~paired.cache_hit),('warm_hit',paired.cache_hit)]:
            subset=paired[mask]
            if mode=='uncached' or subset.empty:continue
            ref=reference.loc[subset.index]
            conditional.append({'dtype':dtype,'mode':mode,'subset':label,'unique_queries':subset.index.get_level_values('k').nunique(),'timing_rows':len(subset),
                'mean_compute_ms':float(subset.compute_e2e_ms.mean()),'median_compute_ms':float(subset.compute_e2e_ms.median()),'p95_compute_ms':float(subset.compute_e2e_ms.quantile(.95)),
                'reference_same_query_mean_ms':float(ref.compute_e2e_ms.mean()),'speedup_same_query_subset':float(ref.compute_e2e_ms.mean()/subset.compute_e2e_ms.mean()),
                'peak_allocated_mib':float(subset.gpu_peak_allocated_mib.max()),
                'interpretation':'conditional on past supplied-map query; not 100% hit navigation throughput'})
        metadata=record['metadata'][0]
        costs.append({'dtype':dtype,'mode':mode,'mean_reference_total_compute_ms_per_pass':float(reference.compute_e2e_ms.sum()/reps),
            'mean_workload_total_compute_ms_per_pass':float(d.compute_e2e_ms.sum()/reps),
            'mean_net_saved_ms_per_pass_including_miss_builds':float((reference.compute_e2e_ms.sum()-d.compute_e2e_ms.sum())/reps),
            'mean_map_build_gpu_ms_per_pass':float(d.map_feature_build_gpu_ms.sum()/reps),
            'mean_cache_clone_store_gpu_ms_per_pass':float(d.cache_clone_store_gpu_ms.sum()/reps),
            'mean_key_hash_cpu_ms_per_pass':float(d.key_hash_cpu_ms.sum()/reps),
            'actual_snapshot_file_bytes':metadata['storage'].get('actual_disk_snapshot_bytes',0),
            'representative_entry_payload_bytes':metadata['storage'].get('resident_entry_payload_bytes',0),
            'persistent_disk_lookup_used':False,'build_core_not_subtracted_twice':True})
    pd.DataFrame(rows).to_csv(out/'cache_comparison.csv',index=False)
    pd.DataFrame(conditional).to_csv(out/'conditional_latency.csv',index=False)
    pd.DataFrame(costs).to_csv(out/'cache_costs.csv',index=False)
    dump(out/'parity.json',proof)
    dump(out/'scope.json',{'scope':'development k0..99 only' if matrix['n']==100 else '5-query correctness smoke only',
        'guaranteed_warm_prefill_for_benchmark':False,'future_GT_block_prefetch':False,'original_k_order':True,'navigation_trace_available':False,
        'warm_hit_latency_not_overall_navigation_latency':True,'gpu_cache_vs_disk_snapshot_distinguished':True,'no_final_configuration_changed':True})
    print(pd.DataFrame(rows).to_string(index=False))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--cohort',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();summarize(a.cohort,a.out)

if __name__=='__main__':main()
