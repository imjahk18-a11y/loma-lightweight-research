"""Summarize measured local cohorts; accuracy units are unique samples, not timing repeats."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from benchmark import CFG,ROOT,dump,source_identity
from source_compatibility import compatible_sources

def read(cohort):
    matrix=json.loads((cohort/'matrix.json').read_text())
    complete=json.loads((cohort/'completed.json').read_text())
    result={};failed={}
    for condition in matrix['conditions']:
        name=condition['name'];frames=[];models=[];profiles=[];identity=None
        for rep in range(matrix['repetitions']):
            folder=cohort/name/f'r{rep}'
            if not(folder/'completed.json').exists():
                failed[name]=json.loads((folder/'FAILED.json').read_text()) if (folder/'FAILED.json').exists() else {'error':'missing completed run'}
                break
            meta=json.loads((folder/'provenance.json').read_text())
            key={k:meta[k] for k in ['source_hashes','samples_sha256','weights','model','dtype','fastpath']}
            env=json.loads((folder/'environment.json').read_text())
            key['hardware']={k:env[k] for k in ['torch','torch_cuda','numpy','opencv','tf32','threads','batch']}
            key['hardware']['gpu_uuid']=env['gpu']['uuid']
            if identity is not None and identity!=key:raise ValueError('Condition identity changed across repeats')
            identity=key
            d=pd.read_csv(folder/'samples.csv')
            if list(d.k)!=list(range(matrix['kmin'],matrix['kmax_exclusive'])):raise ValueError('Missing/duplicate k')
            if not d.status.isin(['ok','no_homography']).all():raise ValueError('Runtime errors in accuracy CSV')
            if d.repetition.ne(rep).any() or d.condition.ne(name).any():raise ValueError('Wrong run labels')
            if not np.array_equal(d.success_10m,d.position_error_m<10):raise ValueError('Wrong success criterion')
            numeric=['position_error_m','compute_e2e_ms','disk_e2e_ms','io_ms','outer_geometry_ms','gpu_peak_allocated_mib','gpu_peak_reserved_mib','n_match','n_inl']
            if not np.isfinite(d[numeric].to_numpy(float)).all() or (d[numeric]<0).any().any():raise ValueError('Invalid measurement')
            model=json.loads((folder/'model.json').read_text())
            if not model['pretrained_loaded'] or any(model['strict_keys'].values()):raise ValueError('Unverified pretrained model')
            frames.append(d);models.append(model)
            if (folder/'profile.csv').exists():profiles.append(pd.read_csv(folder/'profile.csv'))
        if name in failed:continue
        frame=pd.concat(frames,ignore_index=True)
        reference=frames[0].set_index('k')
        consistent=True
        for d in frames[1:]:
            other=d.set_index('k')
            consistent &= bool(reference.matched_sha256.equals(other.matched_sha256))
            consistent &= bool(reference.n_inl.equals(other.n_inl))
            consistent &= bool(np.allclose(reference[['pred_x','pred_y','pred_theta']],other[['pred_x','pred_y','pred_theta']],rtol=0,atol=1e-9,equal_nan=True))
        if not consistent:raise ValueError(f'Repeated accuracy/points inconsistent in {name}')
        result[name]={'timings':frame,'accuracy':reference,'model':models[0],
                      'initialization_seconds':[m['initialization_sec'] for m in models],
                      'profile':pd.concat(profiles,ignore_index=True) if profiles else None,
                      'identity':identity,'repeat_prediction_identical':consistent}
    return matrix,result,failed

def summarize(cohorts,out):
    out.mkdir(parents=True,exist_ok=False)
    all_results={};matrices=[];failed={}
    for cohort in cohorts:
        matrix,results,errors=read(cohort);matrices.append(matrix);failed.update(errors)
        if all_results.keys() & results.keys():raise ValueError('Duplicate condition across cohorts')
        all_results.update(results)
    rows=[];stages=[]
    shared=None
    for name,r in all_results.items():
        common={k:r['identity'][k] for k in ['source_hashes','samples_sha256','hardware']}
        if shared is not None:
            if shared['samples_sha256']!=common['samples_sha256'] or shared['hardware']!=common['hardware'] or not compatible_sources(shared['source_hashes'],common['source_hashes']):
                raise ValueError('Conditions used incompatible code, input manifest or hardware')
        shared=common
        d,b,m=r['timings'],r['accuracy'],r['model']
        row={'condition':name,'model':m['model'],'precision':m['precision'],'params':m['parameters'],
             'checkpoint_bytes':m['checkpoint']['bytes'],'weight_MB':m['checkpoint']['bytes']/1e6,
             'n_unique_samples':len(b),'timing_measurements':len(d),'repetitions':int(d.repetition.nunique()),
             'success_count':int(b.success_10m.sum()),'success_10m_pct':float(b.success_10m.mean()*100),
             'mean_error_m':float(b.position_error_m.mean()),'median_error_m':float(b.position_error_m.median()),
             'inlier_mean':float(b.n_inl.mean()),'inlier_median':float(b.n_inl.median()),
             'compute_mean_ms':float(d.compute_e2e_ms.mean()),'compute_median_ms':float(d.compute_e2e_ms.median()),
             'compute_p95_ms':float(d.compute_e2e_ms.quantile(.95)),'fps_compute':float(1000/d.compute_e2e_ms.mean()),
             'disk_mean_ms':float(d.disk_e2e_ms.mean()),'disk_median_ms':float(d.disk_e2e_ms.median()),
             'disk_p95_ms':float(d.disk_e2e_ms.quantile(.95)),'fps_disk':float(1000/d.disk_e2e_ms.mean()),
             'io_mean_ms':float(d.io_ms.mean()),'outer_geometry_mean_ms':float(d.outer_geometry_ms.mean()),
             'peak_allocated_mib':float(d.gpu_peak_allocated_mib.max()),'peak_reserved_mib':float(d.gpu_peak_reserved_mib.max()),
             'model_init_sec':float(np.mean(r['initialization_seconds'])),
             'model_init_median_sec':float(np.median(r['initialization_seconds'])),
             'repeat_predictions_identical':r['repeat_prediction_identical']}
        if r['profile'] is not None:
            prof=r['profile'];n=prof.k.nunique()
            # Sum repeated D2H transfers per pair before taking averages.
            per=prof.groupby(['k','stage']).agg(wall_ms=('wall_ms','sum'),cuda_event_ms=('cuda_event_ms',lambda x:x.sum(min_count=1)),bytes=('bytes',lambda x:x.sum(min_count=1))).reset_index()
            for stage,group in per.groupby('stage'):
                stages.append({'condition':name,'stage':stage,'n_profile_samples':len(group),
                    'mean_wall_ms':float(group.wall_ms.mean()),'mean_cuda_event_ms':float(group.cuda_event_ms.mean()),'mean_bytes':float(group.bytes.mean())})
            means=per.groupby('stage').wall_ms.mean()
            row['feature_profile_ms']=float(sum(means.get(s,0) for s in ['detector0','detector1','descriptor0','descriptor1']))
            row['descriptor_profile_ms']=float(sum(means.get(s,0) for s in ['descriptor0','descriptor1']))
            row['detector_profile_ms']=float(sum(means.get(s,0) for s in ['detector0','detector1']))
            row['matching_profile_ms']=float(means.get('matching',0))
            row['dinov2_nested_profile_ms']=float(means.get('dinov2_nested',0))
            row['internal_magsac_profile_ms']=float(means.get('internal_magsac',0))
            row['d2h_profile_ms']=float(means.get('device_to_host',np.nan))
        rows.append(row)
    table=pd.DataFrame(rows)
    paired=[]
    if 'A_full_fp32' in all_results:
        base=all_results['A_full_fp32'];b=base['accuracy'];bt=base['timings'].groupby('k').compute_e2e_ms.mean()
        rng=np.random.default_rng(20261103)
        for name,r in all_results.items():
            c=r['accuracy']
            if not c.index.equals(b.index) or not np.allclose(c[['gt_x','gt_y','gt_theta']],b[['gt_x','gt_y','gt_theta']]):raise ValueError('Unpaired sample/GT comparison')
            gain=int((~b.success_10m & c.success_10m).sum());loss=int((b.success_10m & ~c.success_10m).sum())
            diff=(c.success_10m.astype(float)-b.success_10m.astype(float)).to_numpy()
            ct=r['timings'].groupby('k').compute_e2e_ms.mean()
            idx=rng.integers(0,len(b),size=(10000,len(b)))
            ci=np.quantile(diff[idx].mean(1)*100,[.025,.975])
            ratios=bt.to_numpy()[idx].mean(1)/ct.to_numpy()[idx].mean(1)
            paired.append({'condition':name,'recovered':gain,'regressed':loss,
                'accuracy_delta_pp':float(diff.mean()*100),'accuracy_delta_ci95_low_pp':float(ci[0]),'accuracy_delta_ci95_high_pp':float(ci[1]),
                'mcnemar_p':float(binomtest(gain,gain+loss).pvalue) if gain+loss else 1.,
                'compute_speedup':float(bt.mean()/ct.mean()),'speedup_ci95_low':float(np.quantile(ratios,.025)),
                'speedup_ci95_high':float(np.quantile(ratios,.975)),'mean_error_delta_m':float((c.position_error_m-b.position_error_m).mean())})
        ps=pd.DataFrame(paired)
        mask=ps.condition.ne('A_full_fp32');p=ps.loc[mask,'mcnemar_p'].to_numpy();order=np.argsort(p);adjusted=np.empty(len(p));adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)));ps.loc[mask,'mcnemar_p_holm']=adjusted
        table=table.merge(ps,on='condition',how='left')
        ps.to_csv(out/'paired_statistics.csv',index=False)
    table.to_csv(out/'comparison.csv',index=False)
    pd.DataFrame(stages).to_csv(out/'profile_stages.csv',index=False)
    for name,r in all_results.items():r['accuracy'].reset_index().to_csv(out/f'{name}_predictions.csv',index=False)
    dump(out/'analysis.json',{'cohorts':[str(p) for p in cohorts],'failed_conditions':failed,'complete_conditions':list(all_results),
       'accuracy_uses_unique_k':True,'timing_repetitions_clustered_by_sample_for_CI':True,'source_hashes':source_identity(),
       'warning':'Development/smoke data only unless explicitly authorized final run; no inferential generalization from five smoke samples'})
    lines=['# Local LoMa measurements','', 'Accuracy uses one prediction per unique k; five timing repeats do not increase accuracy n.','',
        '| Condition | Params | Weight MB | Compute mean / median / P95 ms | Disk E2E ms | FPS | Peak allocated MiB | Success <10m |',
        '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in table.to_dict('records'):
        lines.append(f"| {r['condition']} | {r['params']:,} | {r['weight_MB']:.3f} | {r['compute_mean_ms']:.3f} / {r['compute_median_ms']:.3f} / {r['compute_p95_ms']:.3f} | {r['disk_mean_ms']:.3f} | {r['fps_compute']:.2f} | {r['peak_allocated_mib']:.1f} | {r['success_count']}/{r['n_unique_samples']} ({r['success_10m_pct']:.2f}%) |")
    if failed:lines+=['','Failed conditions (not scored as ordinary geometric failures):',json.dumps(failed,ensure_ascii=False,indent=2)]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(table.to_string(index=False))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--cohorts',nargs='+',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();summarize(a.cohorts,a.out)

if __name__=='__main__':main()
