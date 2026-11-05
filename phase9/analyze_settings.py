"""Analyze future paired CSVs. Never tune on historical Singapore or pool repeats as n."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from common import csv_read,csv_write,json_write


def read_run(path):
    run=Path(path);rows=csv_read(run/'samples.csv')
    if not json.loads((run/'completed.json').read_text())['complete']:raise ValueError('Incomplete run')
    if not rows:raise ValueError('Empty run')
    grouped=defaultdict(list)
    for r in rows:
        if r['city'] in ['cityc','cityd'] or r['role'] in ['historical_quarantine','spatial_buffer']:raise ValueError('Historical/buffer data cannot select settings')
        if (r['success_10m'].lower()=='true')!=(float(r['position_error_m'])<10):raise ValueError('Success rule differs from strict10m')
        for key in ['model','dtype','condition','keypoints','filter_threshold','role','angle','scale','magsac_threshold']:
            if r[key]!=rows[0][key]:raise ValueError(f'Mixed conditions inside one CSV:{key}')
        grouped[r['sample_id']].append(r)
    result={}
    for sample,items in grouped.items():
        if sorted(int(r['repetition']) for r in items)!=list(range(5)):raise ValueError('Require exactly5 latency repeats per unique sample')
        ref=next(r for r in items if int(r['repetition'])==0)
        for r in items:
            for key in ['row','city','scene_id','role','model','dtype','condition','keypoints','filter_threshold','gt_x','gt_y','matched_sha256','n_match','n_inl','pred_x','pred_y','position_error_m','success_10m','uav_rgb_sha256','block_rgb_sha256']:
                if r[key]!=ref[key]:raise ValueError(f'Repeat identity/prediction changed:{sample}:{key}')
        result[sample]={'raw':ref,'success':ref['success_10m'].lower()=='true',
                        'mean_compute_ms':np.mean([float(r['compute_e2e_ms']) for r in items])}
    if len(result)<2:raise ValueError('At least2 unique samples for paired analysis')
    return rows,result


def paired_bootstrap(delta,groups,nboot=10000,seed=20261103):
    delta=np.asarray(delta,float);rng=np.random.default_rng(seed)
    paired=[]
    for _ in range(nboot):paired.append(float(delta[rng.integers(0,len(delta),len(delta))].mean()))
    unique=list(dict.fromkeys(groups));sums=np.array([delta[np.array(groups)==g].sum() for g in unique]);counts=np.array([groups.count(g) for g in unique])
    cluster=[]
    for _ in range(nboot):
        sample=rng.integers(0,len(unique),len(unique));cluster.append(float(sums[sample].sum()/counts[sample].sum()))
    return np.quantile(paired,[.025,.975]).tolist(),np.quantile(cluster,[.025,.975]).tolist()


def spatial_sensitivity(delta,scene_ids,nboot=10000,seed=20261104):
    delta=np.asarray(delta,float);groups=[]
    for scene in scene_ids:
        city,_,x,y=scene.split(':');groups.append(f'{city}:{int(x)//3}:{int(y)//3}')
    unique=list(dict.fromkeys(groups));g=np.array(groups)
    sums=np.array([delta[g==key].sum() for key in unique]);counts=np.array([(g==key).sum() for key in unique])
    rng=np.random.default_rng(seed);values=[];extreme=0;observed=abs(sums.sum())
    for _ in range(nboot):
        draw=rng.integers(0,len(unique),len(unique));values.append(sums[draw].sum()/counts[draw].sum())
        permuted=abs((sums*rng.choice([-1,1],len(unique))).sum())
        extreme+=permuted>=observed-1e-12
    return np.quantile(values,[.025,.975]).tolist(),(1+extreme)/(nboot+1),len(unique)


def analyze(baseline,candidates,out):
    if out.exists():raise FileExistsError('Use a new output path')
    base_rows,base=read_run(baseline);names=sorted(base)
    records=[]
    for path in candidates:
        rows,cand=read_run(path)
        if set(cand)!=set(base):raise ValueError('Different sample sets')
        for s in names:
            for key in ['row','city','scene_id','role','gt_x','gt_y','uav_rgb_sha256','block_rgb_sha256','angle','scale','magsac_threshold']:
                if base[s]['raw'][key]!=cand[s]['raw'][key]:raise ValueError(f'Paired inputs/protocol differ:{key}')
        b=np.array([base[s]['success'] for s in names]);c=np.array([cand[s]['success'] for s in names])
        diff=c.astype(float)-b.astype(float);groups=[base[s]['raw']['scene_id'] for s in names]
        ci,cluster_ci=paired_bootstrap(diff,groups)
        spatial_ci,spatial_p,n_spatial=spatial_sensitivity(diff,groups)
        gained=int((c&~b).sum());lost=int((b&~c).sum());p=binomtest(gained,gained+lost).pvalue if gained+lost else 1.
        compute=np.array([float(r['compute_e2e_ms']) for r in rows]);disk=np.array([float(r['disk_e2e_ms']) for r in rows])
        ref_latency=np.mean([float(r['compute_e2e_ms']) for r in base_rows])
        error_delta=[float(cand[s]['raw']['position_error_m'])-float(base[s]['raw']['position_error_m']) for s in names]
        records.append({'candidate':str(path),'baseline':str(baseline),'unique_n':len(names),'timing_rows':len(rows),
                'unique_scenes':len(set(groups)),'role':base[names[0]]['raw']['role'],
                'success_pct':100*c.mean(),'baseline_success_pct':100*b.mean(),'accuracy_delta_pp':100*diff.mean(),
                'paired_ci95_low_pp':100*ci[0],'paired_ci95_high_pp':100*ci[1],
                'scene_cluster_ci95_low_pp':100*cluster_ci[0],'scene_cluster_ci95_high_pp':100*cluster_ci[1],
                'spatial3x3_clusters':n_spatial,'spatial3x3_ci95_low_pp':100*spatial_ci[0],
                'spatial3x3_ci95_high_pp':100*spatial_ci[1],'spatial_paired_sign_flip_MC_p':spatial_p,
                'spatial_paired_sign_flip_Holm_p':None,
                'recovered':gained,'regressed':lost,'mcnemar_exact_p':p,'mcnemar_Holm_p':None,
                'mean_compute_ms':compute.mean(),'median_compute_ms':np.median(compute),'P95_compute_ms':np.quantile(compute,.95),
                'FPS':1000/compute.mean(),'compute_speedup':ref_latency/compute.mean(),
                'mean_disk_e2e_ms':disk.mean(),'peak_allocated_mib':max(float(r['gpu_peak_allocated_mib']) for r in rows),
                'peak_reserved_mib':max(float(r['gpu_peak_reserved_mib']) for r in rows),
                'mean_position_error_m':np.mean([float(cand[s]['raw']['position_error_m']) for s in names]),
                'paired_mean_error_delta_m':np.mean(error_delta),'paired_median_error_delta_m':np.median(error_delta),
                'mean_inliers':np.mean([int(cand[s]['raw']['n_inl']) for s in names]),
                'median_inliers':np.median([int(cand[s]['raw']['n_inl']) for s in names]),
                'Full_reference':base[names[0]]['raw']['model']=='full',
                'Full_gap_within_1pp_supported_by_all_CIs':base[names[0]]['raw']['model']=='full' and min(ci[0],cluster_ci[0],spatial_ci[0])>=-.01,
                'not_a_navigation_or_pretraining_independence_certificate':True})
    for source,target in [('mcnemar_exact_p','mcnemar_Holm_p'),('spatial_paired_sign_flip_MC_p','spatial_paired_sign_flip_Holm_p')]:
        order=sorted(range(len(records)),key=lambda i:records[i][source]);previous=0
        for rank,index in enumerate(order):
            previous=max(previous,min(1.,records[index][source]*(len(records)-rank)))
            records[index][target]=previous
    out.mkdir(parents=True,exist_ok=False);csv_write(out/'comparison.csv',records)
    json_write(out/'scope.json',{'unique_accuracy_samples':len(names),'latency_repeats':5,'bootstrap_replicates':10000,
               'seed':20261103,'primary_inference_unit':'unique sample; scene and spatial3x3 CIs also mandatory; McNemar assumes independent discordant pairs',
               'test_reuse_forbidden':'test may be analyzed only after future independent test authorization and freeze',
               'smoke_is_not_final_conclusion':True,'selection_performed':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--candidate',type=Path,action='append',required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();analyze(a.baseline,a.candidate,a.out)
