"""Repeated timing on fixed VALIDATION inputs; no new test evaluation or tuning.

Separates unchanged-shape CUDA matcher computation, frozen feature computation,
fixed-angle full pipeline cost, and adaptive rotation search count.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ..common import HERE,config,seed_all,dump,sha
from ..data import Archive,rows,write_rows
from ..model import Backend
from imatch.pipeline import localize
from imatch.geometry import set_ransac_px

ART=HERE/'artifacts';OUT=ART/'followup_v1'

def sync():torch.cuda.synchronize()

def gpu_events(call,n):
    events=[]
    for i in range(n):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();call();b.record();events.append((a,b))
    sync();return [a.elapsed_time(b) for a,b in events]

def stats(x):
    x=np.asarray(x,float)
    return dict(n=len(x),mean=float(x.mean()),p50=float(np.quantile(x,.5)),p95=float(np.quantile(x,.95)),std=float(x.std(ddof=1)) if len(x)>1 else 0.)

@torch.inference_mode()
def run(out,c):
    dest=out/'benchmark';dest.mkdir(exist_ok=False)
    rs=rows(ART/'train_gpu_128_v1/validation_samples.csv')[:8]
    assert len(rs)==8 and all(r['city_code'] in ('34bc','36bc') and r['split']=='validation' for r in rs)
    write_rows(dest/'samples.csv',rs);seed_all(c['seed'],c['threads']);set_ransac_px(c['ransac_px'])
    arc=Archive(c['archive']);pairs={r['id']:arc.pair(r) for r in rs}
    models={'public':Backend(c,'cuda'),'old_finetuned_step100':Backend(c,'cuda',ART/'train_gpu_128_v1/step000100.pt')}
    hw=lambda:subprocess.run(['nvidia-smi','--query-gpu=uuid,name,driver_version,memory.total,temperature.gpu,clocks.sm,clocks.mem,power.draw','--format=csv'],capture_output=True,text=True).stdout
    hardware_before=hw();times=[]
    def pipeline(name,r,mode):
        u,b=pairs[r['id']];gt=tuple(float(r[k]) for k in ('x_norm','y_norm','theta'))
        cv2.setRNGSeed(c['seed']);sync();start=time.perf_counter()
        rec,best=localize(models[name],u,b,gt,angles=c['angles'] if mode=='adaptive' else [0],stop_inl=c['stop_inliers'] if mode=='adaptive' else 0)
        sync();sec=time.perf_counter()-start
        return dict(seconds=sec,n_angles=len(rec),n_match=best['n_match'] if best else 0,n_inlier=best['n_inl'] if best else 0,selected_angle=best['angle'] if best else '')
    # All models warm before timed AB/BA rounds. No features cached inside the full pipeline.
    for mode in ('fixed_angle0','adaptive'):
        for name in models:
            for warm in range(3):pipeline(name,rs[warm%len(rs)],mode)
        for repeat in range(5):
            for name in (list(models) if repeat%2==0 else list(reversed(models))):
                for r in rs:
                    entry=dict(mode=mode,repeat=repeat,model=name,id=r['id'],city=r['city'],**pipeline(name,r,mode));times.append(entry)
                print('pipeline',mode,repeat,name,flush=True)
    write_rows(dest/'pipeline_repeats.csv',times)
    aggregate=[];block=[]
    for mode in ('fixed_angle0','adaptive'):
        for name in models:
            group=[r for r in times if r['mode']==mode and r['model']==name]
            aggregate.append(dict(mode=mode,model=name,**stats([r['seconds'] for r in group]),mean_angles=float(np.mean([r['n_angles'] for r in group])),
                                  cost_per_angle_s=sum(r['seconds'] for r in group)/sum(r['n_angles'] for r in group)))
            for rep in range(5):
                gg=[r for r in group if r['repeat']==rep]
                block.append(dict(mode=mode,model=name,repeat=rep,mean_seconds=float(np.mean([r['seconds'] for r in gg])),mean_angles=float(np.mean([r['n_angles'] for r in gg]))))
    write_rows(dest/'pipeline_summary.csv',aggregate);write_rows(dest/'pipeline_rounds.csv',block)
    # Controlled computation: use identical tensor shapes & feature values for both models.
    contexts=[]
    for r in rs[:2]:
        u,b=pairs[r['id']];k0,d0=models['public'].features(u);k1,d1=models['public'].features(b)
        def tensor(im):
            x=torch.from_numpy(im.copy()).permute(2,0,1).float()[None].to('cuda')/255
            h,w=im.shape[:2];return F.interpolate(x,size=(round(h/14)*14,round(w/14)*14),mode='bilinear',align_corners=False,antialias=True)
        contexts.append((r,k0,k1,d0,d1,tensor(u),tensor(b)))
    compute=[]
    for mode,npass in [('matcher_only',100),('detector_descriptor_pair',3)]:
        for rep in range(5):
            for name in (list(models) if rep%2==0 else list(reversed(models))):
                m=models[name].model;m.eval()
                for r,k0,k1,d0,d1,u,b in contexts:
                    call=(lambda:m(k0,k1,d0,d1)) if mode=='matcher_only' else (lambda:(m.detect_and_describe(u,c['num_keypoints']),m.detect_and_describe(b,c['num_keypoints'])))
                    for i in range(10 if mode=='matcher_only' else 2):call()
                    sync()
                    for ix,ms in enumerate(gpu_events(call,npass)):
                        compute.append(dict(mode=mode,repeat=rep,model=name,city=r['city'],id=r['id'],pass_index=ix,cuda_ms=ms,n0=k0.shape[1],n1=k1.shape[1]))
                print('CUDA compute',mode,rep,name,flush=True)
    write_rows(dest/'cuda_compute_repeats.csv',compute)
    comp=[]
    for mode in ('matcher_only','detector_descriptor_pair'):
        for name in models:
            gg=[r for r in compute if r['mode']==mode and r['model']==name]
            comp.append(dict(mode=mode,model=name,**stats([r['cuda_ms'] for r in gg])))
    write_rows(dest/'cuda_compute_summary.csv',comp)
    a=next(r for r in aggregate if r['mode']=='adaptive' and r['model']=='public')
    b=next(r for r in aggregate if r['mode']=='adaptive' and r['model']=='old_finetuned_step100')
    decomp=dict(delta_total_s=b['mean']-a['mean'],search_count_component_s=(b['mean_angles']-a['mean_angles'])*a['cost_per_angle_s'],
                per_angle_cost_component_s=b['mean_angles']*(b['cost_per_angle_s']-a['cost_per_angle_s']),
                identity='delta = (angles_ft-angles_public)*cost_public + angles_ft*(cost_ft-cost_public)',
                limitation='Descriptive aggregate decomposition, not causal attribution. Per-angle cost also contains preprocessing, transfers, geometry and Python overhead. Pure matcher CUDA measurements are separate.')
    dump(dest/'run.json',dict(config=c,protocol='5 repetitions with alternating AB/BA order; per-model/mode 3 warmup pipelines; preloaded RGB; synchronize around wall timing; inference_mode; no AMP/TF32; batch1',
                             validation_only=True,no_accuracy_or_checkpoint_selection=True,feature_cache_used_in_full_pipeline=False,
                             cuda_measurement='CUDA event elapsed stream time for fixed tensors; excludes CPU data loading, transfers to build inputs, RANSAC and angle search. Not a sum of kernel-only profiler durations.',
                             hardware_before=hardware_before,hardware_after=hw(),checkpoint_sha256=sha(ART/'train_gpu_128_v1/step000100.pt'),
                             pipeline_summary=aggregate,cuda_summary=comp,decomposition=decomp))
    print('DONE',decomp,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(OUT));a=p.parse_args();run(Path(a.out),config(HERE/'configs/limited_run.json'))
