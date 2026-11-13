"""Common paired iMatch evaluation; raw failures stay in ALL denominators."""
import argparse
import csv
import json
from pathlib import Path
import time
import traceback
import cv2
import numpy as np
import torch
from .common import config, DEFAULT, seed_all, dump, sha
from .data import Archive, rows, write_rows
from .labels import selected
from .model import Backend
from imatch.pipeline import localize
from imatch.geometry import set_ransac_px, wrap
from imatch.metrics import errors

def sync(device):
    if torch.device(device).type=='cuda':torch.cuda.synchronize(device)

def predict(backend,arc,rs,c,warmup=0):
    result=[];set_ransac_px(c['ransac_px'])
    def call(r):
        u,b=arc.pair(r)
        gt=tuple(float(r[k]) for k in ('x_norm','y_norm','theta'))
        sync(backend.device);t=time.perf_counter()
        rec,best=localize(backend,u,b,gt,angles=c['angles'],stop_inl=c['stop_inliers'])
        sync(backend.device);elapsed=time.perf_counter()-t
        return rec,best,elapsed
    for i in range(warmup):call(rs[i%len(rs)])
    for r in rs:
        rec,best,elapsed=call(r)
        px,py,heading=(best[k] for k in ('px','py','head')) if best else (np.nan,np.nan,np.nan)
        found=bool(np.isfinite([px,py]).all())
        heading_valid=bool(found and np.isfinite(heading))
        raw=float(np.hypot(px-float(r['x_norm']),py-float(r['y_norm']))*32) if found else float('inf')
        legacy,legacy_fail=errors([px],[py],[float(r['x_norm'])],[float(r['y_norm'])])
        result.append(dict(id=r['id'],city=r['city'],gt_x=r['x_norm'],gt_y=r['y_norm'],gt_heading=r['theta'],
                           pred_x=px,pred_y=py,pred_heading=heading,valid=found,heading_valid=heading_valid,
                           raw_error_m=raw,success_under10m=bool(raw<10),
                           raw_failure=not found,legacy_clip_center_error_m=float(legacy[0]),legacy_failure=bool(legacy_fail[0]),
                           heading_error_deg=float(wrap(heading-float(r['theta']))) if heading_valid else np.nan,
                           n_match=best['n_match'] if best else 0,n_inlier=best['n_inl'] if best else 0,
                           n_angles=len(rec),all_angles_n_match=sum(x['n_match'] for x in rec),seconds=elapsed))
        print('eval',r['city'],r['id'],raw,elapsed,flush=True)
    return result

def summary(rs):
    def vals(k):return np.asarray([r[k] for r in rs])
    raw=vals('raw_error_m').astype(float);valid=vals('valid').astype(bool);secs=vals('seconds').astype(float)
    h=vals('heading_error_deg').astype(float);h=h[np.isfinite(h)]
    safe=lambda x:float(x) if np.isfinite(x) else 'Infinity'
    return dict(n=len(rs),success_under10m=float(vals('success_under10m').mean()),failure_rate=float(vals('raw_failure').mean()),
                raw_mean_m=safe(np.mean(raw)),raw_median_m=safe(np.median(raw)),
                valid_only_mean_m=float(raw[valid].mean()) if valid.any() else None,
                valid_only_median_m=float(np.median(raw[valid])) if valid.any() else None,
                legacy_clip_center_mean_m=float(vals('legacy_clip_center_error_m').astype(float).mean()),
                legacy_clip_center_median_m=float(np.median(vals('legacy_clip_center_error_m').astype(float))),
                legacy_failure_rate=float(vals('legacy_failure').mean()),heading_valid_rate=float(vals('heading_valid').mean()),
                heading_mean_deg=float(h.mean()) if len(h) else None,heading_median_deg=float(np.median(h)) if len(h) else None,
                mean_matches=float(vals('n_match').mean()),mean_inliers=float(vals('n_inlier').mean()),mean_angles=float(vals('n_angles').mean()),
                latency_mean_s=float(secs.mean()),latency_p50_s=float(np.quantile(secs,.5)),latency_p95_s=float(np.quantile(secs,.95)))

def run(c,split,out,checkpoint,n,device,validation_only=False):
    split=Path(split);rs=rows(split)
    if not rs:raise ValueError('Empty evaluation split')
    expected='validation' if validation_only else 'test'
    if any(r['split']!=expected for r in rs):raise ValueError('Wrong evaluation partition')
    audit=json.loads((split.parent/'audit.json').read_text())
    if sha(split)!=audit['manifest_sha256'][split.name]:raise ValueError('Manifest changed')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved.get('selection')!='validation_raw_success_then_mean':raise ValueError('Checkpoint must be validation-selected')
    if saved.get('validation_manifest_sha256')!=audit['manifest_sha256']['validation.csv']:raise ValueError('Checkpoint belongs to a different validation split')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rs=selected(rs,n or len(rs),c['seed']);write_rows(out/'samples.csv',rs)
    seed_all(c['seed'],c['threads']);arc=Archive(c['archive']);summaries=[]
    for name,ckpt in [('public_loma_b',None),('bearing_finetuned',checkpoint)]:
        backend=Backend(c,device,ckpt)
        param=backend.train_scope(c['train_scope']);targets=sum(p['numel'] for p in param if p['trainable'])
        trainable=targets if ckpt else 0
        for parameter in backend.model.parameters():parameter.requires_grad=False
        backend.model.eval()
        rr=predict(backend,arc,rs,c,c['warmup']);write_rows(out/f'{name}.csv',rr)
        for city in ['ALL']+sorted({r['city'] for r in rr}):
            group=rr if city=='ALL' else [r for r in rr if r['city']==city]
            summaries.append(dict(model=name,city=city,**summary(group),total_parameters=backend.meta['total_parameters'],
                                  trainable_parameters=trainable,finetuning_target_parameters=targets,inference_trainable_parameters=0,
                                  device=str(backend.device),precision=backend.meta['precision'],batch_size=1))
        del backend
        if device.startswith('cuda'):torch.cuda.empty_cache()
    write_rows(out/'comparison.csv',summaries)
    dump(out/'run.json',dict(config=c,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),split_sha256=sha(split),
                             evaluation_partition=expected,warmup=c['warmup'],cuda_synchronized=device.startswith('cuda'),
                             latency_scope='RGB arrays through complete rotation/matching/MAGSAC/pose; excludes disk decode and weight load',
                             selection='checkpoint fixed before test; never select from test results',summary=summaries))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(DEFAULT));p.add_argument('--split',required=True);p.add_argument('--out',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--n',type=int,default=0);p.add_argument('--device',default='cuda');p.add_argument('--validation-only',action='store_true')
    a=p.parse_args()
    try:run(config(a.config),a.split,a.out,a.checkpoint,a.n,a.device,a.validation_only)
    except Exception:
        if Path(a.out).exists():(Path(a.out)/'FAILED.txt').write_text(traceback.format_exc())
        raise
