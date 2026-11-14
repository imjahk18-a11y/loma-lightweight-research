"""Fixed-teacher pseudo labels. No pose-derived pixel ground truth."""
import argparse
from pathlib import Path
import json
import traceback
import os
import time
import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from .common import config, DEFAULT, dump, sha, seed_all
from .data import Archive, rows
from .model import Backend
from imatch.geometry import turn, rot

def project(H,p):
    hp=np.c_[p,np.ones(len(p))]@H.T
    if np.any(np.abs(hp[:,2])<1e-8):raise ValueError('Homography projects to infinity')
    return hp[:,:2]/hp[:,2,None]

def spread(p,shape):
    h,w=shape[:2]
    grid=np.clip((p/[w,h]*4).astype(int),0,3)
    cells=len(np.unique(grid,axis=0))
    hull=cv2.contourArea(cv2.convexHull(p.astype(np.float32)))/(w*h) if len(p)>=3 else 0
    return cells,float(hull)

def geometry_filter(r,a,b,c):
    p,q=r['p'],r['q'];n=len(p)
    if n<c['min_labels']:return None,dict(reason='too_few_high_confidence',n=n)
    if not np.isfinite(p).all() or not np.isfinite(q).all():raise FloatingPointError('invalid label coordinates')
    H,mask=cv2.findHomography(p,q,cv2.USAC_MAGSAC,c['reprojection_px'],maxIters=10000,confidence=.999)
    if H is None:return None,dict(reason='homography_failed',n=n)
    try:
        inv=np.linalg.inv(H)
    except np.linalg.LinAlgError:return None,dict(reason='singular_homography',n=n)
    err=np.maximum(np.linalg.norm(project(H,p)-q,axis=1),np.linalg.norm(project(inv,q)-p,axis=1))
    keep=mask.ravel().astype(bool)&(err<c['reprojection_px'])
    ids=np.where(keep)[0]
    stats=dict(n=n,n_inlier=len(ids),inlier_ratio=len(ids)/n)
    if len(ids)<c['min_labels'] or len(ids)/n<c['min_inlier_ratio']:return None,dict(reason='low_inliers',**stats)
    # Independently fit alternating subsets. Do not propagate H into unobserved pixels.
    checks=[]
    for part in (ids[::2],ids[1::2]):
        hh,_=cv2.findHomography(p[part],q[part],0)
        if hh is None:return None,dict(reason='split_fit_failed',**stats)
        checks.append(np.linalg.norm(project(hh,p[ids])-q[ids],axis=1))
    if max(float(np.quantile(e,.9)) for e in checks)>c['consistency_px']:
        return None,dict(reason='unstable_split_fit',**stats)
    for pts,shape in [(p[ids],a.shape),(q[ids],b.shape)]:
        cells,hull=spread(pts,shape)
        if cells<c['min_grid_cells'] or hull<c['min_hull_fraction']:
            return None,dict(reason='poor_spatial_coverage',cells=cells,hull=hull,**stats)
    stats.update(reason='accepted_geometry',symmetric_error_median=float(np.median(err[ids])),
                 coverage_uav=spread(p[ids],a.shape),coverage_map=spread(q[ids],b.shape))
    return ids,stats

def overlay(a,b,p,q,path,r,angle):
    canvas=np.zeros((max(a.shape[0],b.shape[0]),a.shape[1]+b.shape[1],3),np.uint8)
    canvas[:a.shape[0],:a.shape[1]]=a;canvas[:b.shape[0],a.shape[1]:]=b
    # Green: teacher pseudo correspondences; orange: metadata planar hypothesis (DIAGNOSTIC ONLY).
    center=np.array([256+float(r['x_norm'])*128,256+float(r['y_norm'])*128])
    po=(p-np.array([128,128]))@rot(angle)+[128,128]
    hypothesis=center+(po-[128,128])@rot(float(r['theta'])).T
    for i,(pp,qq,gg) in enumerate(zip(p,q,hypothesis)):
        if i>=60:break
        p0=tuple(np.round(pp).astype(int));p1=tuple(np.round(qq+[a.shape[1],0]).astype(int))
        cv2.line(canvas,p0,p1,(0,255,0),1);cv2.circle(canvas,p1,3,(0,255,0),-1)
        g=tuple(np.round(gg+[a.shape[1],0]).astype(int));cv2.circle(canvas,g,3,(255,140,0),1)
    cv2.putText(canvas,'GREEN pseudo; ORANGE planar pose hypothesis (NOT GT)',(4,canvas.shape[0]-10),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
    cv2.imwrite(str(path),cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
    return float(np.median(np.linalg.norm(hypothesis-q,axis=1)))

def selected(rs,n,seed):
    # Round-robin cities; first one per spatial group, deterministic hash order.
    import hashlib
    ordered=sorted(rs,key=lambda r:hashlib.sha256(f'{seed}:{r["id"]}'.encode()).hexdigest())
    groups=set();unique=[]
    for r in ordered:
        if r['group'] not in groups:unique.append(r);groups.add(r['group'])
    cities=sorted({r['city'] for r in unique}); buckets={c:[r for r in unique if r['city']==c] for c in cities}
    seq=[r for tup in __import__('itertools').zip_longest(*(buckets[c] for c in cities)) for r in tup if r]
    if n<=len(seq):return seq[:n]
    first_ids={q['id'] for q in seq}
    return (seq+[r for r in ordered if r['id'] not in first_ids])[:n]

def generate(c,split,out,n,device,resume=False):
    split=Path(split);out=Path(out);out.mkdir(parents=True,exist_ok=resume)
    audit=json.loads((split.parent/'audit.json').read_text())
    if audit.get('exact_content_overlap')!=0 or audit.get('near_duplicate_candidates')!=[]:
        raise ValueError('Content leakage audit must pass before generating training labels')
    if sha(split)!=audit['manifest_sha256'][split.name]:raise ValueError('Manifest changed')
    rs=rows(split)
    if any(r['split']!='train' or r['city_code'] not in ('34bc','36bc') for r in rs):raise ValueError('Teacher labels may only use training split/cities')
    chosen=selected(rs,n,c['seed']);selection=dict(ids=[r['id'] for r in chosen],config=c,manifest_sha256=sha(split))
    if resume:
        if json.loads((out/'selection.json').read_text())!=selection:raise ValueError('Resume selection/config/manifest changed')
    else:dump(out/'selection.json',selection)
    records=[]
    journal=out/'records.jsonl'
    if resume and journal.exists():
        # Keep only fully committed JSON lines after an interrupted write.
        with journal.open('rb+') as f:
            end=0
            while line:=f.readline():
                if not line.endswith(b'\n'):break
                try:record=json.loads(line)
                except json.JSONDecodeError:break
                records.append(record);end=f.tell()
            f.truncate(end)
    if [r['id'] for r in records]!=[r['id'] for r in chosen[:len(records)]]:raise ValueError('Resume journal is not the selection prefix')
    for r in records:
        if 'artifact'in r and sha(out/r['artifact'])!=r['artifact_sha256']:raise ValueError('Committed label artifact modified')
    def atomic(name,obj):
        tmp=out/(name+'.tmp');dump(tmp,obj);tmp.replace(out/name)
    def snapshot(teacher_sha):
        atomic('index.json',dict(teacher_sha256=teacher_sha,manifest_sha256=selection['manifest_sha256'],config=c,records=records))
    if len(records)==len(chosen):
        if not any('artifact'in r for r in records):raise RuntimeError('No quality-approved labels; refusing completed resume')
        from .model import EXPECTED
        snapshot(EXPECTED['loma_B.pt']);print('Label selection already complete',len(records),flush=True);return
    seed_all(c['seed'],c['threads']);cv2.setRNGSeed(c['seed']);backend=Backend(c,device);arc=Archive(c['archive'])
    start=time.monotonic();initial_count=len(records)
    for ix in range(initial_count,len(chosen)):
        r=chosen[ix]
        u,b=arc.pair(r);accepted=False
        for angle in c['angles']:
            a=turn(u,angle);raw=backend.raw(a,b,c['teacher_threshold'])
            ids,stats=geometry_filter(raw,a,b,c)
            if ids is not None:
                # Photometric perturbation: fresh detector/descriptor, independent endpoint check.
                gamma=lambda im:np.uint8(np.round(255*(im.astype(float)/255)**.8))
                aug=backend.raw(gamma(a),gamma(b),c['teacher_threshold'])
                stable=[]
                if len(aug['p']):
                    tree=cKDTree(aug['p']);distance,j=tree.query(raw['p'][ids])
                    stable=(distance<c['consistency_px'])&(np.linalg.norm(aug['q'][j]-raw['q'][ids],axis=1)<c['consistency_px'])
                    ids=ids[stable]
                else:ids=ids[:0]
                subset={**raw,'p':raw['p'][ids],'q':raw['q'][ids]}
                local,post=geometry_filter(subset,a,b,c)
                if local is None:stats=dict(reason='photometric_consistency_failed',pre=stats,post=post)
                else:
                    ids=ids[local]
                    # Reverse-order check with cached features (exact endpoint indices, no new geometry).
                    with torch.inference_mode():
                        s=backend.model(raw['k1'].to(backend.device),raw['k0'].to(backend.device),raw['d1'].to(backend.device),raw['d0'].to(backend.device))['scores']
                        from loma.loma import filter_matches
                        rev=filter_matches(s,c['teacher_threshold'])[0][0].cpu()
                    ids=ids[(rev[raw['j'][ids]]==raw['i'][ids]).numpy()]
                    if len(ids)<c['min_labels']:stats=dict(reason='reverse_check_failed',n=len(ids))
                    else:
                        artifact=f'{ix:05d}.pt'
                        record={k:raw[k].clone() for k in ('k0','k1','d0','d1')}
                        record.update(i=raw['i'][ids].clone(),j=raw['j'][ids].clone(),confidence=torch.from_numpy(raw['confidence'][ids].copy()),
                                      id=r['id'],split='train',city_code=r['city_code'],angle=angle,teacher_sha256=backend.base_sha,
                                      manifest_sha256=sha(split),config=c)
                        torch.save(record,out/artifact)
                        planar=overlay(a,b,raw['p'][ids],raw['q'][ids],out/f'{ix:05d}.jpg',r,angle)
                        stats=dict(reason='accepted',n_labels=len(ids),geometry=post,planar_hypothesis_median_residual_px=planar)
                        records.append(dict(id=r['id'],city=r['city'],angle=angle,artifact=artifact,artifact_sha256=sha(out/artifact),**stats));accepted=True
            with (out/'attempts.jsonl').open('a') as f:f.write(json.dumps(dict(id=r['id'],angle=angle,**stats))+'\n')
            print(ix,r['city'],angle,stats,flush=True)
            if accepted:break
        if not accepted:records.append(dict(id=r['id'],city=r['city'],reason='all_angles_rejected'))
        with journal.open('a') as f:
            f.write(json.dumps(records[-1])+'\n');f.flush();os.fsync(f.fileno())
        if len(records)%c.get('label_index_interval',1)==0 or len(records)==len(chosen):snapshot(backend.base_sha)
        elapsed=time.monotonic()-start;new=len(records)-initial_count
        atomic('progress.json',dict(stage='labels',completed=len(records),total=len(chosen),approved=sum('artifact'in z for z in records),
                                   elapsed_this_session_s=elapsed,seconds_per_candidate=elapsed/new,eta_remaining_s=(len(chosen)-len(records))*elapsed/new,
                                   pid=os.getpid(),updated_unix=time.time()))
    if not any('artifact' in r for r in records):raise RuntimeError('No quality-approved pseudo labels. Do not train; inspect attempts and obtain stronger geometry if necessary.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(DEFAULT));p.add_argument('--split',required=True);p.add_argument('--out',required=True);p.add_argument('--n',type=int,default=8);p.add_argument('--device',default='cuda');p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    try:generate(config(a.config),a.split,a.out,a.n,a.device,a.resume)
    except Exception:
        if Path(a.out).exists():(Path(a.out)/'FAILED.txt').write_text(traceback.format_exc())
        raise
