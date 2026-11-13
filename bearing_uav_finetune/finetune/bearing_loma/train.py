"""Conservative sparse pseudo-label finetuning; official conditional assignment NLL.

Only positive matchability is supervised: unlabelled != unmatched in 3D cross-view.
No OpenCV computation participates in the autograd graph.
"""
import argparse
import csv
import json
from pathlib import Path
import traceback
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from .common import config, DEFAULT, dump, sha, seed_all
from .data import Archive, rows, write_rows
from .model import Backend
from .labels import selected

def loss_for(backend,f,scope):
    if len(f['i'])<backend.c['min_labels']:raise ValueError('Insufficient verified labels')
    i,j=f['i'].to(backend.device),f['j'].to(backend.device)
    if len(i.unique())!=len(i) or len(j.unique())!=len(j):raise ValueError('Pseudo labels must be one-to-one')
    k0,k1=f['k0'],f['k1']
    if (i<0).any() or (j<0).any() or (i>=k0.shape[1]).any() or (j>=k1.shape[1]).any():raise ValueError('Label index outside feature set')
    if ((k0.abs()>1.001).any() or (k1.abs()>1.001).any()):raise ValueError('Keypoints must be normalized xy in [-1,1]')
    if not all(torch.isfinite(f[k]).all() for k in ('k0','k1','d0','d1','confidence')):raise FloatingPointError('Nonfinite label/feature')
    scores=backend.training_scores(f)
    scores=scores[-1:] if scope=='last_block' else scores
    losses=[]
    for s in scores:
        if not torch.isfinite(s).all():raise FloatingPointError('Nonfinite matcher output')
        conditional=-s[0,i,j].float()
        positive=F.softplus(-s[0,i,-1].float())+F.softplus(-s[0,-1,j].float())
        w=f['confidence'].to(backend.device)
        losses.append(((conditional+.1*positive)*w).sum()/w.sum())
    return torch.stack(losses).mean()

class ValidationMatcher:
    """Validation feature cache ONLY: frozen features reusable across checkpoints.

    Same matching / iMatch settings. Cache is never used for latency reporting.
    """
    def __init__(self,backend):self.b=backend;self.device=backend.device;self.cache={}
    def __call__(self,a,b):
        import hashlib
        from loma.loma import filter_matches,to_pixel_coords
        from imatch.geometry import magsac
        def feat(im):
            key=hashlib.sha256(im.tobytes()).hexdigest()
            if key not in self.cache:
                k,d=self.b.features(im);self.cache[key]=(k.clone(),d.clone())
            return self.cache[key]
        with torch.inference_mode():
            k0,d0=feat(a);k1,d1=feat(b);self.b.model.eval()
            s=self.b.model(k0,k1,d0,d1)['scores']
            if not torch.isfinite(s).all():raise FloatingPointError('Nonfinite validation matcher scores')
            m=filter_matches(s,.1)[0][0];i=torch.where(m>=0)[0];j=m[i]
            p=to_pixel_coords(k0[0,i],*a.shape[:2]).cpu().numpy()-.5
            q=to_pixel_coords(k1[0,j],*b.shape[:2]).cpu().numpy()-.5
        valid=((p>=0)&(p<[a.shape[1],a.shape[0]])&(q>=0)&(q<[b.shape[1],b.shape[0]])).all(1)
        return magsac(p[valid],q[valid])

def main(c,labels,split,out,device,resume=None,nval=2,smoke=False):
    from .evaluate import predict,summary
    labels=Path(labels);out=Path(out);split=Path(split)
    out.mkdir(parents=True,exist_ok=bool(resume))
    if not resume and any(out.iterdir()):raise FileExistsError('Output must be new/empty')
    index=json.loads((labels/'index.json').read_text())
    audit=json.loads((split/'audit.json').read_text())
    if index['manifest_sha256']!=audit['manifest_sha256']['train.csv']:raise ValueError('Label split provenance mismatch')
    for k in ('train','validation','test'):
        if sha(split/f'{k}.csv')!=audit['manifest_sha256'][f'{k}.csv']:raise ValueError('Manifest changed')
    if audit['exact_content_overlap']!=0 or audit['near_duplicate_candidates']!=[]:raise ValueError('Split audit incomplete')
    seed_all(c['seed'],c['threads']);cv2.setRNGSeed(c['seed']);backend=Backend(c,device,resume)
    if index['teacher_sha256']!=backend.base_sha:raise ValueError('Pseudo labels came from another teacher')
    train_ids={r['id'] for r in rows(split/'train.csv')};samples=[]
    for r in index['records']:
        if 'artifact' not in r:continue
        p=labels/r['artifact']
        if sha(p)!=r['artifact_sha256']:raise ValueError('Label file modified')
        f=torch.load(p,weights_only=True,map_location='cpu')
        if f['id'] not in train_ids or f['split']!='train' or f['city_code'] not in ('34bc','36bc'):raise ValueError('Training city leakage')
        if f['teacher_sha256']!=backend.base_sha or f['manifest_sha256']!=index['manifest_sha256']:raise ValueError('Invalid feature provenance')
        samples.append(f)
    if not samples:raise ValueError('No quality-approved labels; refusing training')
    if not smoke and (len(samples)<32 or {f['city_code'] for f in samples}!={'34bc','36bc'}):
        raise ValueError('Full training requires >=32 approved pairs across both training cities; --smoke permits a bounded pilot')
    if smoke and c['steps']>100:raise ValueError('Smoke mode limited to 100 optimizer steps')
    sampling=c.get('sampling','natural')
    if sampling not in ('natural','city_balanced'):raise ValueError('Unknown sampler')
    import hashlib
    by_city={city:sorted([i for i,f in enumerate(samples) if f['city_code']==city],
                         key=lambda i:hashlib.sha256(f'{c["seed"]}:{samples[i]["id"]}'.encode()).hexdigest())
             for city in sorted({f['city_code'] for f in samples})}
    cities=list(by_city)
    def sample_index(draw):
        if sampling=='natural':return draw%len(samples)
        bucket=by_city[cities[draw%len(cities)]]
        return bucket[(draw//len(cities))%len(bucket)]
    plan=[dict(step=draw//c['accumulation']+1,micro=draw%c['accumulation'],
               id=samples[sample_index(draw)]['id'],city_code=samples[sample_index(draw)]['city_code'],
               angle=samples[sample_index(draw)]['angle'],n_labels=len(samples[sample_index(draw)]['i']))
          for draw in range(c['steps']*c['accumulation'])]
    if not (out/'training_draws.csv').exists():write_rows(out/'training_draws.csv',plan)
    elif [r['id'] for r in rows(out/'training_draws.csv')]!=[r['id'] for r in plan]:raise ValueError('Resume sampling plan changed')
    params=backend.train_scope(c['train_scope']);dump(out/'parameters.json',params)
    trainable=[p for p in backend.model.parameters() if p.requires_grad]
    for p in params:print('TRAIN' if p['trainable'] else 'FROZEN',p['name'],p['numel'],flush=True)
    counts=dict(total=sum(p['numel'] for p in params),trainable=sum(p['numel'] for p in params if p['trainable']))
    dump(out/'config.json',c);print('PARAMETERS',counts,flush=True)
    optimizer=torch.optim.AdamW(trainable,lr=c['learning_rate'],weight_decay=c['weight_decay'])
    scaler=torch.amp.GradScaler('cuda',enabled=backend.amp)
    start=0;best=(-1,-float('inf'));history=[]
    if resume:
        saved=torch.load(resume,weights_only=True,map_location='cpu')
        if saved['config']!=c:raise ValueError('Resume configuration must match exactly')
        if saved['labels_index_sha256']!=sha(labels/'index.json'):raise ValueError('Resume labels changed')
        optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler']);start=saved['step'];best=tuple(saved['best'])
        torch.set_rng_state(saved['rng_state']);
        if torch.cuda.is_available() and saved['cuda_rng_state']:torch.cuda.set_rng_state_all(saved['cuda_rng_state'])
        inherited=saved.get('best_checkpoint')
        if not inherited and saved.get('selection')=='validation_raw_success_then_mean':inherited=str(Path(resume).resolve())
        if inherited and not (out/'best.json').exists():
            dump(out/'best.json',dict(checkpoint=inherited,step=start,validation_rank=list(best),smoke=smoke,inherited=True))
    valrows=selected(rows(split/'validation.csv'),nval,c['seed']);write_path=out/'validation_samples.csv'
    if resume:
        expected_ids=saved.get('validation_ids')
        if expected_ids is None:
            original_validation=Path(resume).parent/'validation_samples.csv'
            if not original_validation.exists():raise ValueError('Old checkpoint requires original validation_samples.csv')
            expected_ids=[r['id'] for r in rows(original_validation)]
        if expected_ids!=[r['id'] for r in valrows]:raise ValueError('Resume validation cohort differs from checkpoint')
    if not write_path.exists():write_rows(write_path,valrows)
    elif [r['id'] for r in rows(write_path)]!=[r['id'] for r in valrows]:raise ValueError('Resume validation cohort changed')
    arc=Archive(c['archive']);valmatcher=ValidationMatcher(backend)
    def validate(step):
        rr=predict(valmatcher,arc,valrows,c,0);s=summary(rr);write_rows(out/f'validation_step{step:06d}.csv',rr)
        by_city_summary={city:summary([r for r in rr if r['city']==city]) for city in sorted({r['city'] for r in rr})}
        dump(out/f'validation_cities_step{step:06d}.json',dict(ALL=s,**by_city_summary))
        # All-sample success first; valid-only errors MUST NOT select away failures.
        err=float(s['raw_mean_m']);rank=(s['success_under10m'],-err if np.isfinite(err) else -1e30)
        return s,rank
    initial=None
    if start==0:
        initial,initial_rank=validate(0);dump(out/'validation_initial.json',initial)
        before=[]
        for f in samples:
            with torch.no_grad():
                before.append(dict(id=f['id'],loss=float(loss_for(backend,f,c['train_scope']))))
        dump(out/'fixed_cohort_loss_before.json',before)
    def save(step,selected_by_validation):
        path=out/f'step{step:06d}.pt'
        best_path=str(path.resolve()) if selected_by_validation else json.loads((out/'best.json').read_text())['checkpoint']
        state=dict(format=1,matcher=backend.matcher_state(),base_sha256=backend.base_sha,optimizer=optimizer.state_dict(),
                   scaler=scaler.state_dict(),step=step,best=list(best),config=c,counts=counts,
                   labels_index_sha256=sha(labels/'index.json'),validation_manifest_sha256=sha(split/'validation.csv'),
                   validation_ids=[r['id'] for r in valrows],
                   rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                   selection='validation_raw_success_then_mean' if selected_by_validation else 'not_selected',smoke=smoke,best_checkpoint=best_path)
        if path.exists():raise FileExistsError(path)
        torch.save(state,path)
        if selected_by_validation:dump(out/'best.json',dict(checkpoint=str(path.resolve()),step=step,validation_rank=list(best),smoke=smoke))
    try:
        for step in range(start,c['steps']):
            optimizer.zero_grad(set_to_none=True);total=0.
            watched={n:p.detach().clone() for n,p in backend.model.named_parameters() if p.requires_grad} if step==start else {}
            for micro in range(c['accumulation']):
                f=samples[sample_index(step*c['accumulation']+micro)]
                with torch.autocast(backend.device.type,enabled=backend.amp,dtype=torch.float16):loss=loss_for(backend,f,c['train_scope'])
                if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss sample={f["id"]}')
                total+=float(loss.detach())/c['accumulation'];scaler.scale(loss/c['accumulation']).backward()
            scaler.unscale_(optimizer)
            grads={n:float(p.grad.norm()) for n,p in backend.model.named_parameters() if p.requires_grad and p.grad is not None}
            if not grads or not all(np.isfinite(v) for v in grads.values()) or not any(v>0 for v in grads.values()):raise FloatingPointError('Missing/nonfinite/zero gradients')
            norm=torch.nn.utils.clip_grad_norm_(trainable,1.0,error_if_nonfinite=True)
            scaler.step(optimizer);scaler.update()
            if not all(torch.isfinite(p).all() for p in trainable):raise FloatingPointError('Nonfinite updated parameter')
            if watched:
                change={n:float((p.detach()-watched[n]).abs().max()) for n,p in backend.model.named_parameters() if n in watched}
                if not any(v>0 for v in change.values()):raise RuntimeError('Optimizer did not change target parameters')
                dump(out/f'gradient_check_step{step+1:06d}.json',dict(grad_norms=grads,max_parameter_changes=change,counts=counts))
            record=dict(step=step+1,loss=total,gradient_norm=float(norm));history.append(record)
            with (out/'train.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            print(record,flush=True)
            if (step+1)%c['eval_interval']==0 or step+1==c['steps']:
                s,rank=validate(step+1)
                # Tie keeps earlier checkpoint; validation results ONLY.
                improved=rank>best
                if improved:best=rank
                save(step+1,improved)
                with (out/'validation.jsonl').open('a') as f:f.write(json.dumps(dict(step=step+1,summary=s,selected=improved))+'\n')
        # Fixed approved labels only: quality of memorized pilot labels is NOT real GT accuracy.
        backend.model.eval();quality=[]
        from loma.loma import filter_matches
        with torch.inference_mode():
            for f in samples:
                s=backend.model(*(f[k].to(backend.device) for k in ('k0','k1','d0','d1')))['scores'];m=filter_matches(s,.1)[0][0].cpu()
                quality.append(dict(id=f['id'],pseudo_label_recall=float((m[f['i']]==f['j']).float().mean()),matches=int((m>=0).sum())))
        dump(out/'pilot_quality.json',dict(note='Teacher-label agreement on training pairs only, not independent geometry accuracy',quality=quality,
                                          loss_first=history[0]['loss'] if history else None,loss_last=history[-1]['loss'] if history else None))
        after=[]
        for f in samples:
            with torch.no_grad():
                after.append(dict(id=f['id'],loss=float(loss_for(backend,f,c['train_scope']))))
        dump(out/'fixed_cohort_loss_after.json',after)
    except Exception:
        (out/'FAILED.txt').write_text(traceback.format_exc());raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(DEFAULT));p.add_argument('--labels',required=True);p.add_argument('--splits',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='cuda');p.add_argument('--resume');p.add_argument('--validation-n',type=int,default=2);p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    try:main(config(a.config),a.labels,a.splits,a.out,a.device,a.resume,a.validation_n,a.smoke)
    except Exception:
        if Path(a.out).exists():(Path(a.out)/'FAILED.txt').write_text(traceback.format_exc())
        raise
