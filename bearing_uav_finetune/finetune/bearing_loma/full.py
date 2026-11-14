"""Persistent full TRAIN-data expansion. Never evaluates test or changes thresholds.

Run in a persistent GPU shell; progress.json and label progress survive disconnects.
Resume label journals and the latest valid training checkpoint into a fresh attempt.
"""
import argparse
from collections import Counter,defaultdict
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
import torch
from .common import HERE,ROOT,config,dump,sha
from .data import rows,write_rows
from .evaluate import summary
from .followup.analyze import predictions


def atomic(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');dump(tmp,obj);tmp.replace(path)

def run(out,resume=False):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=resume)
    lock=(out/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c=config(HERE/'configs/followup_natural.json');c['label_index_interval']=128
    protocol=dict(version=1,train_count=24000,epochs=3,validation_n=256,sampling='natural',
                  initialization='public LoMa-B; frozen detector/descriptor and first 8 transformer blocks',
                  label_config=c,selection='Validation only: no per-city/overall position success, heading mean or heading validity regression against public; public remains eligible.',
                  min_approved_per_city=32,min_unique_groups_per_city=24,test_evaluation=False,
                  decision_basis='Prior training-city validation follow-up only; thresholds unchanged. No test-based tuning.')
    if (out/'protocol.json').exists():
        if json.loads((out/'protocol.json').read_text())!=protocol:raise ValueError('Protocol changed; cannot resume')
    else:dump(out/'protocol.json',protocol);dump(out/'label_config.json',c)
    started=time.time();status=dict(pid=os.getpid(),started_unix=started,stage='starting',protocol_sha256=sha(out/'protocol.json'))
    def update(**extra):
        status.update(extra,updated_unix=time.time());atomic(out/'status.json',status)
    def child(args,logname):
        with (out/logname).open('a') as log:
            p=subprocess.Popen([sys.executable,'-u','-m',*args],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            update(child_pid=p.pid)
            while p.poll() is None:time.sleep(5);update()
            if p.returncode:raise RuntimeError(f'Stage failed (exit {p.returncode}); see {logname}')
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA not visible; run outside filesystem sandbox')
        if not (out/'validation_samples.csv').exists():
            from .labels import selected
            val=selected(rows(HERE/'artifacts/splits_v1/validation.csv'),protocol['validation_n'],c['seed'])
            assert all(r['split']=='validation' and r['city_code'] in ('34bc','36bc') for r in val)
            write_rows(out/'validation_samples.csv',val)
        update(stage='label_generation',total_candidates=24000,gpu=torch.cuda.get_device_name(0))
        labels=out/'labels';args=['finetune.bearing_loma.labels','--config',str(out/'label_config.json'),'--split',str(HERE/'artifacts/splits_v1/train.csv'),'--out',str(labels),'--n','24000','--device','cuda']
        if (labels/'selection.json').exists():args.append('--resume')
        child(args,'labels.log')
        index=json.loads((labels/'index.json').read_text());allrows=index['records']
        if len(allrows)!=24000:raise ValueError('Label generation did not visit all training candidates')
        approved=[r for r in allrows if 'artifact'in r];counts=Counter(r['city'] for r in approved);groups=defaultdict(set)
        for r in approved:
            group=re.match(r'blk_(\d+)_(\d+)_s_',Path(r['id']).name)
            if group is None:raise ValueError('Unexpected source image identifier')
            groups[r['city']].add(group.groups())
        quality=dict(candidates=len(allrows),approved=len(approved),approved_by_city=dict(counts),unique_groups_by_city={city:len(g) for city,g in groups.items()},
                     labels=sum(r['n_labels'] for r in approved),unchanged_thresholds=True)
        dump(out/'label_quality.json',quality)
        if any(counts[city]<protocol['min_approved_per_city'] or len(groups[city])<protocol['min_unique_groups_per_city'] for city in ('Tokyo','Taipei')):
            raise ValueError('Full-data quality/diversity gate failed; training not started. See label_quality.json; do not lower confidence automatically.')
        train_c=dict(c,steps=math.ceil(len(approved)*protocol['epochs']/c['accumulation']),eval_interval=math.ceil(len(approved)/c['accumulation']))
        cfg=out/'training_config.json'
        if cfg.exists() and json.loads(cfg.read_text())!=train_c:raise ValueError('Derived training config changed')
        dump(cfg,train_c)
        update(stage='training',approved_pairs=len(approved),optimizer_steps=train_c['steps'],epochs=protocol['epochs'])
        complete=any((p/'TRAIN_COMPLETE.json').exists() for p in out.glob('train_attempt*'))
        if not complete:
            candidates=sorted(out.glob('train_attempt*/step*.pt'),key=lambda p:int(p.stem[4:]),reverse=True)
            checkpoint=None
            for p in candidates:
                try:
                    saved=torch.load(p,weights_only=True,map_location='cpu')
                    if saved['config']==train_c and saved['labels_index_sha256']==sha(labels/'index.json'):checkpoint=p;break
                except Exception:continue
            attempts=list(out.glob('train_attempt*'));attempt=out/f'train_attempt{len(attempts)+1:02d}'
            args=['finetune.bearing_loma.train','--config',str(cfg),'--labels',str(labels),'--splits',str(HERE/'artifacts/splits_v1'),'--out',str(attempt),'--device','cuda','--validation-n',str(protocol['validation_n'])]
            if checkpoint and int(checkpoint.stem[4:])>=train_c['steps']:
                # Optimizer phase completed before the disconnect; retain checkpoint and finish selection.
                dump(out/'optimizer_complete_before_resume.json',dict(checkpoint=str(checkpoint),step=int(checkpoint.stem[4:])))
            else:
                if checkpoint:args.extend(['--resume',str(checkpoint)])
                child(args,f'{attempt.name}.log')
                dump(attempt/'TRAIN_COMPLETE.json',dict(completed_unix=time.time(),steps=train_c['steps']))
        update(stage='validation_selection')
        attempts=sorted(out.glob('train_attempt*'));zero=next((p/'validation_step000000.csv' for p in attempts if (p/'validation_step000000.csv').exists()),None)
        if zero is None:raise RuntimeError('Public validation reference missing')
        reference=predictions(zero);val_ids=[r['id'] for r in rows(out/'validation_samples.csv')]
        if [r['id'] for r in reference]!=val_ids:raise ValueError('Validation cohort changed')
        cities=['ALL','Tokyo','Taipei']
        def summaries(rr):return {city:summary([r for r in rr if city=='ALL' or r['city']==city]) for city in cities}
        public=summaries(reference)
        def rank(ss):
            e=float(ss['ALL']['raw_mean_m'])
            return [ss['ALL']['success_under10m'],-e if math.isfinite(e) else -1e30,-ss['ALL']['heading_mean_deg']]
        best=dict(model='public',checkpoint=None,rank=rank(public),validation=public);records=[]
        for p in out.glob('train_attempt*/step*.pt'):
            csv=p.parent/f'validation_step{p.stem[4:]}.csv'
            if not csv.exists():continue
            rr=predictions(csv)
            if [r['id'] for r in rr]!=val_ids:raise ValueError('Checkpoint validation cohort changed')
            ss=summaries(rr)
            eligible=all(ss[city]['success_under10m']>=public[city]['success_under10m'] and ss[city]['heading_valid_rate']>=public[city]['heading_valid_rate'] and ss[city]['heading_mean_deg']<=public[city]['heading_mean_deg']+1e-8 for city in cities)
            r=dict(model='finetuned',checkpoint=str(p.resolve()),checkpoint_sha256=sha(p),rank=rank(ss),validation=ss,eligible=eligible)
            records.append(r)
            if eligible and tuple(r['rank'])>tuple(best['rank']):best=r
        dump(out/'validation_selection.json',dict(selected=best,candidates=records,public=public,test_used=False,protocol_sha256=sha(out/'protocol.json')))
        from .model import Backend
        verified=Backend(train_c,'cuda',best['checkpoint'])
        dump(out/'selected_strict_load.json',verified.meta)
        del verified
        dump(out/'COMPLETE.json',dict(finished_unix=time.time(),elapsed_last_session_s=time.time()-started,selected=best,label_quality=quality,test_evaluated=False))
        update(stage='complete',selected_checkpoint=best['checkpoint'])
    except Exception:
        (out/'FAILED.txt').write_text(traceback.format_exc());update(stage='failed',error=traceback.format_exc());raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.out,a.resume)
