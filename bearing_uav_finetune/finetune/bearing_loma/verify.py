"""Material checks: frozen-parameter integrity, AMP backward, malformed labels,
and all-sample failure accounting. Uses real pretrained and cached features.
"""
import argparse
import json
from pathlib import Path
import torch
import numpy as np
from .common import config,DEFAULT,dump,seed_all
from .model import Backend
from .train import loss_for
from .evaluate import summary

def main(c,checkpoint,labels,out,device,config_path=DEFAULT):
    from imatch.matchers import get_matcher
    seed_all(c['seed'],c['threads']);b=get_matcher('loma-bearing-ft',device=device,checkpoint=checkpoint,config_path=config_path)
    saved=torch.load(checkpoint,weights_only=True,map_location='cpu')
    base=torch.load(Path(c['weights_dir'])/'loma_B.pt',weights_only=True,map_location='cpu',mmap=True)
    changes={k:float((v-base[k].float()).abs().max()) for k,v in saved['matcher'].items()}
    changed=[k for k,v in changes.items() if v>0]
    assert changed and all(k.startswith(('transformers.8.','log_assignment.8.')) for k in changed)
    index=json.loads((Path(labels)/'index.json').read_text());f=torch.load(Path(labels)/next(r['artifact'] for r in index['records'] if 'artifact'in r),weights_only=True,map_location='cpu')
    b.train_scope('last_block')
    selected_loss=[]
    for r in index['records']:
        if 'artifact' not in r:continue
        ff=torch.load(Path(labels)/r['artifact'],weights_only=True,map_location='cpu')
        with torch.no_grad():selected_loss.append(float(loss_for(b,ff,'last_block')))
    invalid_nan={**f,'d0':f['d0'].clone()};invalid_nan['d0'][0,0,0]=float('nan')
    rejected=[]
    for name,bad in [('nan_feature',invalid_nan),('outside_label',{**f,'i':f['i']+100000})]:
        try:loss_for(b,bad,'last_block')
        except (ValueError,FloatingPointError) as e:rejected.append(dict(case=name,error=str(e)))
        else:raise AssertionError('Malformed labels were accepted')
    if b.device.type=='cuda':
        b.amp=True;optim=torch.optim.AdamW((p for p in b.model.parameters() if p.requires_grad),lr=1e-5)
        scaler=torch.amp.GradScaler('cuda');optim.zero_grad()
        with torch.autocast('cuda',dtype=torch.float16):loss=loss_for(b,f,'last_block')
        assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(optim)
        assert all(torch.isfinite(p.grad).all() for p in b.model.parameters() if p.grad is not None)
        scaler.step(optim);scaler.update()
        assert all(torch.isfinite(p).all() for p in b.model.parameters() if p.requires_grad)
        amp=float(loss)
    else:amp='not run on CPU'
    # Failed predictions contribute infinity in raw error, zero success, and retain denominator.
    rs=[dict(raw_error_m=float('inf'),valid=False,seconds=1.,heading_error_deg=float('nan'),success_under10m=False,
             raw_failure=True,legacy_clip_center_error_m=0.,legacy_failure=True,heading_valid=False,n_match=0,n_inlier=0,n_angles=8),
        dict(raw_error_m=2.,valid=True,seconds=2.,heading_error_deg=3.,success_under10m=True,
             raw_failure=False,legacy_clip_center_error_m=2.,legacy_failure=False,heading_valid=True,n_match=20,n_inlier=15,n_angles=1)]
    s=summary(rs);assert s['n']==2 and s['success_under10m']==.5 and s['failure_rate']==.5 and s['raw_mean_m']=='Infinity'
    dump(out,dict(changed_parameters=changed,max_change=max(changes.values()),frozen_matcher_unchanged=True,
                  malformed_label_checks=rejected,amp_step_loss=amp,failure_accounting=s,checkpoint_strict_load=True,
                  selected_checkpoint_fixed_cohort_mean_loss=float(np.mean(selected_loss)),
                  note='AMP optimizer step performed on disposable in-memory model; saved checkpoint untouched.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(DEFAULT));p.add_argument('--checkpoint',required=True);p.add_argument('--labels',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='cuda');a=p.parse_args();main(config(a.config),a.checkpoint,a.labels,a.out,a.device,a.config)
