"""Selection reads ONLY training-city validation predictions, never test reports."""
from collections import Counter
import json
import numpy as np
from ..common import HERE,dump,sha
from ..data import rows,write_rows
from ..evaluate import summary
from .analyze import predictions

ART=HERE/'artifacts';OUT=ART/'followup_v1'

def run():
    arms={name:OUT/f'train_{name}' for name in ('natural','city_balanced')}
    reference=predictions(arms['natural']/'validation_step000000.csv');ids=[r['id'] for r in reference]
    # Enforce known fixed validation cohort and prohibit test cities.
    allowed=rows(ART/'train_gpu_128_v1/validation_samples.csv')
    assert ids==[r['id'] for r in allowed] and all(r['city'] in ('Tokyo','Taipei') for r in reference)
    baseline={city:summary([r for r in reference if city=='ALL' or r['city']==city]) for city in ('ALL','Tokyo','Taipei')}
    table=[];candidates=[];deltas=[];exposure={};candidate_manifest=[]
    for city,s in baseline.items():table.append(dict(arm='public',step=0,city=city,**s,heading_delta_vs_public=0.,guard_eligible=True))
    for arm,path in arms.items():
        draws=rows(path/'training_draws.csv');exposure[arm]={city:dict(draws=sum(r['city_code']==code for r in draws),unique_images=len({r['id'] for r in draws if r['city_code']==code})) for city,code in [('Tokyo','34bc'),('Taipei','36bc')]}
        for p in sorted(path.glob('validation_step*.csv')):
            step=int(p.stem.removeprefix('validation_step'));rr=predictions(p);assert [r['id'] for r in rr]==ids
            if step==0:
                assert all(abs(x['raw_error_m']-y['raw_error_m'])<1e-6 and abs(x['heading_error_deg']-y['heading_error_deg'])<1e-6 for x,y in zip(rr,reference))
                continue
            ss={city:summary([r for r in rr if city=='ALL' or r['city']==city]) for city in baseline}
            eligible=all(s['success_under10m']+1e-12>=baseline[city]['success_under10m'] and s['heading_valid_rate']+1e-12>=baseline[city]['heading_valid_rate'] and s['heading_mean_deg']<=baseline[city]['heading_mean_deg']+1e-8 for city,s in ss.items())
            for city,s in ss.items():table.append(dict(arm=arm,step=step,city=city,**s,heading_delta_vs_public=s['heading_mean_deg']-baseline[city]['heading_mean_deg'],guard_eligible=eligible))
            for x,y in zip(reference,rr):deltas.append(dict(arm=arm,step=step,id=y['id'],city=y['city'],public_success=x['success_under10m'],followup_success=y['success_under10m'],
                                                        public_heading_error=x['heading_error_deg'],followup_heading_error=y['heading_error_deg'],heading_delta_deg=y['heading_error_deg']-x['heading_error_deg']))
            rank=(ss['ALL']['success_under10m'],-float(ss['ALL']['raw_mean_m']),-ss['ALL']['heading_mean_deg'])
            checkpoint=path/f'step{step:06d}.pt'
            record=dict(arm=arm,step=step,checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha(checkpoint),eligible=eligible,rank=list(rank),validation=ss)
            candidate_manifest.append(record)
            if eligible:candidates.append(record)
    public=dict(arm='public',step=0,checkpoint=None,rank=[baseline['ALL']['success_under10m'],-float(baseline['ALL']['raw_mean_m']),-baseline['ALL']['heading_mean_deg']],validation=baseline,eligible=True)
    candidates.insert(0,public);chosen=max(candidates,key=lambda r:tuple(r['rank']))
    write_rows(OUT/'validation_followup_metrics.csv',table);write_rows(OUT/'validation_heading_paired.csv',deltas)
    dump(OUT/'training_exposure.json',exposure)
    dump(OUT/'validation_selection.json',dict(protocol_sha256=sha(OUT/'protocol.json'),validation_ids_sha256=sha(arms['natural']/'validation_samples.csv'),
                                             selected=chosen,candidates=candidate_manifest,public_baseline=public,
                                             selection_reads=['training-city validation predictions ONLY'],
                                             note='Per-run best.json is position-only diagnostic. This file is the final predeclared city/heading-guard selection. No new model evaluated on test.'))
    print(json.dumps(dict(exposure=exposure,selected=chosen),indent=2))

if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(OUT));a=p.parse_args();OUT=Path(a.out);run()
