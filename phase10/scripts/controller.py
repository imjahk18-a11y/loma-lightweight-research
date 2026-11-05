"""Serial authorized Phase10 controller. No cityb, legacy evaluation, or Git."""
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase10'
PY='@PYTHON@'


def status(stage,**kwargs):
    record={'stage':stage,'time_utc':datetime.now(timezone.utc).isoformat(),**kwargs}
    (P/'analysis/controller_state.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)


def job(name,args):
    status(name)
    with (P/'analysis'/f'{name}.log').open('x') as f:
        result=subprocess.run([PY,'-B',*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'{name} failed; log preserved')


def inference(name,model,manifest,keypoints=2048,threshold=.1,checkpoint=None,profile=False):
    cmd=['phase10/scripts/infer.py','--manifest',f'phase9/data_v2/{manifest}.csv','--out',f'phase10/runs/{name}',
         '--model',model,'--condition',name,'--keypoints',str(keypoints),'--threshold',str(threshold),'--gpu','0']
    if checkpoint:cmd+=['--checkpoint',str(checkpoint)]
    if profile:cmd+=['--profile']
    job(name,cmd)


def main():
    try:
        inference('smoke_full','full','dev_smoke',profile=True)
        inference('smoke_b128','b128','dev_smoke',profile=True)
        job('smoke_gate',['phase10/scripts/gates.py','smoke'])
        conditions=[('dev_b128',2048,.1),('dev_t005',2048,.05),('dev_t015',2048,.15),('dev_t020',2048,.2),
                    ('dev_n1536',1536,.1),('dev_n1024',1024,.1),('dev_n3072',3072,.1)]
        for name,n,t in conditions:inference(name,'b128','dev_pilot',n,t)
        inference('dev_full','full','dev_pilot')
        job('teacher_targets',['phase10/scripts/export_targets.py'])
        job('target_gate',['phase10/scripts/gates.py','targets'])
        gate=json.loads((P/'analysis/target_gate.json').read_text())
        if gate['quantitative_pass']:
            status('awaiting_target_visual_review')
            review=P/'analysis/target_visual_review.json'
            for _ in range(360):
                if review.exists():break
                time.sleep(5)
            if not review.exists():raise RuntimeError('Target review missing; pilot not started')
            gate['pilot_allowed']=json.loads(review.read_text())['pilot_allowed']
        if gate['pilot_allowed']:
            job('pilot_training',['phase10/scripts/train_pilot.py'])
            if json.loads((P/'training/completed.json').read_text())['complete']:
                inference('dev_pilot_student','b128','dev_pilot',checkpoint=P/'training/pilot_B128.pth')
        else:status('pilot_skipped',reason=gate['reason'])
        status('GPU_stages_complete')
    except BaseException as exc:
        status('stopped_error',error=repr(exc));raise


if __name__=='__main__':main()
