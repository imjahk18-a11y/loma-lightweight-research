"""Rerun ONLY development inference on corrected100 unique pairs. Never retrain pilot."""
import json
import subprocess
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase10'
PY='@PYTHON@'


def main():
    jobs=[('dev_b128','b128',2048,.1),('dev_t005','b128',2048,.05),('dev_t015','b128',2048,.15),
          ('dev_t020','b128',2048,.2),('dev_n1536','b128',1536,.1),('dev_n1024','b128',1024,.1),
          ('dev_n3072','b128',3072,.1),('dev_full','full',2048,.1),('dev_pilot_student','b128',2048,.1)]
    try:
        for name,model,n,t in jobs:
            state={'stage':name,'time_utc':datetime.now(timezone.utc).isoformat(),'cohort':'corrected100unique','pilot_retrained':False}
            (P/'analysis/controller_repaired_state.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state),flush=True)
            args=[PY,'-B','phase10/scripts/infer.py','--manifest','phase10/data_unique100/dev_100.csv',
                  '--out',f'phase10/runs_unique100/{name}','--model',model,'--condition',name,'--keypoints',str(n),'--threshold',str(t),'--gpu','0']
            if name=='dev_pilot_student':args+=['--checkpoint',str(P/'training/pilot_B128.pth')]
            with (P/'analysis'/f'repaired_{name}.log').open('x') as f:
                result=subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError(f'{name} failed')
        state={'stage':'complete','time_utc':datetime.now(timezone.utc).isoformat(),'cohort':'corrected100unique','additional_optimizer_steps':0}
        (P/'analysis/controller_repaired_state.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state),flush=True)
    except BaseException as exc:
        (P/'analysis/controller_repaired_state.json').write_text(json.dumps({'stage':'stopped_error','error':repr(exc)},indent=2)+'\n');raise


if __name__=='__main__':main()
