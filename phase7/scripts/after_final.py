"""Wait for the approved final run, then separate CPU analysis and cache development.

No final inference settings are modified or selected here. Cache conditions are
predeclared Full BF16/FP16, development k0..99 only, no future-map prefill.
"""
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PHASE=ROOT/'phase7'

def state(stage,**extra):
    record={'stage':stage,'utc':datetime.now(timezone.utc).isoformat(),**extra}
    (PHASE/'analysis/controller_state.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)

def command(args,name):
    state(name)
    with (PHASE/'analysis'/f'{name}.log').open('x') as log:
        subprocess.run([sys.executable,'-B',*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)

def main():
    marker=ROOT/'runs/phase6_final_v1/completed.json'
    state('waiting_for_frozen_final')
    while not marker.exists():time.sleep(20)
    result=json.loads(marker.read_text())
    if not result['complete'] or result['failed_conditions']:raise RuntimeError('Final run reported failed conditions; preserve and inspect before cache work')
    command([PHASE/'scripts/analyze_final.py','--run',ROOT/'runs/phase6_final_v1','--out',PHASE/'final_analysis'],'final_analysis')
    smoke=PHASE/'runs/cache_smoke_v1'
    command([PHASE/'scripts/cache_matrix.py','--stage','smoke','--out',smoke],'cache_smoke')
    command([PHASE/'scripts/analyze_cache.py','--cohort',smoke,'--out',PHASE/'cache_smoke_analysis'],'cache_smoke_analysis')
    development=PHASE/'runs/cache_development_v1'
    command([PHASE/'scripts/cache_matrix.py','--stage','development','--out',development,'--smoke',smoke],'cache_development')
    command([PHASE/'scripts/analyze_cache.py','--cohort',development,'--out',PHASE/'cache_development_analysis'],'cache_development_analysis')
    state('complete',final_unique_n_per_condition=900,final_latency_repetitions=5,cache_scope='development100 only')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        traceback.print_exc();state('failed_preserved',error=repr(exc));raise SystemExit(1)
