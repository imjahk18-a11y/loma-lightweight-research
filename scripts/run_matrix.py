"""Sequential, process-isolated local GPU cohort. Final is gated by new authorization."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from benchmark import CFG, ROOT, dump, source_identity

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',choices=['smoke','development','final'],required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--gpu',default='0')
    ap.add_argument('--conditions',nargs='+')
    ap.add_argument('--opt-model',choices=['full','b128'])
    ap.add_argument('--opt-dtype',choices=['fp32','bf16','fp16'])
    ap.add_argument('--freeze',type=Path)
    ap.add_argument('--execute-final',action='store_true')
    a=ap.parse_args()
    if a.phase=='final' and not(a.freeze and a.execute_final):ap.error('Final requires frozen protocol and new explicit authorization via --execute-final')
    conditions=CFG['conditions']
    if a.opt_model or a.opt_dtype:
        if not(a.opt_model and a.opt_dtype):ap.error('Specify both optimization model/dtype')
        conditions=[{'name':'F_fastpath','model':a.opt_model,'dtype':a.opt_dtype,'fastpath':True}]
    if a.conditions:
        selected=set(a.conditions)
        if not selected.issubset({c['name'] for c in conditions}):ap.error('Unknown condition')
        conditions=[c for c in conditions if c['name'] in selected]
    a.out.mkdir(parents=True,exist_ok=False)
    repetitions=1 if a.phase=='smoke' else 5
    lo,hi=(0,5) if a.phase=='smoke' else (0,100) if a.phase=='development' else (100,1000)
    dump(a.out/'matrix.json',{'phase':a.phase,'conditions':conditions,'repetitions':repetitions,
        'kmin':lo,'kmax_exclusive':hi,'source_hashes':source_identity(),'condition_order':'rotating Latin order across repetitions','gpu':a.gpu})
    outcomes=[];failed=set()
    for repeat in range(repetitions):
        offset=repeat%len(conditions)
        for condition in conditions[offset:]+conditions[:offset]:
            name=condition['name']
            if name in failed:continue
            folder=a.out/name/f'r{repeat}'
            folder.parent.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,'-B',str(ROOT/'scripts/benchmark.py'),'--model',condition['model'],
                 '--dtype',condition['dtype'],'--condition',name,'--out',str(folder),
                 '--kmin',str(lo),'--kmax',str(hi),'--gpu',a.gpu,'--repetition',str(repeat)]
            if condition['fastpath']:cmd+=['--fastpath']
            if a.phase=='smoke' or (a.phase=='development' and repeat==0):cmd+=['--profile']
            if a.freeze:cmd+=['--freeze',str(a.freeze)]
            if a.phase=='final':cmd+=['--execute-final']
            print('START',name,'repeat',repeat,flush=True)
            with (folder.parent/f'r{repeat}.log').open('x') as log:
                result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
            outcomes.append({'condition':name,'repeat':repeat,'returncode':result.returncode,'run':str(folder)})
            if result.returncode:failed.add(name)
            print('END',name,'repeat',repeat,'returncode',result.returncode,flush=True)
    dump(a.out/'completed.json',{'phase':a.phase,'outcomes':outcomes,'failed_conditions':sorted(failed),
        'complete':not failed,'note':'Failed precision conditions are excluded, never reclassified as ordinary matching failures'})
    if failed:raise SystemExit(1)

if __name__=='__main__':main()
