"""New development-only cache cohorts. Frozen final evaluation must complete first."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark import dump,sha

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['smoke','development'],required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--smoke',type=Path)
    a=ap.parse_args()
    final=json.loads((ROOT/'runs/phase6_final_v1/completed.json').read_text())
    if not final['complete'] or final['failed_conditions']:raise ValueError('Final cohort not successfully completed')
    if a.stage=='development':
        if not a.smoke:ap.error('Development requires --smoke')
        smoke=json.loads((a.smoke/'completed.json').read_text())
        if not smoke['complete']:raise ValueError('Cache smoke did not pass')
        if not (a.smoke/'parity.json').is_file() or not json.loads((a.smoke/'parity.json').read_text())['all_pairs_identical']:raise ValueError('Cache smoke parity not verified')
    a.out.mkdir(parents=True,exist_ok=False)
    repetitions=1 if a.stage=='smoke' else 5
    n=5 if a.stage=='smoke' else 100
    conditions=[{'dtype':dtype,'mode':mode} for dtype in ['bf16','fp16'] for mode in ['uncached','cold','online']]
    dump(a.out/'matrix.json',{'stage':a.stage,'n':n,'repetitions':repetitions,'conditions':conditions,
       'original_k_order_preserved':True,'time_contiguous_navigation_trace':False,
       'source_hashes':{str(ROOT/'phase7/scripts'/name):sha(ROOT/'phase7/scripts'/name) for name in ['cache_backend.py','cache_benchmark.py','cache_matrix.py','feature_lru.py']}})
    results=[];failed=set()
    for rep in range(repetitions):
        offset=rep%len(conditions)
        for c in conditions[offset:]+conditions[:offset]:
            name=f"{c['dtype']}_{c['mode']}"
            if name in failed:continue
            folder=a.out/name/f'r{rep}';folder.parent.mkdir(parents=True,exist_ok=True)
            args=[sys.executable,'-B',str(ROOT/'phase7/scripts/cache_benchmark.py'),'--dtype',c['dtype'],
                 '--mode',c['mode'],'--out',str(folder),'--gpu','0','--repetition',str(rep),'--n',str(n)]
            print('START',name,'repeat',rep,flush=True)
            with (folder.parent/f'r{rep}.log').open('x') as log:
                p=subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            results.append({'dtype':c['dtype'],'mode':c['mode'],'repeat':rep,'returncode':p.returncode})
            print('END',name,'repeat',rep,'returncode',p.returncode,flush=True)
            if p.returncode:failed.add(name)
    dump(a.out/'completed.json',{'complete':not failed,'failed_conditions':sorted(failed),'outcomes':results})
    if failed:raise SystemExit(1)

if __name__=='__main__':main()
