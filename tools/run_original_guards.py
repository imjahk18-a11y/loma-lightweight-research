"""Optional four original-path hash guards. Read original code; logs go to export."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    tests=[('phase6_original_sources','scripts',['test_phase6.SourceIsolationTests']),
           ('phase7_original_sources','phase7/scripts',['test_cache.CacheTests.test_original_frozen_files_are_unchanged'])]
    results=[];env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
    for name,folder,names in tests:
        with (a.out/f'{name}.log').open('x') as f:
            r=subprocess.run([sys.executable,'-B','-m','unittest','-v',*names],cwd=a.source/folder,env=env,stdout=f,stderr=subprocess.STDOUT)
        results.append({'group':name,'returncode':r.returncode})
    report={'passed':all(r['returncode']==0 for r in results),'tests_run':4,'results':results,
            'scope':'Original-location guards only; not advertised as portable offline tests','source_writes_or_GPU':False}
    (a.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
