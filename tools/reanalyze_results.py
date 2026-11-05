"""Recompute Phase7 table/Phase11 paired contrasts without data, weights or GPU.

Historical runtime hash equality is not re-certified by this offline calculation.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();work=a.work.resolve();out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    # Isolated interpreters avoid the legacy projects' different common/analyze module names.
    scripts=[('singapore_final',[
        'import sys;from pathlib import Path',f'sys.path.insert(0,{str(work/"scripts")!r})',
        f'sys.path.insert(0,{str(Path(__file__).resolve().parent)!r})',
        'from archive_identity import offline_identity','import analyze_phase6',
        f'analyze_phase6.source_identity=lambda:offline_identity({str(work)!r})',
        'from analyze_phase6 import summarize',
        f'summarize([Path({str(work/"runs/phase6_final_v1")!r})],Path({str(out/"singapore_final")!r}))']),
      ('citya_phase11',[
        'import sys;from pathlib import Path',f'sys.path.insert(0,{str(work/"phase11/scripts")!r})',
        'import analyze',f'analyze.main(Path({str(out/"citya_phase11")!r}))'])]
    results=[]
    for name,code in scripts:
        with (out/f'{name}.log').open('x') as log:
            r=subprocess.run([sys.executable,'-B','-c',';'.join(code)],cwd=work,stdout=log,stderr=subprocess.STDOUT)
        results.append({'analysis':name,'returncode':r.returncode})
    passed=all(r['returncode']==0 for r in results)
    if passed:
        import pandas as pd
        for reproduced,archived in [
            (out/'singapore_final/comparison.csv',work/'phase7/final_analysis/comparison.csv'),
            (out/'citya_phase11/threshold_distillation_comparison.csv',work/'phase11/threshold_distillation_comparison.csv')]:
            left,right=pd.read_csv(reproduced),pd.read_csv(archived)
            pd.testing.assert_frame_equal(left,right,check_exact=False,rtol=1e-10,atol=1e-10)
    report={'passed':passed,'results':results,'matches_archived_tables':passed,
            'runtime_hashes_recertified':False,'new_model_inference':False,'new_measurements':False,
            'offline_provenance_callback':'Archive script hashes replace only current runtime hash metadata; numerical analysis unchanged.',
            'scope':'Recalculation of saved measurements only; 5 timing repeats never become 5x accuracy n.'}
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
