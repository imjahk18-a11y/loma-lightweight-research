"""Development-only parity-gated optimization, using the same Full FP32 checkpoint."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from analyze_phase6 import read
from benchmark import ROOT

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference-development',type=Path,required=True)
    ap.add_argument('--reference-smoke',type=Path,required=True)
    ap.add_argument('--prefix',required=True)
    a=ap.parse_args()
    matrix,conditions,failed=read(a.reference_development)
    if matrix['phase']!='development' or failed:raise ValueError('Five-condition development run must be complete first')
    if conditions['A_full_fp32']['accuracy'].shape[0]!=100:raise ValueError('Need 100 development samples')
    for phase,reference in [('smoke',a.reference_smoke),('development',a.reference_development)]:
        out=ROOT/'runs'/f'{a.prefix}_{phase}'
        command=[sys.executable,'-B',str(ROOT/'scripts/run_matrix.py'),'--phase',phase,'--out',str(out),
                 '--gpu','0','--opt-model','full','--opt-dtype','fp32']
        subprocess.run(command,cwd=ROOT,check=True)
        subprocess.run([sys.executable,'-B',str(ROOT/'scripts/check_optimization.py'),
                        '--reference',str(reference),'--optimized',str(out),
                        '--out',str(ROOT/'analysis'/f'{a.prefix}_{phase}_parity.json')],cwd=ROOT,check=True)

if __name__=='__main__':main()
