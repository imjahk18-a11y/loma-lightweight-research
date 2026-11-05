"""Sample-paired continuous diagnostics, not new model runs or training."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase11'
sys.path.insert(0,str(ROOT/'phase9'))
sys.path.insert(0,str(P/'scripts'))
from common import csv_read,csv_write
from analyze_settings import read_run,paired_bootstrap
from analyze import PATHS


def main():
    runs={key:read_run(path)[1] for key,path in PATHS.items()}
    names=sorted(runs['A']);groups=[runs['A'][s]['raw']['scene_id'] for s in names]
    out=[]
    for con in csv_read(P/'analysis/paired_contrasts.csv')[:4]:
        c,b=con['candidate'],con['reference']
        for metric in ['position_error_m','n_match','n_inl','mean_compute_ms']:
            def value(key,s):
                return float(runs[key][s]['mean_compute_ms'] if metric=='mean_compute_ms' else runs[key][s]['raw'][metric])
            delta=np.array([value(c,s)-value(b,s) for s in names]);ci,scene=paired_bootstrap(delta,groups)
            inc=int((delta>0).sum());dec=int((delta<0).sum())
            out.append({'contrast':con['contrast'],'metric':metric,'candidate_minus_reference_mean':float(delta.mean()),
                        'candidate_minus_reference_median':float(np.median(delta)),
                        'paired_mean_CI95_low':ci[0],'paired_mean_CI95_high':ci[1],
                        'scene_mean_CI95_low':scene[0],'scene_mean_CI95_high':scene[1],
                        'increased':inc,'decreased':dec,'unchanged':int((delta==0).sum()),
                        'paired_sign_test_unadjusted_p':binomtest(inc,inc+dec).pvalue if inc+dec else 1.,
                        'interpretation':'exploratory; latency across sessions cannot identify causal speed effect; sign test assumes independent samples'})
    csv_write(P/'analysis/paired_continuous_metrics.csv',out)
    print('16 sample-paired continuous contrasts; five repeats averaged per sample before comparison')


if __name__=='__main__':main()
