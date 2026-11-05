"""Freeze development-only decisions; prepares final evaluation but never executes it."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from analyze_phase6 import read
from benchmark import CFG,dump,sha,source_identity
from source_compatibility import compatible_sources

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--development',nargs='+',type=Path,required=True)
    ap.add_argument('--analysis',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--optimization-parity',type=Path)
    a=ap.parse_args()
    identity=source_identity();conditions=[]
    for cohort in a.development:
        matrix,results,failed=read(cohort)
        if matrix['phase']!='development' or matrix['kmin']!=0 or matrix['kmax_exclusive']!=100:raise ValueError('Use only k0..99 development')
        if failed:raise ValueError('Failed conditions must be resolved/excluded explicitly before freeze')
        if not compatible_sources(matrix['source_hashes'],identity):raise ValueError('Reference benchmark runtime changed since development')
        for condition in matrix['conditions']:
            if condition['name'] not in results:raise ValueError('Condition has no complete measurements')
            conditions.append(condition)
    manifest=json.loads((a.analysis/'analysis.json').read_text())
    if manifest['failed_conditions']:raise ValueError('Cannot freeze failed condition')
    table=pd.read_csv(a.analysis/'comparison.csv')
    if set(table.condition)!={c['name'] for c in conditions} or table.n_unique_samples.ne(100).any() or table.repetitions.ne(5).any():raise ValueError('Analysis coverage differs')
    baseline=float(table.loc[table.condition=='A_full_fp32','success_10m_pct'].iloc[0])
    eligible=table[table.success_10m_pct>=baseline-1.0].sort_values('compute_mean_ms')
    primary=str(eligible.iloc[0].condition)
    light=eligible[(eligible.params<=341523567*.2)&(eligible.checkpoint_bytes<=757888113*.2)&(eligible.compute_speedup>=1.5)]
    parity=None
    if a.optimization_parity:
        parity=json.loads(a.optimization_parity.read_text())
        if not parity['all_development_pairs_identical']:raise ValueError('Optimized outputs differ')
    record={'utc_frozen':datetime.now(timezone.utc).isoformat(),'protocol':CFG,'source_hashes':identity,
       'development_cohorts':[str(p) for p in a.development],'conditions':conditions,
       'analysis_comparison_sha256':sha(a.analysis/'comparison.csv'),
       'primary_accuracy_eligible_condition':primary,
       'lightweight_candidate_meeting_development_point_targets':str(light.iloc[0].condition) if len(light) else None,
       'targets':CFG['adoption_targets_pre_final'],'optimization_parity':parity,
       'final_run_executed':False,'final_run_requires_new_user_approval':True,
       'scoped_revision_record':'analysis/fastpath_only_revision.json; NumPy/Tensor handling fix only within fastpath; reference AST identical',
       'interpretation':'Development only. Final paired CI must satisfy frozen accuracy margin; no final-driven retuning. If no B128 target-qualified candidate, report tradeoffs rather than asserting maintained accuracy.'}
    dump(a.out,record)
    print(json.dumps(record,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
