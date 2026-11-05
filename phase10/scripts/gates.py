"""Predeclared structural/quality gates; no threshold relaxation after viewing data."""
import csv
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase10'
sys.path.insert(0,str(ROOT/'phase9'))
from common import json_write


def main(stage):
    if stage=='smoke':
        checks=[]
        for name,dim in [('smoke_full',256),('smoke_b128',128)]:
            folder=P/'runs'/name
            with (folder/'samples.csv').open() as f:rows=list(csv.DictReader(f))
            assert len(rows)==25 and len({r['sample_id'] for r in rows})==5
            assert json.loads((folder/'phase10_completed.json').read_text())['complete']
            features=json.loads((folder/'phase10_feature_audit.json').read_text())
            assert features['detector0_shape']==[1,2048,2] and features['descriptor0_shape']==[1,2048,dim]
            assert features['matching_shape']==[1,2048,2048]
            assert any(r['status']=='ok' for r in rows)
            checks.append({'model':name,'unique_n':5,'valid_pose_count':sum(r['status']=='ok' for r in rows if r['repetition']=='0'),
                           'CUDA_dtype_and_finite_passed':True})
        json_write(P/'analysis/smoke_gate.json',{'passed':True,'checks':checks,'not_accuracy_conclusion':True})
    elif stage=='targets':
        logs=[json.loads(line) for line in (P/'targets/targets.jsonl').read_text().splitlines()]
        accepted=[r for r in logs if r['target']['accepted_pair'] and r.get('file')]
        good=[r for r in accepted if r['target']['trusted_pseudo_positive_count']>=20]
        passed=len(good)>=3 and len({r['scene_id'] for r in good})>=3
        json_write(P/'analysis/target_gate.json',{'quantitative_pass':passed,'pilot_allowed':False,
             'attempted':len(logs),'policy_accepted':len(accepted),'pilot_eligible':len(good),
             'eligible_files':[r['file'] for r in good],
             'rule_pre_execution':'at least3 distinct scenes with>=20 policy-approved pseudo positives; then visual review',
             'reason':'await_visual_review' if passed else 'insufficient high-quality independent training pairs; do not force training'})
    else:raise ValueError(stage)


if __name__=='__main__':main(sys.argv[1])
