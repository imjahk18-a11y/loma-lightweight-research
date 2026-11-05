"""Read-only progress for the frozen final cohort; no accuracy-based decisions."""
import json
import re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def progress():
    cohort=ROOT/'runs/phase6_final_v1'
    finished=list(cohort.glob('*/r*/completed.json'))
    launcher=ROOT/'phase7/analysis/final_launcher.log'
    starts=re.findall(r'^START (\S+) repeat (\d+)$',launcher.read_text(),re.M) if launcher.exists() else []
    latest={}
    if starts:
        condition,repeat=starts[-1];log=cohort/condition/f'r{repeat}.log'
        records=[]
        if log.exists():
            for line in log.read_text().splitlines():
                if line.startswith('{'):
                    try:records.append(json.loads(line))
                    except json.JSONDecodeError:pass
        latest={'condition':condition,'repeat':int(repeat),'last_reported_k':records[-1].get('k') if records else None}
    failures=[str(p.relative_to(ROOT)) for p in cohort.glob('*/r*/FAILED.json')]
    return {'completed_processes':len(finished),'planned_processes':25,'latest':latest,'failures':failures,
            'cohort_completed':(cohort/'completed.json').exists(),'accuracy_n_per_condition':900,'latency_repeats':5}

if __name__=='__main__':print(json.dumps(progress(),ensure_ascii=False))
