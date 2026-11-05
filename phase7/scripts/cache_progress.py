"""Read-only cache-development progress; no GPU/model operations."""
import json
import re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def progress():
    p=ROOT/'phase7';state=json.loads((p/'analysis/controller_state.json').read_text())
    cohort=p/'runs/cache_development_v1';log=p/'analysis/cache_development.log'
    starts=re.findall(r'^START (\S+) repeat (\d+)$',log.read_text(),re.M) if log.exists() else []
    latest={}
    if starts:
        condition,rep=starts[-1];child=cohort/condition/f'r{rep}.log';records=[]
        if child.exists():
            for line in child.read_text().splitlines():
                if line.startswith('{'):
                    try:records.append(json.loads(line))
                    except json.JSONDecodeError:pass
        latest={'condition':condition,'repeat':int(rep),'last_k':records[-1].get('k') if records else None}
    return {'stage':state['stage'],'cache_completed_processes':len(list(cohort.glob('*/r*/completed.json'))),
            'cache_planned_processes':30,'latest':latest,'failures':[str(x.relative_to(ROOT)) for x in (p/'runs').rglob('FAILED.json')] if (p/'runs').exists() else []}

if __name__=='__main__':print(json.dumps(progress(),ensure_ascii=False))
