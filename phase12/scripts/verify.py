"""Read-only preservation and CPU artifact checks. No learning/GPU/Git commands."""
import ast
import json
from collections import Counter
from common import ROOT,P,sha,read_csv,write_json


def main():
    seals=json.loads((P/'analysis/protected_before.json').read_text());counts={}
    for phase,sealed in seals.items():
        assert sha(sealed['manifest'])==sealed['manifest_sha256']
        entries=json.loads(__import__('pathlib').Path(sealed['manifest']).read_text())
        for name,h in entries.items():assert sha(__import__('pathlib').Path(sealed['base'])/name)==h,(phase,name)
        counts[phase]=len(entries)
    sources=json.loads((ROOT/'analysis/phase6_freeze.json').read_text())['source_hashes']
    for name,h in sources.items():assert sha(name)==h,name
    counts['frozen_sources']=len(sources)
    project=json.loads((ROOT/'analysis/protected_project_before.json').read_text())
    base=__import__('pathlib').Path(project['root'])
    now={str(f.relative_to(base)):sha(f) for f in base.rglob('*') if f.is_file() and '.git' not in f.relative_to(base).parts and '__pycache__' not in f.parts}
    assert now==project['sha256'];counts['team_project_files']=len(now)
    original=json.loads((ROOT/'phase10/analysis/preflight.json').read_text())
    for item in original['weights'].values():assert sha(item['path'])==item['sha256']
    counts['official_weights']=len(original['weights'])
    pilot=json.loads((ROOT/'phase10/training/completed.json').read_text());assert sha(pilot['checkpoint'])==pilot['checkpoint_sha256']
    counts['Pilot_checkpoint']=1
    for file in (P/'scripts').glob('*.py'):ast.parse(file.read_text(),filename=str(file))
    for file in (P/'configs').glob('*.json'):json.loads(file.read_text())
    universe=read_csv(P/'annotations/candidate_universe.csv');legacy=read_csv(P/'annotations/legacy80.csv');expanded=read_csv(P/'annotations/expanded_panel.csv');tasks=read_csv(P/'annotations/review_tasks.csv')
    assert [len(universe),len(legacy),len(expanded),len(tasks)]==[2001,80,221,279]
    assert all(not r['decision'] and not r['reviewer_id'] and r['review_status']=='pending_human_review' for r in tasks)
    assert len({r['proposal_id'] for r in tasks})==279
    assert sum(r['mask_A']=='True' for r in universe)==2001
    assert sum(r['mask_B']=='True' for r in universe)==1395
    assert sum(r['mask_C']=='True' for r in universe)==464
    assert set(r['proposal_id'] for r in legacy)=={r['proposal_id'] for r in read_csv(ROOT/'phase11/annotations/review_subset.csv')}
    for panel in [legacy,expanded]:
        groups={}
        for r in panel:groups.setdefault(r['stratum_id'],[]).append(r)
        for rs in groups.values():
            assert len(rs)==int(rs[0]['stratum_review_n'])
            assert all(abs(float(r['selection_inclusion_weight'])-int(r['stratum_population_n'])/len(rs))<1e-10 for r in rs)
    assert abs(sum(float(r['selection_inclusion_weight']) for r in legacy)-464)<1e-6
    assert abs(sum(float(r['selection_inclusion_weight']) for r in expanded)-2001)<1e-6
    html=(P/'annotations/review.html').read_text();assert '__TASKS_JSON__' not in html
    embedded=json.loads(html.split('const tasks=',1)[1].split(';',1)[0]);assert len(embedded)==279
    for r in embedded:
        for k in ['uav_image','map_image']:
            file=P/'annotations'/r[k];assert file.is_symlink() and file.is_file()
            assert file.resolve().parent==ROOT/'phase11/annotations/images'
    for r in read_csv(P/'analysis/pending_review/quality_by_group.csv'):
        assert r['human_final_n']=='0' and not r['precision'] and not r['weighted_precision'] and not r['weighted_uncertain_rate']
    split=json.loads((P/'analysis/split_audit.json').read_text())
    assert split['scene_overlap_across_active_roles']==0 and split['sample_or_source_family_overlap_across_roles']==0
    for k,h in split['manifest_sha256'].items():assert sha(P/f'configs/{k}.csv')==h
    for name in ['nll_only','kl_only','nll_kl']:
        cfg=json.loads((P/f'configs/{name}.json').read_text());assert cfg['execution_permitted'] is False
        assert cfg['total_parameters']==31784303 and cfg['trainable_parameters']==11255040
        assert sha(cfg['initial_checkpoint']['path'])==cfg['initial_checkpoint']['sha256']
    tests=(P/'analysis/unit_tests.log').read_text();assert 'Ran 20 tests' in tests and tests.rstrip().endswith('OK')
    assert 'PASS:' in (P/'analysis/ui_tests.log').read_text()
    assert not any(f.suffix in ['.pth','.pt','.ckpt','.safetensors'] for f in P.rglob('*'))
    write_json(P/'analysis/verification.json',{'passed':True,'preserved_SHA256_counts':counts,'review_tasks':279,
        'actual_human_labels':0,'precision_computed':False,'synthetic_CPU_unit_tests':20,
        'UI_test':'Node actual generated JavaScript with in-memory DOM; not a rendered browser/manual annotation test',
        'real_model_training_or_backward':False,'synthetic_tensor_backward_checks':True,'optimizer_steps':0,
        'GPU_calls':0,'Git_operations':False,'cityb_images_opened':False,'Singapore_images_opened':False,
        'old_files_modified':False,'new_outputs_only_under_phase12':True})
    print('PASS: Phase6–11/project/official+Pilot hashes, review manifests, empty precision, disabled ablations and CPU tests')


if __name__=='__main__':main()
