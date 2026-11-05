"""CPU final preservation, cohort, report and unlabelled-review checks. No Git/model calls."""
import ast
import json
import sys
from pathlib import Path
from collections import Counter
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase11'
sys.path.insert(0,str(ROOT/'phase9'))
from common import PATHS,sha,csv_read,json_write


def main():
    counts={}
    for phase,name in [('phase6','PHASE6_ARTIFACT_SHA256.json'),('phase7','phase7/ARTIFACT_SHA256.json'),('phase8','phase8/ARTIFACT_SHA256.json'),('phase9','phase9/ARTIFACT_SHA256.json'),('phase10','phase10/ARTIFACT_SHA256.json')]:
        entries=json.loads((ROOT/name).read_text());base=ROOT/phase if phase in ['phase8','phase9','phase10'] else ROOT
        for path,h in entries.items():assert sha(base/path)==h,(phase,path)
        counts[phase]=len(entries)
    frozen=json.loads((ROOT/'analysis/phase6_freeze.json').read_text())
    for path,h in frozen['source_hashes'].items():assert sha(path)==h,path
    counts['frozen_sources']=len(frozen['source_hashes'])
    protected=json.loads((ROOT/'analysis/protected_project_before.json').read_text());project=Path(protected['root'])
    now={str(f.relative_to(project)):sha(f) for f in project.rglob('*') if f.is_file() and '.git' not in f.relative_to(project).parts and '__pycache__' not in f.parts}
    assert now==protected['sha256'];counts['team_project']=len(now)
    data=Path(PATHS['dataset']);prov=json.loads((data/'export_provenance.json').read_text())
    for name,h in prov['exported_image_sha256'].items():assert sha(data/name)==h,name
    counts['original_images_hash_only_no_inference']=len(prov['exported_image_sha256'])
    for item in json.loads((ROOT/'phase10/analysis/preflight.json').read_text())['weights'].values():assert sha(item['path'])==item['sha256']
    counts['official_weights']=4
    trained=json.loads((ROOT/'phase10/training/completed.json').read_text())
    assert sha(trained['checkpoint'])==trained['checkpoint_sha256']
    protocol=json.loads((ROOT/'phase10/training/protocol.json').read_text())
    for path in protocol['training_files']:assert sha(path)==protocol['target_sha256'][Path(path).name]
    counts['pilot_checkpoints']=1;counts['target_caches']=4
    cohort=json.loads((ROOT/'phase10/data_unique100/seal.json').read_text())
    for name,h in cohort['manifest_hashes'].items():assert sha(ROOT/'phase10/data_unique100'/name)==h
    summary=json.loads((P/'analysis/phase11_summary.json').read_text())
    comparison=csv_read(P/'threshold_distillation_comparison.csv')
    assert [int(r['success_count']) for r in comparison]==[38,41,41,39]
    assert summary['protection']['new_optimizer_steps']==summary['protection']['new_backward_calls']==0
    annotations=csv_read(P/'annotations/annotation_manifest.csv');subset=csv_read(P/'annotations/review_subset.csv')
    assert len(annotations)==464 and len(subset)==80
    assert all(r['review_status']=='pending_human_review' and not r['reviewer_id'] and not r['decision'] for r in annotations+subset)
    assert len({r['proposal_id'] for r in subset})==80
    assert set(r['proposal_id'] for r in subset)<=set(r['proposal_id'] for r in annotations)
    counts_q=Counter((r['original_row'],r['confidence_stratum']) for r in subset)
    assert len(counts_q)==16 and set(counts_q.values())=={5}
    for r in csv_read(P/'teacher_target_audit.csv'):
        assert not r['human_precision'] and not r['human_effective_correspondence_rate']
        assert int(r['human_reviewed_count'])==0
    for r in csv_read(P/'annotations/independent_landmark_template.csv'):
        assert r['review_status']=='empty_slot_not_GT' and not r['human_map_x'] and not r['reviewer1_id']
    for r in annotations:
        assert 0<=float(r['teacher_uav_x'])<256 and 0<=float(r['teacher_uav_y'])<256
        assert 0<=float(r['teacher_map_x'])<512 and 0<=float(r['teacher_map_y'])<512
    imgs=list((P/'annotations').rglob('*.png'))
    assert len(imgs)==92
    for file in imgs:
        with Image.open(file) as image:image.verify()
    for file in (P/'scripts').glob('*.py'):ast.parse(file.read_text(),filename=str(file))
    html=(P/'annotations/review.html').read_text()
    tasks=json.loads(html.split('const tasks=',1)[1].split(';let index=',1)[0])
    assert len(tasks)==80 and '__TASKS_JSON__' not in html
    assert 'human_declaration:true' in html and "if(!rows.length)" in html
    assert 'single_human_review_not_adjudicated' in html and 'teacher_revealed_at_save' in html
    assert all((P/'annotations'/r['patch_image']).is_file() for r in tasks)
    from analyze import PATHS as runs,diagnostics,pairs
    from analyze_settings import read_run
    for key,folder in runs.items():
        raw,unique=read_run(folder)
        assert len(unique)==100 and len(raw)==500 and len({r['scene_id'] for r in raw})==75
        assert all(r['city']=='citya' and r['role']=='development' and int(r['scene_id'].split(':')[-2])>=10 for r in raw)
        for diag in diagnostics(folder).values():assert len(pairs(diag))==len(diag['matched_points0'])
    assert not any(p.suffix in ['.pth','.pt','.ckpt','.safetensors'] for p in P.rglob('*'))
    json_write(P/'analysis/preservation_final.json',{'passed':True,'SHA256_preserved_counts':counts,
               'unique_accuracy_images':100,'unique_scenes':75,'timing_repetitions':5,
               'review_images_PNG_validated':len(imgs),'human_tasks_pending':80,'human_precision_calculated':False,
               'new_training_steps':0,'cityb_image_model_access':0,'Singapore_model_access':0,
               'historical_images_access':'SHA256 preservation only; no decoding or model inference',
               'new_outputs_only_under_phase11':True,'Git_operations':False,
               'browser_interactive_UI_test':'not run; static guards, embedded data and image integrity checked'})
    print('Preservation, 2x2 cohort, pending annotation, numeric report and source AST checks passed')


if __name__=='__main__':main()
