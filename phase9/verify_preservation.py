"""Read-only protected-content verification; writes only a NEW Phase9 audit."""
import argparse
import json
from pathlib import Path
from common import ROOT,PATHS,sha,json_write


def run(out):
    counts={}
    for phase,path in [('phase6','PHASE6_ARTIFACT_SHA256.json'),('phase7','phase7/ARTIFACT_SHA256.json'),('phase8','phase8/ARTIFACT_SHA256.json')]:
        entries=json.loads((ROOT/path).read_text())
        base=ROOT/'phase8' if phase=='phase8' else ROOT
        for name,digest in entries.items():
            if sha(base/name)!=digest:raise ValueError(f'Protected{phase} artifact changed:{name}')
        counts[phase]=len(entries)
    freeze=json.loads((ROOT/'analysis/phase6_freeze.json').read_text())
    for name,digest in freeze['source_hashes'].items():
        if sha(name)!=digest:raise ValueError('Original runtime source changed')
    counts['frozen_runtime']=len(freeze['source_hashes'])
    protected=json.loads((ROOT/'analysis/protected_project_before.json').read_text());project=Path(protected['root'])
    now={str(p.relative_to(project)):sha(p) for p in project.rglob('*') if p.is_file() and '.git' not in p.relative_to(project).parts and '__pycache__' not in p.parts}
    if now!=protected['sha256']:raise ValueError('Reference team project changed')
    counts['team_project']=len(now)
    data=Path(PATHS['dataset']);provenance=json.loads((data/'export_provenance.json').read_text())
    for name,digest in provenance['exported_image_sha256'].items():
        if sha(data/name)!=digest:raise ValueError('Original image changed')
    counts['original_reconstructed_images']=len(provenance['exported_image_sha256'])
    weights={}
    for condition in ['A_full_fp32','D_b128_fp32']:
        weights.update(json.loads((ROOT/'runs/phase6_final_v1'/condition/'r0/provenance.json').read_text())['weights'])
    for entry in weights.values():
        if sha(entry['path'])!=entry['sha256']:raise ValueError('Official weight changed')
    counts['official_weights']=len(weights)
    seal=json.loads((ROOT/'phase9/data_v2/seal.json').read_text())
    for name,digest in seal['manifest_hashes'].items():
        if sha(ROOT/'phase9/data_v2'/name)!=digest:raise ValueError('New manifest changed')
    counts['new_data_manifests']=len(seal['manifest_hashes'])
    gradient=json.loads((ROOT/'phase9/gradient_validation_final/gradient_cpu.json').read_text())
    if not gradient['passed'] or gradient['optimizer_steps']!=0:raise ValueError('Gradient check missing/updated model')
    json_write(out,{'passed':True,'SHA256_verified_counts':counts,'only_new_phase9_outputs_written':True,
                    'GPU_inference_this_phase':False,'real_image_model_inference_this_phase':False,
                    'CPU_synthetic_feature_backward_wiring_check':True,'optimizer_steps':0,
                    'training_experiment_executed':False,'Git_commands_commits_pushes_PRs':False,
                    'near_duplicate_pixel_and_flight_route_independence_certified':False,
                    'Singapore_independent_new_test_available':False,
                    'new_source_group_test_candidate':'cityb; locked; no performance evaluation',
                    'ZIP_scope':'metadata hash/size validated; archive read-only, full ZIP SHA256 not recomputed'})
    print('Phase6/7/8, runtime, reference project, images, weights and new manifests preserved')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
