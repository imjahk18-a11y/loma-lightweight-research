"""Read-only verification against existing seals; output must be a new path."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(2**20):h.update(b)
    return h.hexdigest()


def run(out):
    counts={}
    for manifest,key in [('PHASE6_ARTIFACT_SHA256.json','phase6_artifacts'),('phase7/ARTIFACT_SHA256.json','phase7_artifacts')]:
        entries=json.loads((ROOT/manifest).read_text())
        for name,digest in entries.items():assert sha(ROOT/name)==digest,name
        counts[key]=len(entries)
    freeze=json.loads((ROOT/'analysis/phase6_freeze.json').read_text())
    for name,digest in freeze['source_hashes'].items():assert sha(name)==digest,name
    counts['frozen_runtime_files']=len(freeze['source_hashes'])
    protected=json.loads((ROOT/'analysis/protected_project_before.json').read_text())
    project=Path(protected['root'])
    now={str(p.relative_to(project)):sha(p) for p in project.rglob('*') if p.is_file() and '.git' not in p.relative_to(project).parts and '__pycache__' not in p.parts}
    assert now==protected['sha256']
    counts['team_project_files']=len(now)
    paths=json.loads((ROOT/'configs/paths.json').read_text())
    data=Path(paths['dataset'])
    prov=json.loads((data/'export_provenance.json').read_text())
    for name,digest in prov['exported_image_sha256'].items():assert sha(data/name)==digest,name
    counts['existing_dataset_images']=len(prov['exported_image_sha256'])
    provenance=json.loads((ROOT/'runs/phase6_final_v1/A_full_fp32/r0/provenance.json').read_text())
    weights=dict(provenance['weights'])
    b128=json.loads((ROOT/'runs/phase6_final_v1/D_b128_fp32/r0/provenance.json').read_text())
    weights.update(b128['weights'])
    for entry in weights.values():assert sha(entry['path'])==entry['sha256'],entry['path']
    counts['official_weights']=len(weights)
    record={'passed':True,'verified_sha256_counts':counts,
            'phase8_GPU_inference_executed':False,'phase8_training_executed':False,
            'Git_operations_executed':False,'legacy_final_samples_used_for_tuning':False,
            'only_phase8_new_files_written':True,
            'note':'Execution scope flags document the performed work; hashes independently verify protected contents.'}
    with out.open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
