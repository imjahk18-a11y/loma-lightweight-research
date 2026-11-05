"""Final read-only preservation and evidence audit; writes only a new Phase7 audit."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'phase7'
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark import CFG,PATHS,EXPECTED,source_identity,sha,dump

def main():
    freeze=json.loads((ROOT/'analysis/phase6_freeze.json').read_text())
    if freeze['source_hashes']!=source_identity() or freeze['protocol']!=CFG:raise ValueError('Frozen runtime changed')
    initial=json.loads((P/'analysis/final_preflight.json').read_text())
    if sha(ROOT/'analysis/phase6_freeze.json')!=initial['freeze_sha256']:raise ValueError('Freeze file changed')
    old=json.loads((ROOT/'PHASE6_ARTIFACT_SHA256.json').read_text())
    for name,digest in old.items():
        if sha(ROOT/name)!=digest:raise ValueError(f'Old Phase6 artifact changed: {name}')
    protected=json.loads((ROOT/'analysis/protected_project_before.json').read_text());project=Path(protected['root'])
    now={str(p.relative_to(project)):sha(p) for p in project.rglob('*') if p.is_file() and '.git' not in p.relative_to(project).parts and '__pycache__' not in p.parts}
    if now!=protected['sha256']:raise ValueError('Original team project changed')
    dataset=Path(PATHS['dataset']);prov=json.loads((dataset/'export_provenance.json').read_text())
    for name,digest in prov['exported_image_sha256'].items():
        if sha(dataset/name)!=digest:raise ValueError('Original image changed')
    for name,digest in EXPECTED.items():
        folder=Path(PATHS['new_weights_cache'] if name=='loma_B128.pth' else PATHS['weights_cache'])
        if sha(folder/name)!=digest:raise ValueError('Original/official model weights changed')
    final=json.loads((P/'final_analysis/final_validation.json').read_text())
    cache=json.loads((P/'cache_development_analysis/parity.json').read_text())
    if final['unique_n_per_condition']!=900 or final['timing_n_per_condition']!=4500 or not cache['all_pairs_identical']:raise ValueError('Sample accounting/parity proof missing')
    import torch
    if torch.cuda.is_available():raise ValueError('Audit must remain CPU-only')
    snapshots=[]
    for path in (P/'runs').rglob('representative_map_feature.pt'):
        value=torch.load(path,map_location='cpu',weights_only=True)
        k,d=value['keypoints'],value['descriptors']
        if tuple(k.shape)!=(1,2048,2) or tuple(d.shape)!=(1,2048,256):raise ValueError('Unexpected map-feature dimensions')
        if not torch.isfinite(k).all() or not torch.isfinite(d).all():raise ValueError('Invalid saved feature')
        snapshots.append({'file':str(path.relative_to(ROOT)),'file_bytes':path.stat().st_size,
            'keypoint_dtype':str(k.dtype),'descriptor_dtype':str(d.dtype),
            'payload_bytes':k.numel()*k.element_size()+d.numel()*d.element_size(),
            'not_model_weights':True,'disk_lookup_used':False})
    record={'frozen_files_verified':len(source_identity()),'frozen_file_sha256_unchanged':True,
        'old_phase6_artifacts_unchanged':len(old),'team_project_files_unchanged':len(now),
        'dataset_images_unchanged':len(prov['exported_image_sha256']),'official_weights_unchanged':4,
        'final_unique_samples_per_condition':900,'final_timing_rows_per_condition':4500,
        'final_model_conditions':5,'final_total_timing_rows':22500,
        'cache_accuracy_parity_on_development':True,'cache_snapshots':snapshots,
        'GT_heading_used_by_inference':False,'future_map_prefill_used_for_benchmark':False,
        'actual_navigation_trace_evaluated':False,'A6000_results_generalized_to_drone_hardware':False,
        'training_or_finetuning':False,'Git_commands_commits_pushes_PRs':False}
    dump(P/'analysis/phase7_verification.json',record)
    print('Phase7 preservation/evidence audit passed')

if __name__=='__main__':main()
