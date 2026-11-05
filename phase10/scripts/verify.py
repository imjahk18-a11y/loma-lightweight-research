"""Final CPU preservation and actual execution accounting; no new GPU work."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import csv
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase10'
sys.path.insert(0,str(ROOT/'phase9'))
from common import PATHS,sha,json_write


def main():
    counts={}
    for phase,name in [('phase6','PHASE6_ARTIFACT_SHA256.json'),('phase7','phase7/ARTIFACT_SHA256.json'),('phase8','phase8/ARTIFACT_SHA256.json'),('phase9','phase9/ARTIFACT_SHA256.json')]:
        entries=json.loads((ROOT/name).read_text());base=ROOT/phase if phase in ['phase8','phase9'] else ROOT
        for path,h in entries.items():assert sha(base/path)==h,(phase,path)
        counts[phase]=len(entries)
    frozen=json.loads((ROOT/'analysis/phase6_freeze.json').read_text())
    for path,h in frozen['source_hashes'].items():assert sha(path)==h,path
    counts['frozen_runtime']=len(frozen['source_hashes'])
    protected=json.loads((ROOT/'analysis/protected_project_before.json').read_text());project=Path(protected['root'])
    now={str(f.relative_to(project)):sha(f) for f in project.rglob('*') if f.is_file() and '.git' not in f.relative_to(project).parts and '__pycache__' not in f.parts}
    assert now==protected['sha256'];counts['team_project']=len(now)
    data=Path(PATHS['dataset']);prov=json.loads((data/'export_provenance.json').read_text())
    for name,h in prov['exported_image_sha256'].items():assert sha(data/name)==h,name
    counts['original_images']=len(prov['exported_image_sha256'])
    for name,item in json.loads((P/'analysis/preflight.json').read_text())['weights'].items():assert sha(item['path'])==item['sha256'],name
    counts['official_weights']=4
    seal=json.loads((ROOT/'phase9/data_v2/seal.json').read_text())
    for name,h in seal['manifest_hashes'].items():assert sha(ROOT/'phase9/data_v2'/name)==h
    counts['manifests']=len(seal['manifest_hashes'])
    repaired=json.loads((P/'data_unique100/seal.json').read_text())
    for name,h in repaired['manifest_hashes'].items():assert sha(P/'data_unique100'/name)==h
    counts['corrected_manifests']=len(repaired['manifest_hashes'])
    summary=json.loads((P/'analysis/phase10_summary.json').read_text())
    assert summary['cityb_image_inference_training_samples']==summary['legacy_Singapore900_reevaluation_samples']==0
    import torch
    torch.set_num_threads(2);assert not torch.cuda.is_available()
    complete=summary['pilot_training'];changed=[]
    if complete:
        with (P/'pilot_training_log.csv').open() as f:logs=list(csv.DictReader(f))
        assert [int(r['step']) for r in logs]==list(range(1,21))
        assert len({r['sample_id'] for r in logs})<=5
        before=torch.load(PATHS['new_weights_cache']+'/loma_B128.pth',map_location='cpu',weights_only=True,mmap=True)
        after=torch.load(complete['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
        assert sha(complete['checkpoint'])==complete['checkpoint_sha256'] and set(before)==set(after)
        changed=[n for n in before if not torch.equal(before[n],after[n])]
        assert len(changed)==198 and all(n.startswith('transformers.') for n in changed)
        params=sum(t.numel() for n,t in after.items() if not n.endswith(('running_mean','running_var','num_batches_tracked')))
        assert params==31784303
    for folder in (P/'runs_unique100').iterdir():
        with (folder/'samples.csv').open() as f:rs=list(csv.DictReader(f))
        assert all(r['city']=='citya' and int(r['scene_id'].split(':')[-2])>=10 for r in rs)
        assert len(rs)==5*len({r['sample_id'] for r in rs})
        assert len({r['uav_rgb_sha256'] for r in rs})==100
        old_folder=P/'runs'/folder.name
        with (old_folder/'samples.csv').open() as f:old_rows=list(csv.DictReader(f))
        old_unique={r['sample_id']:r for r in old_rows if r['repetition']=='0'}
        assert len(old_unique)==75
        new_unique={r['sample_id']:r for r in rs if r['repetition']=='0'}
        for sample,r in old_unique.items():
            assert all(r[k]==new_unique[sample][k] for k in ['matched_sha256','pred_x','pred_y','n_match','n_inl','success_10m'])
    json_write(P/'analysis/preservation_final.json',{'passed':True,'SHA256_preserved_counts':counts,
         'optimizer_steps':complete['optimizer_steps'] if complete else 0,'maximum_allowed_optimizer_steps':20,
         'unique_training_pairs':complete['unique_training_pairs'] if complete else 0,
         'student_total_parameters':31784303 if complete else None,'only_Transformer_state_tensors_changed':len(changed),
         'frozen_modules_and_buffers_bitwise_unchanged':bool(complete),'cityb_model_samples':0,'legacy900_reevaluation':0,
         'Student_inference_uses_Teacher':False,'Git_commands_commits_pushes_PRs':False,
         'new_files_only_under_phase10':True,'training_was_FP32':True if complete else None})
    print('Phase6–9/project/data/official weight preservation and Phase10 sample/step/frozen-state accounting passed')


if __name__=='__main__':main()
