"""Read-only preserved phase/weight checks; no test image loading and no model training."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase11'
sys.path.insert(0,str(ROOT/'phase9'))
from common import PATHS,sha,json_write


def main():
    counts={}
    for phase,name in [('phase6','PHASE6_ARTIFACT_SHA256.json'),('phase7','phase7/ARTIFACT_SHA256.json'),('phase8','phase8/ARTIFACT_SHA256.json'),('phase9','phase9/ARTIFACT_SHA256.json'),('phase10','phase10/ARTIFACT_SHA256.json')]:
        d=json.loads((ROOT/name).read_text());base=ROOT/phase if phase in ['phase8','phase9','phase10'] else ROOT
        for name,h in d.items():assert sha(base/name)==h,(phase,name)
        counts[phase]=len(d)
    freeze=json.loads((ROOT/'analysis/phase6_freeze.json').read_text())
    for name,h in freeze['source_hashes'].items():assert sha(name)==h,name
    pre=json.loads((ROOT/'phase10/analysis/preflight.json').read_text())
    for item in pre['weights'].values():assert sha(item['path'])==item['sha256']
    trained=json.loads((ROOT/'phase10/training/completed.json').read_text())
    assert sha(trained['checkpoint'])==trained['checkpoint_sha256']
    import csv
    with (ROOT/'phase10/data_unique100/dev_100.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==len({r['sample_id'] for r in rows})==100
    assert len({r['scene_id'] for r in rows})==75
    assert all(r['city']=='citya' and int(r['grid_x'])>=10 for r in rows)
    contexts={}
    for name in ['dev_b128','dev_t015','dev_pilot_student']:
        folder=ROOT/'phase10/runs_unique100'/name
        protocol=json.loads((folder/'protocol.json').read_text());model=json.loads((folder/'model.json').read_text())
        assert protocol['dtype']=='fp32' and protocol['keypoints']==2048 and protocol['angles']==[0]
        assert protocol['scale']==1. and protocol['MAGSAC_original_px']==3.
        assert protocol['manifest_sha256']==sha(ROOT/'phase10/data_unique100/dev_100.csv')
        contexts[name]={'manifest_sha256':protocol['manifest_sha256'],'threshold':protocol['threshold'],
                        'active_checkpoint':model.get('active_checkpoint_sha256',model['checkpoint']['sha256'])}
    json_write(P/'analysis/preflight.json',{'passed':True,'preserved_phase_artifacts':counts,'original_weights_verified':4,
              'pilot_readonly_sha256':trained['checkpoint_sha256'],'source_files':len(freeze['source_hashes']),
              'reuse_contexts':contexts,'unique_images':100,'unique_scenes':75,'human_labels_available':False,
              'new_training_optimizer_steps':0,'Git_operations':False})
    print('Phase6–10 hashes, original+pilot weights, corrected100 and reused settings verified')


if __name__=='__main__':main()
