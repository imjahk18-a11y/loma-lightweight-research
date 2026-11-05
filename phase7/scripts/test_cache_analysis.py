"""CPU-only mock records exercise cache report guards; no synthetic result is retained."""
import json
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from analyze_cache import load,parity
ROOT=Path(__file__).resolve().parents[2]

def fixture(root):
    root.mkdir()
    conditions=[{'dtype':d,'mode':m} for d in ['bf16','fp16'] for m in ['uncached','cold','online']]
    (root/'matrix.json').write_text(json.dumps({'stage':'smoke','n':5,'repetitions':1,'conditions':conditions}))
    (root/'completed.json').write_text(json.dumps({'complete':True,'failed_conditions':[]}))
    keys=pd.read_csv(ROOT/'phase7/analysis/map_identity_manifest.csv').iloc[:5].map_pixel_sha256
    for c in conditions:
        folder=root/f"{c['dtype']}_{c['mode']}"/'r0';folder.mkdir(parents=True)
        name='B_full_bf16' if c['dtype']=='bf16' else 'C_full_fp16'
        original=pd.read_csv(ROOT/'runs/phase6_development_v1'/name/'r0/samples.csv').iloc[:5].copy()
        original['mode']=c['mode'];original['cache_hit']=False;original['map_pixel_sha256']=keys.to_numpy()
        original.to_csv(folder/'samples.csv',index=False)
        for name,value in {
            'completed.json':{'complete':True,'cache_empty_after_warmup':True,'storage':{}},
            'cache_unit.json':{'first_miss':True,'second_hit':True,'predictions_identical':True},
            'model.json':{'pretrained_loaded':True,'strict_keys':{'missing_keys':[],'unexpected_keys':[]}},
            'provenance.json':{'cache_policy':{},'cache_context':{},'reference_runtime_hashes':{},'extension_sources':{},'final_frozen_file_sha256':'synthetic metadata only','GT_pose_or_heading_used_by_inference':False,'future_map_features_prefilled':False}
        }.items():(folder/name).write_text(json.dumps(value))

class AnalysisGuards(unittest.TestCase):
    def test_equal_predictions_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cohort';fixture(p);_,records=load(p)
            self.assertTrue(parity(records)['all_pairs_identical'])

    def test_future_prefilled_hit_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cohort';fixture(p);f=p/'fp16_online/r0/samples.csv'
            d=pd.read_csv(f);d.loc[0,'cache_hit']=True;d.to_csv(f,index=False)
            with self.assertRaisesRegex(ValueError,'not causal'):load(p)

    def test_changed_position_fails_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cohort';fixture(p);f=p/'bf16_online/r0/samples.csv'
            d=pd.read_csv(f);d.loc[0,'pred_x']+=.1;d.to_csv(f,index=False)
            _,records=load(p);self.assertFalse(parity(records)['all_pairs_identical'])

    def test_warmup_prefill_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cohort';fixture(p);f=p/'fp16_online/r0/completed.json'
            d=json.loads(f.read_text());d['cache_empty_after_warmup']=False;f.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,'Warmup leaked'):load(p)

if __name__=='__main__':unittest.main(verbosity=2)
