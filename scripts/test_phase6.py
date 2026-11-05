"""CPU regressions for repeated benchmark statistics, paired identities and sample coverage."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_phase6 import read,summarize
from source_compatibility import reference_ast,compatible_sources
from benchmark import ROOT,source_identity

def fixture(root):
    (root/'A_full_fp32').mkdir(parents=True)
    (root/'matrix.json').write_text(json.dumps({'conditions':[{'name':'A_full_fp32'}],'repetitions':2,'kmin':0,'kmax_exclusive':5}))
    (root/'completed.json').write_text(json.dumps({'complete':True}))
    for repeat in range(2):
        f=root/'A_full_fp32'/f'r{repeat}';f.mkdir()
        for name,data in {
          'completed.json':{'complete':True},
          'environment.json':{'torch':'test','torch_cuda':'test','numpy':'test','opencv':'test','tf32':False,'threads':4,'batch':1,'gpu':{'uuid':'synthetic'}},
          'provenance.json':{'source_hashes':{},'samples_sha256':'synthetic','weights':{},'model':'full','dtype':'fp32','fastpath':False},
          'model.json':{'model':'full','precision':'fp32','parameters':10,'checkpoint':{'bytes':40},'initialization_sec':1.,'pretrained_loaded':True,'strict_keys':{'missing_keys':[],'unexpected_keys':[]}}
        }.items():(f/name).write_text(json.dumps(data))
        pd.DataFrame({'k':range(5),'repetition':repeat,'condition':'A_full_fp32','status':'ok',
            'success_10m':[True,True,True,False,False],'position_error_m':[0.,1.,2.,11.,12.],
            'matched_sha256':[f'sha{i}' for i in range(5)],'n_inl':20,'n_match':30,
            'pred_x':0.,'pred_y':0.,'pred_theta':0.,'gt_x':0.,'gt_y':0.,'gt_theta':0.,
            'compute_e2e_ms':10.+repeat,'disk_e2e_ms':11.+repeat,'io_ms':1.,'outer_geometry_ms':1.,
            'gpu_peak_allocated_mib':100.,'gpu_peak_reserved_mib':120.}).to_csv(f/'samples.csv',index=False)

class StatisticsTests(unittest.TestCase):
    def test_timing_repeats_do_not_inflate_accuracy_n(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp)/'cohort';fixture(r);out=Path(tmp)/'analysis'
            summarize([r],out)
            d=pd.read_csv(out/'comparison.csv').iloc[0]
            self.assertEqual(d.n_unique_samples,5)
            self.assertEqual(d.timing_measurements,10)
            self.assertEqual(d.success_count,3)
            self.assertEqual(d.success_10m_pct,60.)
            self.assertEqual(d.compute_mean_ms,10.5)

    def test_duplicate_k_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp)/'cohort';fixture(r);p=r/'A_full_fp32/r1/samples.csv'
            d=pd.read_csv(p);d.loc[4,'k']=3;d.to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError,'Missing/duplicate'):read(r)

    def test_prediction_change_across_repeats_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp)/'cohort';fixture(r);p=r/'A_full_fp32/r1/samples.csv'
            d=pd.read_csv(p);d.loc[0,'matched_sha256']='changed';d.to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError,'inconsistent'):read(r)

    def test_nonfinite_latency_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp)/'cohort';fixture(r);p=r/'A_full_fp32/r1/samples.csv'
            d=pd.read_csv(p);d.loc[0,'compute_e2e_ms']=np.inf;d.to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError,'Invalid measurement'):read(r)

    def test_random_initialization_cannot_be_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp)/'cohort';fixture(r);p=r/'A_full_fp32/r1/model.json'
            d=json.loads(p.read_text());d['pretrained_loaded']=False;p.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,'Unverified pretrained'):read(r)

class SourceIsolationTests(unittest.TestCase):
    def test_documented_revision_preserves_reference_ast(self):
        old=(ROOT/'analysis/benchmark_before_fastpath_fix.py.txt').read_text()
        new=(ROOT/'scripts/benchmark.py').read_text()
        self.assertEqual(reference_ast(old),reference_ast(new))

    def test_reference_seed_change_is_not_hidden(self):
        new=(ROOT/'scripts/benchmark.py').read_text()
        changed=new.replace('cv2.setRNGSeed(cv_seed)','cv2.setRNGSeed(0)')
        self.assertNotEqual(reference_ast(new),reference_ast(changed))

    def test_only_documented_runtime_hash_difference_is_allowed(self):
        old=json.loads((ROOT/'runs/phase6_development_v1/matrix.json').read_text())['source_hashes']
        new=source_identity()
        self.assertTrue(compatible_sources(old,new))
        modified=dict(new);modified['unexpected_model_source.py']='not-allowed'
        self.assertFalse(compatible_sources(old,modified))

if __name__=='__main__':unittest.main(verbosity=2)
