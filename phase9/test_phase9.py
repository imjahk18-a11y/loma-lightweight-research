"""CPU guard tests. No optimizer and no performance experiment."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import inspect
import contextlib
import csv
import io
import json
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from adapter import extract_shared,ordinary
from losses import score_distillation
from targets import teacher_targets,TargetPolicy,training_center_label_gate
from run_settings import CONDITIONS,parse
from dataset import Dataset
from common import role_for


class Guards(unittest.TestCase):
    def assert_parse_error(self,args):
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parse(args)
    def test_one_variable_conditions(self):
        base=CONDITIONS['baseline']
        for name,values in CONDITIONS.items():
            self.assertEqual(sum(a!=b for a,b in zip(base,values)),int(name!='baseline'))

    def test_default_plan_no_execution(self):
        a=parse(['--manifest','not_opened.csv'])
        self.assertFalse(a.execute_smoke or a.execute_development)

    def test_dtype_or_full_reference_does_not_silently_select_settings(self):
        self.assert_parse_error(['--manifest','x','--model','full','--condition','keypoints_high'])

    def test_custom_one_variable_only(self):
        a=parse(['--manifest','x','--condition','custom','--filter-threshold','.15'])
        self.assertEqual((a.keypoints,a.threshold),(2048,.15))
        self.assert_parse_error(['--manifest','x','--condition','custom','--filter-threshold','.15','--num-keypoints','1024'])

    def test_nonfinite_threshold_refused(self):
        self.assert_parse_error(['--manifest','x','--condition','custom','--filter-threshold','nan'])

    def test_space_and_historical_role_boundaries(self):
        self.assertEqual(role_for('citya',7),'train')
        self.assertEqual(role_for('citya',8),'spatial_buffer')
        self.assertEqual(role_for('citya',9),'spatial_buffer')
        self.assertEqual(role_for('citya',10),'development')
        self.assertEqual(role_for('cityb',0),'test_locked')
        self.assertEqual(role_for('cityd',0),'historical_quarantine')

    def test_kl_identical_is_zero(self):
        x=torch.randn(1,4,5,requires_grad=True)
        r=score_distillation(x,x.detach(),torch.ones(1,4),torch.ones(1,5),torch.empty(0,2,dtype=torch.long),positive_weight=0)
        self.assertAlmostEqual(float(r['loss'].detach()),0.,places=5)

    def test_teacher_never_has_gradient(self):
        s=torch.randn(1,4,5,requires_grad=True);t=torch.randn(1,4,5,requires_grad=True)
        r=score_distillation(s,t,torch.ones(1,4),torch.ones(1,5),torch.empty(0,2,dtype=torch.long))
        r['loss'].backward();self.assertIsNone(t.grad);self.assertTrue(torch.isfinite(s.grad).all())

    def test_no_trust_no_loss_or_gradient(self):
        s=torch.randn(1,3,4,requires_grad=True)
        r=score_distillation(s,torch.randn_like(s),torch.zeros(1,3),torch.zeros(1,4),torch.empty(0,2,dtype=torch.long))
        r['loss'].backward();self.assertTrue(r['skip_batch']);self.assertEqual(float(s.grad.abs().sum()),0.)

    def test_positive_requires_mask(self):
        with self.assertRaises(ValueError):score_distillation(torch.zeros(1,2,2),torch.zeros(1,2,2),torch.zeros(1,2),torch.zeros(1,2),torch.tensor([[0,0]]))

    def test_logit_guard(self):
        s=torch.full((1,2,2),float('nan'))
        with self.assertRaises(FloatingPointError):score_distillation(s,torch.zeros_like(s),torch.ones(1,2),torch.ones(1,2),torch.empty(0,2,dtype=torch.long))

    def test_unknown_is_not_unmatched(self):
        target=teacher_targets(torch.zeros(1,4,4),np.zeros((4,2)),np.zeros((4,2)))
        self.assertFalse(target['audit']['accepted_pair']);self.assertTrue((target['unmatched0']==-1).all())
        self.assertEqual(float(target['row_weights'].sum()),0.)

    def test_geometric_targets(self):
        points=np.array([(x,y) for x in [32,96,160,224] for y in [32,96,160,224]],np.float32)
        logits=torch.eye(16)[None]*24-12
        result=teacher_targets(logits,points,points+120)
        self.assertTrue(result['audit']['accepted_pair']);self.assertEqual(len(result['positive_pairs']),16)
        self.assertTrue((result['unmatched1']==-1).all())

    def test_coherent_but_wrong_teacher_rejected_by_offline_training_label(self):
        points=np.array([(x,y) for x in [32,96,160,224] for y in [32,96,160,224]],np.float32)
        logits=torch.eye(16)[None]*24-12
        result=teacher_targets(logits,points,points+120)
        self.assertTrue(result['audit']['accepted_pair'])
        result=training_center_label_gate(result,1.,1.)
        self.assertFalse(result['audit']['accepted_pair']);self.assertEqual(len(result['positive_pairs']),0)
        self.assertEqual(float(result['row_weights'].sum()),0.)

    def test_inference_clone_is_ordinary(self):
        with torch.inference_mode():t=torch.ones(3)
        self.assertTrue(t.is_inference());self.assertFalse(ordinary(t).is_inference())

    def test_shared_keypoint_order_stub(self):
        class Detector:
            def __init__(self):self.calls=0
            def detect(self,batch,num_keypoints):
                self.calls+=1;return {'keypoints':torch.arange(num_keypoints*2).reshape(1,num_keypoints,2).float()}
        class Descriptor:
            def __init__(self,dim):self.dim=dim;self.seen=[]
            def describe_keypoints(self,image,k):
                self.seen.append(k.clone());return {'descriptions':k[...,:1].repeat(1,1,self.dim)}
        class Model:
            def __init__(self,dim):self._detector=Detector();self._descriptor=Descriptor(dim)
            def eval(self):return self
        teacher,student=Model(256),Model(128)
        f=extract_shared(teacher,student,torch.zeros(1,3,16,16),torch.zeros(1,3,16,16),5)
        self.assertEqual(teacher._detector.calls,2);self.assertEqual(student._detector.calls,0)
        for t,s in zip(teacher._descriptor.seen,student._descriptor.seen):torch.testing.assert_close(t,s)
        self.assertEqual(f.teacher0.shape,(1,5,256));self.assertEqual(f.student0.shape,(1,5,128))

    def test_infer_has_no_ground_truth_arguments(self):
        from backend import DiagnosticBackend
        self.assertEqual(list(inspect.signature(DiagnosticBackend.infer).parameters),['self','uav_rgb','block_rgb','cv_seed'])

    def test_bootstrap_constant_paired_delta(self):
        from analyze_settings import paired_bootstrap
        individual,cluster=paired_bootstrap([1.,1.,1.,1.],['a','a','b','b'],nboot=100)
        self.assertEqual(individual,[1.,1.]);self.assertEqual(cluster,[1.,1.])

    def test_spatial_null_has_unit_pvalue(self):
        from analyze_settings import spatial_sensitivity
        ci,p,n=spatial_sensitivity([0.,0.,0.,0.],['cityb:grid:0:0','cityb:grid:1:0','cityb:grid:3:0','cityb:grid:4:0'],nboot=100)
        self.assertEqual(ci,[0.,0.]);self.assertEqual(p,1.);self.assertEqual(n,2)

    def test_analysis_counts_unique_samples_not_repeats(self):
        from analyze_settings import analyze
        with tempfile.TemporaryDirectory(prefix='phase9_synthetic_statistics_fixture_') as tmp:
            root=Path(tmp)
            for name in ['base','candidate']:
                folder=root/name;folder.mkdir();items=[]
                for i in range(2):
                    for r in range(5):
                        px=.5 if name=='base' and i==0 else .1
                        items.append({'sample_id':f'synthetic_fixture:{i}','row':str(i),'city':'citya',
                             'scene_id':f'citya:grid:{10+3*i}:0','role':'development','repetition':str(r),
                             'model':'full' if name=='base' else 'b128','dtype':'fp32','condition':'baseline',
                             'keypoints':'2048','filter_threshold':'.1','gt_x':'0','gt_y':'0',
                             'pred_x':str(px),'pred_y':'0','position_error_m':str(px*32),
                             'success_10m':str(px*32<10),'n_match':'10','n_inl':'8',
                             'matched_sha256':'synthetic_fixture','uav_rgb_sha256':'synthetic_fixture',
                             'block_rgb_sha256':'synthetic_fixture','angle':'0','scale':'1','magsac_threshold':'3',
                             'compute_e2e_ms':'1','disk_e2e_ms':'2','gpu_peak_allocated_mib':'0','gpu_peak_reserved_mib':'0'})
                with (folder/'samples.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
                (folder/'completed.json').write_text(json.dumps({'complete':True}))
            analyze(root/'base',[root/'candidate'],root/'synthetic_analysis')
            with (root/'synthetic_analysis/comparison.csv').open() as f:row=next(csv.DictReader(f))
            self.assertEqual(row['unique_n'],'2');self.assertEqual(row['timing_rows'],'10')


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
