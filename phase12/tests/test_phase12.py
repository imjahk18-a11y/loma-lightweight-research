"""Synthetic CPU fixtures only; never written as real human labels or target results."""
import sys
import unittest
from pathlib import Path
import math
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_reviews import validate_review,reconcile,metrics
from losses import masked_distillation


class HumanReviewTests(unittest.TestCase):
    def setUp(self):
        self.known={'synthetic':{'teacher_uav_x':20,'teacher_uav_y':20,'teacher_map_x':40,'teacher_map_y':40}}
    def r(self,who='r1',role='reviewer1',decision='correct'):
        return {'proposal_id':'synthetic','reviewer_id':who,'reviewer_role':role,'reviewed_at':'2026-11-04T12:00:00+09:00',
            'decision':decision,'visibility':'both_visible','repeat_ambiguity':'no','reason':'SYNTHETIC UNIT FIXTURE, not an actual annotation',
            'human_uav_x':20,'human_uav_y':20,'human_map_x':40 if decision=='correct' else 50,'human_map_y':40,'human_declaration':True}
    def valid(self,**kw):return validate_review(self.r(**kw),self.known)
    def test_no_human_no_precision(self):
        m=metrics([{'proposal_id':'synthetic','selection_inclusion_weight':1}],{})
        self.assertIsNone(m['precision']);self.assertIsNone(m['weighted_uncertain_rate'])
    def test_one_human_cannot_finalize(self):
        final,pending=reconcile([self.valid()]);self.assertFalse(final);self.assertEqual(len(pending),1)
    def test_two_human_consensus(self):
        final,_=reconcile([self.valid(),self.valid(who='r2',role='reviewer2')]);self.assertEqual(final['synthetic']['decision'],'correct')
    def test_uncertain_not_false_negative(self):
        a=self.valid(decision='uncertain');b=self.valid(who='r2',role='reviewer2',decision='uncertain')
        labels,_=reconcile([a,b]);m=metrics([{'proposal_id':'synthetic','selection_inclusion_weight':2}],labels)
        self.assertIsNone(m['precision']);self.assertEqual(m['weighted_uncertain_rate'],1)
    def test_conflict_needs_real_adjudication(self):
        a=self.valid();b=self.valid(who='r2',role='reviewer2',decision='incorrect')
        self.assertFalse(reconcile([a,b])[0])
        c=self.valid(who='r3',role='adjudicator',decision='incorrect')
        self.assertEqual(reconcile([a,b,c])[0]['synthetic']['decision'],'incorrect')
    def test_coordinate_conflict(self):
        a=self.r();b=self.r('r2','reviewer2');a['human_map_x']=38.5;b['human_map_x']=41.5
        self.assertFalse(reconcile([validate_review(a,self.known),validate_review(b,self.known)])[0])
    def test_self_declaration_required(self):
        a=self.r();a['human_declaration']=False
        with self.assertRaises(ValueError):validate_review(a,self.known)
    def test_predeclared_pixel_tolerance(self):
        a=self.r();a['human_map_x']=49
        with self.assertRaises(ValueError):validate_review(a,self.known)
    def test_same_reviewer_cannot_supply_two_roles(self):
        with self.assertRaises(ValueError):reconcile([self.valid(),self.valid(role='reviewer2')])
    def test_nonfinite_coordinate_rejected(self):
        a=self.r();a['human_map_x']=math.nan
        with self.assertRaises(ValueError):validate_review(a,self.known)
    def test_unknown_proposal_rejected(self):
        a=self.r();a['proposal_id']='other'
        with self.assertRaises(ValueError):validate_review(a,self.known)
    def test_weighted_precision_denominator(self):
        sample=[{'proposal_id':str(i),'selection_inclusion_weight':w} for i,w in enumerate([2,1,3])]
        labels={str(i):{'decision':d,'repeat_ambiguity':'no'} for i,d in enumerate(['correct','incorrect','uncertain'])}
        m=metrics(sample,labels);self.assertAlmostEqual(m['weighted_precision'],2/3);self.assertAlmostEqual(m['weighted_uncertain_rate'],.5)


class MaskedLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261112);self.s=torch.randn(1,3,4,requires_grad=True);self.t=torch.randn(1,3,4,requires_grad=True)
        self.pos=torch.zeros_like(self.s,dtype=torch.bool);self.neg=self.pos.clone();self.soft=self.pos.clone()
        self.pos[0,0,0]=True;self.neg[0,0,1]=True;self.neg[0,1,0]=True;self.soft[0,:2,:2]=True
    def run_loss(self,mode):return masked_distillation(self.s,self.t,self.pos,self.neg,self.soft,mode)
    def test_gradients_only_declared_cells(self):
        out=self.run_loss('nll_kl');out['loss'].backward()
        self.assertTrue(torch.isfinite(self.s.grad).all());self.assertIsNone(self.t.grad)
        self.assertTrue((self.s.grad[~(self.pos|self.neg|self.soft)]==0).all())
        self.assertFalse(out['skip_batch'])
    def test_no_support_skip_zero(self):
        empty=torch.zeros_like(self.pos);out=masked_distillation(self.s,self.t,empty,empty,empty,'nll_kl')
        self.assertTrue(out['skip_batch']);out['loss'].backward();self.assertEqual(float(self.s.grad.abs().sum()),0)
    def test_isolated_positive_no_invented_negatives(self):
        empty=torch.zeros_like(self.pos);out=masked_distillation(self.s,self.t,self.pos,empty,empty,'nll_only')
        self.assertTrue(out['skip_batch']);self.assertEqual(float(out['loss'].detach()),0)
    def test_nll_only_no_kl_unknown_gradients(self):
        self.run_loss('nll_only')['loss'].backward();self.assertEqual(float(self.s.grad[0,1,1]),0)
    def test_kl_only_ignores_nll_cells(self):
        out=self.run_loss('kl_only');self.assertAlmostEqual(float(out['loss'].detach()),float(out['kl'].detach()))
    def test_loss_sum_controlled(self):
        a=self.run_loss('nll_only');b=self.run_loss('kl_only');c=self.run_loss('nll_kl')
        self.assertTrue(torch.allclose(a['loss']+b['loss'],c['loss']))
    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):masked_distillation(self.s,self.t,self.pos,self.pos,self.soft,'nll_only')
    def test_nonfinite_logits_rejected(self):
        bad=self.t.detach().clone();bad[0,0,0]=float('nan')
        with self.assertRaises(FloatingPointError):masked_distillation(self.s,bad,self.pos,self.neg,self.soft,'kl_only')


if __name__=='__main__':unittest.main()
