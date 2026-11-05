"""CPU tests for analysis grouping and leakage guards, not model tests."""
import unittest
from analyze_existing import category, convert
from audit_data import near


class AnalysisGuards(unittest.TestCase):
    def test_partition(self):
        self.assertEqual({category(a,b) for a in [False,True] for b in [False,True]},
                         {'both_success','full_only','student_only','both_fail'})

    def test_geographic_neighbor_not_row_neighbor(self):
        self.assertTrue(near(('cityc',4,8),('cityc',5,9)))
        self.assertFalse(near(('citya',4,8),('cityc',4,8)))
        self.assertFalse(near(('cityc',4,8),('cityc',6,8)))

    def base(self):
        return {'k':'100','n_match':'0','n_inl':'0','position_error_m':'0',
                'pred_x':'nan','pred_y':'nan','pred_theta':'nan','gt_theta':'0',
                'success_10m':'True','status':'no_homography'}

    def test_center_fallback_success_is_not_pose_success(self):
        d=convert(self.base())
        self.assertTrue(d['success'])
        self.assertIsNone(d['inlier_ratio'])
        self.assertIsNone(d['heading_error_deg'])
        self.assertFalse(d['outside_1_1'])

    def test_inlier_guard(self):
        r=self.base(); r['n_inl']='1'
        with self.assertRaises(AssertionError): convert(r)

    def test_strict_ten_meter_boundary(self):
        r=self.base();r['position_error_m']='10'
        with self.assertRaises(AssertionError): convert(r)
        r['success_10m']='False'
        self.assertFalse(convert(r)['success'])

    def test_heading_wrapping(self):
        r=self.base();r['pred_theta']='179';r['gt_theta']='-179'
        self.assertEqual(convert(r)['heading_error_deg'],2)


if __name__=='__main__':unittest.main()
