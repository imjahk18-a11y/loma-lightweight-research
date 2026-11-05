"""Verify a separate fastpath cohort preserves every development prediction."""
import argparse
import numpy as np
from analyze_phase6 import read
from benchmark import dump

def main():
    from pathlib import Path
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference',type=Path,required=True)
    ap.add_argument('--optimized',type=Path,required=True)
    ap.add_argument('--reference-condition',default='A_full_fp32')
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    _,refs,failed1=read(a.reference);_,opts,failed2=read(a.optimized)
    if failed1 or failed2:raise ValueError('A condition failed')
    ref=refs[a.reference_condition];opt=opts['F_fastpath']
    b,c=ref['accuracy'],opt['accuracy']
    if not b.index.equals(c.index):raise ValueError('Different samples')
    points=b.matched_sha256.equals(c.matched_sha256)
    inliers=b.n_inl.equals(c.n_inl)
    pose=bool(np.allclose(b[['pred_x','pred_y','pred_theta']],c[['pred_x','pred_y','pred_theta']],atol=1e-9,rtol=0,equal_nan=True))
    success=b.success_10m.equals(c.success_10m)
    errors=bool(np.allclose(b.position_error_m,c.position_error_m,atol=1e-9,rtol=0))
    result={'reference_condition':a.reference_condition,'optimized_condition':'F_fastpath','n_pairs':len(b),
       'matched_points_hash_identical':points,'inlier_count_identical':inliers,'pose_identical_atol_1e9':pose,
       'success_identical':success,'error_identical_atol_1e9':errors,
       'all_development_pairs_identical':bool(points and inliers and pose and success and errors),
       'reference_repeat_predictions_identical':ref['repeat_prediction_identical'],
       'optimized_repeat_predictions_identical':opt['repeat_prediction_identical'],
       'scope':'same model and precision; matched points only CPU transfer and one common outer MAGSAC; no GT input'}
    dump(a.out,result)
    if not result['all_development_pairs_identical']:raise ValueError('Optimization changed prediction')
    print(result)

if __name__=='__main__':main()
