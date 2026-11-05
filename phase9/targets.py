"""Draft Teacher confidence + geometric consistency filter. No GT inputs."""
from dataclasses import dataclass,asdict
import numpy as np
import torch
from diagnostics import distribution,homography,project


@dataclass(frozen=True)
class TargetPolicy:
    confidence:float=.1
    ransac_px:float=3.
    minimum_inliers:int=8
    minimum_inlier_ratio:float=.2
    minimum_hull_fraction:float=.02
    reverse_residual_px:float=3.
    seed:int=20261103


def teacher_targets(similarity,keypoints0_px,keypoints1_px,policy=TargetPolicy()):
    """Inputs are logits and SAME ORDER original-pixel points, batch1. CPU geometry.

    Rejected/unselected points remain unknown; no dustbin labels are fabricated.
    RANSAC self-consistency is a noise filter, not independent proof of correctness.
    """
    import cv2
    sim=similarity.detach().float()
    if sim.ndim!=3 or sim.shape[0]!=1 or not torch.isfinite(sim).all():raise ValueError('Invalid teacher logits')
    if (not np.isfinite([policy.confidence,policy.ransac_px,policy.minimum_inlier_ratio,policy.minimum_hull_fraction,policy.reverse_residual_px]).all()
        or not 0<=policy.confidence<=1 or policy.ransac_px<=0 or policy.minimum_inliers<4
        or not 0<=policy.minimum_inlier_ratio<=1 or not 0<=policy.minimum_hull_fraction<=1 or policy.reverse_residual_px<=0):
        raise ValueError('Invalid target policy')
    p0=np.asarray(keypoints0_px,np.float32);p1=np.asarray(keypoints1_px,np.float32)
    n,m=sim.shape[1:]
    if p0.shape!=(n,2) or p1.shape!=(m,2) or not np.isfinite(p0).all() or not np.isfinite(p1).all():raise ValueError('Keypoint order/size or finite mismatch')
    scores=sim.softmax(-1)*sim.softmax(-2)
    value,j=scores[0].max(-1);i_back=scores[0].argmax(-2)
    mutual=torch.arange(n,device=sim.device)==i_back[j]
    selected=(mutual&(value>policy.confidence)).cpu().numpy()
    idx=np.flatnonzero(selected);js=j.cpu().numpy()[idx]
    # Apply same original-image bounds as inference before geometry.
    valid=((p0[idx]>=0)&(p0[idx]<[256,256])).all(1)&((p1[js]>=0)&(p1[js]<[512,512])).all(1)
    idx,js=idx[valid],js[valid]
    H=None;mask=np.zeros(len(idx),bool)
    if len(idx)>=4:
        cv2.setRNGSeed(policy.seed)
        H,raw=cv2.findHomography(p0[idx],p1[js],cv2.USAC_MAGSAC,policy.ransac_px,maxIters=2000,confidence=.995)
        if raw is not None:mask=raw[:,0].astype(bool)
    diag=homography(H,p0[idx],p1[js],mask)
    if diag['H_full_rank'] and mask.any():
        try:
            residual=np.linalg.norm(project(np.linalg.inv(H),p1[js])-p0[idx],axis=1)
            mask&=residual<=policy.reverse_residual_px
        except (ValueError,np.linalg.LinAlgError):mask[:]=False
    accepted_i,accepted_j=idx[mask],js[mask]
    cover0=distribution(p0[accepted_i],(256,256));cover1=distribution(p1[accepted_j],(512,512))
    passed=(diag['H_full_rank'] and len(accepted_i)>=policy.minimum_inliers and
            len(accepted_i)/max(len(idx),1)>=policy.minimum_inlier_ratio and
            min(cover0['hull_area_fraction'],cover1['hull_area_fraction'])>=policy.minimum_hull_fraction)
    rw=torch.zeros((1,n),device=sim.device);cw=torch.zeros((1,m),device=sim.device)
    if passed:
        ai=torch.as_tensor(accepted_i,device=sim.device);aj=torch.as_tensor(accepted_j,device=sim.device)
        rw[0,ai]=value[ai];cw[0,aj]=value[ai]
        positives=torch.stack([ai,aj],dim=-1)
    else:positives=torch.empty((0,2),device=sim.device,dtype=torch.long)
    return {'row_weights':rw,'col_weights':cw,'positive_pairs':positives,
            'unmatched0':torch.full((1,n),-1,device=sim.device,dtype=torch.int8),
            'unmatched1':torch.full((1,m),-1,device=sim.device,dtype=torch.int8),
            'audit':{'policy':asdict(policy),'accepted_pair':bool(passed),'mutual_confident_count':len(idx),
                     'symmetric_inlier_count':len(accepted_i),'trusted_pseudo_positive_count':len(positives),
                     'unmatched_meaning':'-1 unknown/ignored; no exact unmatched GT',
                     'H':H.tolist() if H is not None and np.isfinite(H).all() else None,
                     'geometry_is_self_consistency_not_GT':True,'H_diagnostic':diag,
                     'inlier_distribution0':cover0,'inlier_distribution1':cover1}}


def training_center_label_gate(target,gt_x_norm,gt_y_norm,maximum_error_m=10.):
    """OFFLINE TRAIN-target quality gate, after Teacher inference. Never call in infer().

    Uses available center labels; does not manufacture exact pixel correspondence GT.
    Raw center error has no clip or center fallback. Unknown pixel matches stay unknown.
    """
    if not np.isfinite([gt_x_norm,gt_y_norm,maximum_error_m]).all() or maximum_error_m<=0:
        raise ValueError('Invalid offline center gate')
    H=target['audit']['H'];error=None
    if H is not None:
        try:
            center=project(np.asarray(H,float),[[128.,128.]])[0]
            truth=np.array([256.+128.*gt_x_norm,256.+128.*gt_y_norm])
            error=float(np.linalg.norm(center-truth)*.25)
            if not np.isfinite(error):error=None
        except ValueError:pass
    passed=error is not None and error<maximum_error_m
    target['audit']['offline_train_center_label_gate']={'raw_error_m':error,'maximum_error_m':maximum_error_m,
              'passed':bool(passed),'labels_used_after_inference_only':True,'not_exact_pixel_GT':True}
    if not passed:
        target['row_weights'].zero_();target['col_weights'].zero_()
        target['positive_pairs']=target['positive_pairs'][:0]
        target['audit']['accepted_pair']=False;target['audit']['trusted_pseudo_positive_count']=0
    return target
