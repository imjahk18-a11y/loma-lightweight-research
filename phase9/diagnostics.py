"""CPU geometry diagnostics. Diagnostics do not silently change pose acceptance."""
import numpy as np


def distribution(points,size):
    import cv2
    p=np.asarray(points,np.float32).reshape(-1,2);w,h=size
    if len(p)==0:return {'n':0,'occupied_4x4':0,'hull_area_fraction':0.,'duplicate_fraction':0.}
    finite=np.isfinite(p).all(1)
    if not finite.all():raise ValueError('Nonfinite points')
    cells=np.floor(p/np.array([w,h])*4).astype(int).clip(0,3)
    hull=cv2.contourArea(cv2.convexHull(p)) if len(p)>=3 else 0.
    return {'n':len(p),'occupied_4x4':len(np.unique(cells,axis=0)),
            'hull_area_fraction':float(hull/(w*h)),
            'duplicate_fraction':float(1-len(np.unique(p,axis=0))/len(p))}


def project(H,p):
    p=np.asarray(p,float).reshape(-1,2);q=np.c_[p,np.ones(len(p))]@H.T
    if (np.abs(q[:,2])<1e-12).any():raise ValueError('Projective denominator too small')
    return q[:,:2]/q[:,2:]


def homography(H,p0,p1,inliers):
    d={'H_exists':H is not None,'H_finite':False,'H_full_rank':False,'H_condition_number':None,
       'center_denominator':None,'forward_inlier_rmse_px':None,'reverse_inlier_rmse_px':None}
    if H is None:return d
    H=np.asarray(H,float);d['H_finite']=bool(np.isfinite(H).all())
    if not d['H_finite']:return d
    d['H_full_rank']=bool(np.linalg.matrix_rank(H)==3)
    if not d['H_full_rank']:return d
    d['H_condition_number']=float(np.linalg.cond(H))
    d['center_denominator']=float((H@np.array([128.,128.,1.]))[2])
    selected=np.asarray(inliers,bool)
    if selected.any():
        try:
            a,b=np.asarray(p0)[selected],np.asarray(p1)[selected]
            d['forward_inlier_rmse_px']=float(np.sqrt(np.square(project(H,a)-b).sum(1).mean()))
            d['reverse_inlier_rmse_px']=float(np.sqrt(np.square(project(np.linalg.inv(H),b)-a).sum(1).mean()))
        except (ValueError,np.linalg.LinAlgError):pass
    return d
