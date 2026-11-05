"""Future GPU inference backend. Uses pinned Phase6 loading/precision, no source edits."""
import sys
from dataclasses import replace
import numpy as np
from common import ROOT,PATHS
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark import Backend


class DiagnosticBackend(Backend):
    def __init__(self,args,torch,np):
        super().__init__(args,torch,np)
        self.wrapper.max_num_keypoints=args.keypoints
        self.model.cfg=replace(self.model.cfg,num_keypoints=args.keypoints,filter_threshold=args.threshold)
        self.metadata.update(keypoints=args.keypoints,filter_threshold=args.threshold,
                             geometry='same outer3px MAGSAC, internal MAGSAC retained for controlled comparison')

    def infer(self,uav_rgb,block_rgb,cv_seed):
        # No GT position or heading can enter inference.
        import cv2
        from imatch.geometry import magsac,pose_from_homography
        torch=self.torch
        self.flags=[];self.features={};self.counters={};self.profile_rows=[]
        tensor=lambda im:torch.from_numpy(im).permute(2,0,1).float()/255.
        with torch.inference_mode(),torch.autocast('cuda',dtype=self.dtype if self.lowp else torch.float16,enabled=self.lowp):
            raw=self.wrapper(tensor(uav_rgb),tensor(block_rgb))
        p0=np.asarray(raw['matched_kpts0'],np.float32);p1=np.asarray(raw['matched_kpts1'],np.float32)
        if p0.shape!=p1.shape or not np.isfinite(p0).all() or not np.isfinite(p1).all():raise FloatingPointError('Nonfinite correspondence')
        cv2.setRNGSeed(cv_seed)
        _,_,H,inliers=magsac(p0,p1)
        pose=pose_from_homography(H,1.,0.,[128.,128.]) if H is not None and inliers.sum()>=4 else None
        if pose and not np.isfinite([pose['px'],pose['py'],pose['head']]).all():raise FloatingPointError('Nonfinite pose')
        return {'pose':pose,'p0':p0,'p1':p1,'all0':np.asarray(raw['all_kpts0'],np.float32),
                'all1':np.asarray(raw['all_kpts1'],np.float32),'H':H,'inliers':inliers}
