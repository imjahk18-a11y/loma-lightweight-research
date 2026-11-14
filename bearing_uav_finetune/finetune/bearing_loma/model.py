"""Strict LoMa-B backend shared by teacher, training and iMatch inference.

Reuses the official train-dev inference model and exact matcher modules. The
public train runner assumes depth and dense flow; Bearing supplies neither.
"""
from dataclasses import replace
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from .common import ROOT, sha

SOURCE = ROOT/'third_party/LoMa-train/src'
if 'loma' in sys.modules and not Path(sys.modules['loma'].__file__).resolve().is_relative_to(SOURCE):
    raise RuntimeError('Another LoMa source is already imported. Use a fresh process for the pinned backend.')
sys.path.insert(0,str(SOURCE))
from loma import LoMa, LoMaB
from loma.loma import filter_matches, to_pixel_coords

EXPECTED = {'loma_B.pt':'3a38824391e22b33bb3e10377c7736243fd8a2fbf1561446e7e133e497c35758',
            'dad.pth':'7d827844649faf5213ba97e7adb43e16b936dd3d11ab2d0fc0d602c67fae781f',
            'dinov2_vitl14_pretrain.pth':'d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428'}

class Backend:
    def __init__(self,c,device='cpu',checkpoint=None):
        self.c=c;self.device=torch.device(device)
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable: expose NVIDIA devices/driver to this session first')
        self.amp=bool(c['amp'] and self.device.type=='cuda')
        for filename,digest in EXPECTED.items():
            if sha(Path(c['weights_dir'])/filename)!=digest:
                raise ValueError(f'Pretrained checksum mismatch: {filename}')
        original=torch.hub.load_state_dict_from_url
        def cached(url,*args,**kwargs):
            name=url.rsplit('/',1)[-1]
            if name not in EXPECTED: raise ValueError(f'Unpinned weight requested: {url}')
            return torch.load(Path(c['weights_dir'])/name,weights_only=True,map_location='cpu',mmap=True)
        # Device/AMP globals are captured in multiple official modules.
        self._globals()
        torch.hub.load_state_dict_from_url=cached
        try:
            self.model=LoMa(LoMaB(mp=False,compile=False,weights_url=None)).float()
        finally:
            torch.hub.load_state_dict_from_url=original
        base=torch.load(Path(c['weights_dir'])/'loma_B.pt',weights_only=True,map_location='cpu',mmap=True)
        self.model.load_state_dict(base,strict=True)
        self.base_sha=EXPECTED['loma_B.pt']
        if checkpoint:
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
            if saved['base_sha256']!=self.base_sha:raise ValueError('Wrong base checkpoint')
            # Reconstruct complete state, replacing ALL matcher entries; strict-load complete model.
            full=self.model.state_dict(); expected={k for k in full if not k.startswith(('_detector.','_descriptor.'))}
            if set(saved['matcher'])!=expected:raise ValueError('Incomplete/unexpected matcher state')
            full.update(saved['matcher']);self.model.load_state_dict(full,strict=True)
        self.model.to(self.device).eval()
        self._globals()
        for m in self.model.modules():
            if hasattr(m,'amp'):m.amp=self.amp
            if hasattr(m,'amp_dtype'):m.amp_dtype=torch.float16 if self.amp else torch.float32
        self.model.cfg=replace(self.model.cfg,mp=self.amp)
        self.model.float()
        self.meta=dict(total_parameters=sum(p.numel() for p in self.model.parameters()),base_sha256=self.base_sha,
                       device=str(self.device),precision='fp16' if self.amp else 'fp32',strict_load=True)

    def _globals(self):
        for name,m in list(sys.modules.items()):
            if name=='loma' or name.startswith('loma.'):
                if hasattr(m,'device'):m.device=self.device
                if hasattr(m,'amp_dtype'):m.amp_dtype=torch.float16 if self.amp else torch.float32

    def train_scope(self,scope='last_block'):
        for n,p in self.model.named_parameters():
            p.requires_grad = (not n.startswith(('_detector.','_descriptor.'))) if scope=='matcher' else n.startswith(('transformers.8.','log_assignment.8.'))
        self.model.train(); self.model._detector.eval();self.model._descriptor.eval()
        return [dict(name=n,numel=p.numel(),trainable=p.requires_grad) for n,p in self.model.named_parameters()]

    @torch.inference_mode()
    def features(self,rgb):
        im=torch.from_numpy(rgb.copy()).permute(2,0,1).float()[None].to(self.device)/255
        h,w=rgb.shape[:2]
        # Match vismatch's nearest divisible-by-14 input resize.
        im=F.interpolate(im,size=(max(14,round(h/14)*14),max(14,round(w/14)*14)),mode='bilinear',align_corners=False,antialias=True)
        with torch.autocast(self.device.type,enabled=self.amp,dtype=torch.float16):
            k,d,_,_=self.model.detect_and_describe(im,self.c['num_keypoints'])
        if not torch.isfinite(k).all() or not torch.isfinite(d).all():raise FloatingPointError('nonfinite features')
        return k.float(),d.float()

    @torch.inference_mode()
    def raw(self,a,b,threshold=None):
        self.model.eval()
        ka,da=self.features(a);kb,db=self.features(b)
        scores=self.model(ka,kb,da,db)['scores'].float()
        if not torch.isfinite(scores).all():raise FloatingPointError('nonfinite scores')
        m,_,conf,_=filter_matches(scores,threshold if threshold is not None else .1)
        i=torch.where(m[0]>=0)[0];j=m[0,i]
        p=to_pixel_coords(ka[0,i],*a.shape[:2]).cpu().numpy()-.5
        q=to_pixel_coords(kb[0,j],*b.shape[:2]).cpu().numpy()-.5
        valid=((p>=0)&(p<[a.shape[1],a.shape[0]])&(q>=0)&(q<[b.shape[1],b.shape[0]])).all(1)
        return dict(p=p[valid],q=q[valid],confidence=conf[0,i].cpu().numpy()[valid],i=i.cpu()[valid],j=j.cpu()[valid],
                    k0=ka.cpu(),k1=kb.cpu(),d0=da.cpu(),d1=db.cpu())

    def __call__(self,a,b):
        from imatch.geometry import magsac
        r=self.raw(a,b)
        return magsac(r['p'],r['q'])

    def training_scores(self,f):
        # Clone outside inference mode: saved/cached inference tensors cannot be used for backward.
        k0,k1,d0,d1=(f[k].to(self.device).clone() for k in ('k0','k1','d0','d1'))
        self.model.train();self.model._detector.eval();self.model._descriptor.eval()
        x,y=self.model.input_proj(d0),self.model.input_proj(d1)
        e0,e1=self.model.posenc(k0),self.model.posenc(k1)
        all_scores=[]
        for layer,head in zip(self.model.transformers,self.model.log_assignment):
            x,y=layer(x,y,e0,e1)
            # Reuse official log_double_softmax / MatchAssignment training branch.
            all_scores.append(head(x,y)[0])
        return all_scores

    def matcher_state(self):
        return {k:v.detach().cpu().clone() for k,v in self.model.state_dict().items() if not k.startswith(('_detector.','_descriptor.'))}
