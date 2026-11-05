"""Training interface for the EXISTING LoMa blocks; adds no model parameters.

Only transformer parameters may require gradients. There is no optimizer or training loop.
"""
from dataclasses import dataclass
import hashlib
import torch
from torch import nn


def ordinary(t):
    # Outside inference_mode, clone creates an autograd-compatible ordinary tensor.
    with torch.inference_mode(False):return t.detach().clone()


@dataclass
class SharedFeatures:
    k0: torch.Tensor
    k1: torch.Tensor
    teacher0: torch.Tensor
    teacher1: torch.Tensor
    student0: torch.Tensor
    student1: torch.Tensor

    def keypoint_hash(self):
        return hashlib.sha256(self.k0.float().cpu().numpy().tobytes()+self.k1.float().cpu().numpy().tobytes()).hexdigest()


def extract_shared(teacher,student,image0,image1,n):
    """Preprocessed RGB tensors only; no location/heading/GT arguments.

    The teacher's one frozen DaD is used for BOTH descriptor networks, in the same order.
    Real image/CUDA extraction still needs a separately authorized smoke run.
    """
    if n<=0:raise ValueError('Positive keypoint count required')
    teacher.eval();student.eval()
    with torch.inference_mode():
        k0=teacher._detector.detect({'image':image0},num_keypoints=n)['keypoints']
        k1=teacher._detector.detect({'image':image1},num_keypoints=n)['keypoints']
        t0=teacher._descriptor.describe_keypoints(image0,k0)['descriptions']
        t1=teacher._descriptor.describe_keypoints(image1,k1)['descriptions']
        s0=student._descriptor.describe_keypoints(image0,k0)['descriptions']
        s1=student._descriptor.describe_keypoints(image1,k1)['descriptions']
    values=[ordinary(x) for x in [k0,k1,t0,t1,s0,s1]]
    for k,d in [(values[0],values[2]),(values[1],values[3]),(values[0],values[4]),(values[1],values[5])]:
        if k.shape[:2]!=d.shape[:2] or not torch.isfinite(d).all():raise ValueError('Shared keypoints/descriptors mismatch')
    return SharedFeatures(*values)


class MatcherAdapter(nn.Module):
    def __init__(self,model,train_transformers=True):
        super().__init__();self.model=model;self.train_transformers=train_transformers
        for name,p in self.model.named_parameters():
            p.requires_grad_(train_transformers and name.startswith('transformers.'))
        self.train(train_transformers)

    def train(self,mode=True):
        super().train(False)  # Keep all frozen BN/dropout modules in evaluation mode.
        self.training=bool(mode)
        self.model.eval()
        self.model.transformers.train(bool(mode and self.train_transformers))
        return self

    def forward(self,k0,k1,desc0,desc1):
        if self.train_transformers and torch.is_inference_mode_enabled():
            raise RuntimeError('Training adapter must run outside inference_mode')
        k0,k1,desc0,desc1=[ordinary(t) for t in [k0,k1,desc0,desc1]]
        if k0.ndim!=3 or k1.ndim!=3 or k0.shape[0]!=1 or k1.shape[0]!=1 or k0.shape[-1]!=2 or k1.shape[-1]!=2:
            raise ValueError('Batch1 normalized keypoints required')
        for k,d in [(k0,desc0),(k1,desc1)]:
            if d.shape[:2]!=k.shape[:2] or d.shape[-1]!=self.model.cfg.input_dim:raise ValueError('Descriptor shape mismatch')
            if not torch.isfinite(d).all() or not torch.isfinite(k).all():raise ValueError('Nonfinite features')
        d0=self.model.input_proj(desc0);d1=self.model.input_proj(desc1)
        e0=self.model.posenc(k0);e1=self.model.posenc(k1)
        for layer in self.model.transformers:d0,d1=layer(d0,d1,e0,e1)
        head=self.model.log_assignment[-1]
        # Head is frozen and eval. Its operations still propagate gradients INTO transformers.
        scores,sim=head(d0,d1)
        if scores.shape!=(1,k0.shape[1],k1.shape[1]):raise ValueError('Expected eval NxM scores, no dustbin')
        if not torch.isfinite(sim).all():raise FloatingPointError('Nonfinite similarity')
        return {'similarity':sim.float(),'scores':scores.float(),
                'matchability_logits0':head.matchability(d0).squeeze(-1).float(),
                'matchability_logits1':head.matchability(d1).squeeze(-1).float()}

    def parameter_inventory(self):
        return {'total':sum(p.numel() for p in self.model.parameters()),
                'trainable':sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                'trainable_names':[n for n,p in self.model.named_parameters() if p.requires_grad],
                'detector_training':self.model._detector.training,
                'descriptor_training':self.model._descriptor.training,
                'no_added_parameters':True}
