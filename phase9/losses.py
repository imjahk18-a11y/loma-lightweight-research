"""Confidence/geometry-masked soft pseudo-supervision. Never declares exact GT matches."""
import math
import torch
import torch.nn.functional as F


def score_distillation(student_sim,teacher_sim,row_weights,col_weights,positive_pairs,
                       temperature=1.,kl_weight=1.,positive_weight=.1):
    """NxM logits, not training dustbin scores nor unnormalized dual-softmax products.

    Only trusted query rows/columns receive supervision. Other keypoints are UNKNOWN,
    not unmatched. Competing columns/rows inside trusted queries are soft negatives.
    positive_pairs contain confidence+geometry-filtered PSEUDO positives, not exact GT.
    Empty masks yield differentiable zero; a future trainer must skip such batches.
    """
    if temperature<=0 or not torch.isfinite(torch.tensor(temperature)):raise ValueError('Invalid temperature')
    if not math.isfinite(kl_weight) or not math.isfinite(positive_weight) or kl_weight<0 or positive_weight<0:
        raise ValueError('Invalid loss weight')
    if student_sim.shape!=teacher_sim.shape or student_sim.ndim!=3 or student_sim.shape[0]!=1:
        raise ValueError('Same batch1 NxM logits required')
    s=student_sim.float();t=teacher_sim.detach().to(device=s.device,dtype=torch.float32)
    if not torch.isfinite(s).all() or not torch.isfinite(t).all():raise FloatingPointError('Nonfinite logits')
    rw=row_weights.detach().float().to(s.device);cw=col_weights.detach().float().to(s.device)
    if rw.shape!=s.shape[:2] or cw.shape!=(s.shape[0],s.shape[2]):raise ValueError('Query mask shape mismatch')
    if not torch.isfinite(rw).all() or not torch.isfinite(cw).all() or (rw<0).any() or (cw<0).any():raise ValueError('Invalid confidence weights')
    def weighted(values,weights):
        return (values*weights).sum()/weights.sum().clamp_min(1e-12)
    T=temperature
    rkl=F.kl_div(F.log_softmax(s/T,dim=-1),F.softmax(t/T,dim=-1),reduction='none').sum(-1)
    ckl=F.kl_div(F.log_softmax(s/T,dim=-2),F.softmax(t/T,dim=-2),reduction='none').sum(-2)
    kd=.5*(weighted(rkl,rw)+weighted(ckl,cw))*T*T
    pos=positive_pairs.detach().to(device=s.device,dtype=torch.long)
    if pos.ndim!=2 or pos.shape[-1]!=2:raise ValueError('Positive pairs must have shape Kx2')
    if len(pos):
        i,j=pos[:,0],pos[:,1]
        if (i<0).any() or (j<0).any() or (i>=s.shape[1]).any() or (j>=s.shape[2]).any():raise ValueError('Pair index out of bounds')
        w=torch.minimum(rw[0,i],cw[0,j])
        if (w<=0).any():raise ValueError('Pseudo-positive lacks a trusted query mask')
        nll=weighted(-.5*(F.log_softmax(s,dim=-1)[0,i,j]+F.log_softmax(s,dim=-2)[0,i,j]),w)
    else:nll=s.sum()*0
    total=kl_weight*kd+positive_weight*nll
    return {'loss':total,'kl':kd,'positive_nll':nll,
            'trusted_rows':int((rw>0).sum()),'trusted_cols':int((cw>0).sum()),
            'pseudo_positive_count':len(pos),'unmatched_labels_used':0,
            'skip_batch':not bool((rw>0).any() or (cw>0).any())}
