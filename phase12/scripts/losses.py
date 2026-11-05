"""CPU-testable masked loss primitives only. No model, optimizer or training loop.

Hard NLL uses human-verified positives/negatives only. Unknown cells have zero
gradient. KL cells require an explicitly QC-approved soft support mask; Teacher
probabilities are renormalized inside that support, not converted to hard labels.
"""
import math
import torch


def masked_distillation(student,teacher,positive,negative,kl_support,mode,
                        temperature=1.,nll_weight=.1,kl_weight=1.):
    if mode not in ['nll_only','kl_only','nll_kl']:raise ValueError('Unknown loss ablation')
    if student.shape!=teacher.shape or student.ndim!=3 or student.shape[0]!=1:raise ValueError('Batch1 NxM paired score logits required')
    if not all(math.isfinite(v) and v>=0 for v in [nll_weight,kl_weight]) or not math.isfinite(temperature) or temperature<=0:raise ValueError('Invalid loss controls')
    s=student.float();t=teacher.detach().to(s.device,dtype=torch.float32)
    if not torch.isfinite(s).all() or not torch.isfinite(t).all():raise FloatingPointError('Nonfinite score logits')
    masks=[]
    for m in [positive,negative,kl_support]:
        if m.shape!=s.shape or m.dtype!=torch.bool:raise ValueError('Boolean cell mask shape mismatch')
        masks.append(m.detach().to(s.device))
    pos,neg,soft=masks
    if (pos&neg).any():raise ValueError('Human positive/negative overlap')
    zero=s.sum()*0
    def logs(x,allowed,dim):return torch.log_softmax((x/temperature).masked_fill(~allowed,-1e30),dim=dim)
    def nll_term(dim):
        allowed=pos|neg
        informative=allowed.sum(dim=dim,keepdim=True)>1
        active=pos&informative
        return -logs(s,allowed,dim)[active].mean()*temperature if active.any() else zero
    # A single reviewed positive without reviewed alternatives carries no NLL signal.
    nll=.5*(nll_term(-1)+nll_term(-2))
    def kl_term(dim):
        informative=soft.sum(dim=dim)>1
        logt=logs(t,soft,dim);logstudent=logs(s,soft,dim)
        mass=logt.exp().masked_fill(~soft,0)
        values=(mass*(logt-logstudent)).sum(dim=dim)
        return values[informative].mean()*temperature**2 if informative.any() else zero
    kl=.5*(kl_term(-1)+kl_term(-2))
    loss=(nll_weight*nll if mode!='kl_only' else zero)+(kl_weight*kl if mode!='nll_only' else zero)
    informative_nll=bool((pos&(((pos|neg).sum(-1,keepdim=True)>1)|((pos|neg).sum(-2,keepdim=True)>1))).any())
    informative_kl=bool(((soft.sum(-1)>1).any()|((soft.sum(-2)>1).any())))
    signal=(mode!='kl_only' and informative_nll and nll_weight>0) or (mode!='nll_only' and informative_kl and kl_weight>0)
    return {'loss':loss,'nll':nll,'kl':kl,'skip_batch':not signal,
            'hard_positive_cells':int(pos.sum()),'hard_negative_cells':int(neg.sum()),'soft_KL_support_cells':int(soft.sum()),
            'unknown_cells_ignored':int((~(pos|neg|soft)).sum()),'Teacher_used_at_inference':False}
