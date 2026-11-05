"""Read-only cached-feature score audit before/after pilot. No backward or optimizer."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import json
import sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase11'
sys.path.insert(0,str(ROOT/'phase9'))
from common import PATHS,sha,json_write,csv_write


def main():
    sys.path.insert(0,str(ROOT/'scripts'))
    from benchmark import Backend,gpu_check
    gpu=gpu_check('0')
    import torch
    import numpy as np
    from adapter import MatcherAdapter
    from losses import score_distillation
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    protocol=json.loads((ROOT/'phase10/training/protocol.json').read_text());files=[Path(f) for f in protocol['training_files']]
    original=Backend(SimpleNamespace(model='b128',dtype='fp32',fastpath=False),torch,np)
    a=MatcherAdapter(original.model,False);result={};aggregates=[]
    for stage in ['pretrained','pilot']:
        if stage=='pilot':
            state=torch.load(ROOT/'phase10/training/pilot_B128.pth',map_location='cpu',weights_only=True,mmap=True)
            check=original.model.load_state_dict(state,strict=True);assert not check.missing_keys and not check.unexpected_keys
        for path in files:
            assert sha(path)==protocol['target_sha256'][path.name]
            b=torch.load(path,map_location='cpu',weights_only=True)
            v={k:t.to('cuda') for k,t in b.items() if isinstance(t,torch.Tensor)}
            with torch.inference_mode():
                out=a(v['keypoints0'],v['keypoints1'],v['student_descriptors0'],v['student_descriptors1'])
                s=out['similarity'];t=v['teacher_similarity'].float();pos=v['positive_pairs'];i,j=pos[:,0],pos[:,1]
                rw,cw=v['row_weights'],v['col_weights'];w=torch.minimum(rw[0,i],cw[0,j])
                logrow=s.log_softmax(-1);logcol=s.log_softmax(-2)
                nll=-.5*(logrow[0,i,j]+logcol[0,i,j]);nll_contribution=.1*w/w.sum()*nll
                tr=t.softmax(-1);tc=t.softmax(-2)
                kr=(tr*(tr.clamp_min(1e-30).log()-logrow)).sum(-1)
                kc=(tc*(tc.clamp_min(1e-30).log()-logcol)).sum(-2)
                kl_contribution=.5*(rw[0,i]/rw.sum()*kr[0,i]+cw[0,j]/cw.sum()*kc[0,j])
                losses=score_distillation(s,t,rw,cw,pos)
                assert torch.allclose(nll_contribution.sum(),.1*losses['positive_nll'],rtol=1e-5,atol=1e-6)
                assert torch.allclose(kl_contribution.sum(),losses['kl'],rtol=1e-4,atol=1e-5)
                rowrank=(s[0,i]>s[0,i,j,None]).sum(-1)+1
                colrank=(s[0,:,j].T>s[0,i,j,None]).sum(-1)+1
                score=out['scores'][0,i,j]
                rowmax=out['scores'][0].argmax(-1);colmax=out['scores'][0].argmax(-2)
                ismutual=(rowmax[i]==j)&(colmax[j]==i)
                if stage=='pretrained':
                    d0=torch.nn.functional.normalize(v['student_descriptors0'][0],dim=-1)
                    d1=torch.nn.functional.normalize(v['student_descriptors1'][0],dim=-1)
                    cosine=d0[i]@d1.T;nearest=cosine.topk(2,dim=-1)
                    cosine_rank=(cosine>cosine[torch.arange(len(i),device='cuda'),j,None]).sum(-1)+1
                    ambiguity=(cosine>=nearest.values[:,0,None]-.01).sum(-1)
            values={'NLL':nll,'weighted_NLL_contribution':nll_contribution,'weighted_KL_contribution':kl_contribution,
                    'score':score,'row_rank':rowrank,'col_rank':colrank,'mutual':ismutual}
            if stage=='pretrained':values.update(raw_descriptor_teacher_pair_cosine_rank=cosine_rank,
                    raw_descriptor_top1_top2_margin=nearest.values[:,0]-nearest.values[:,1],
                    raw_descriptor_near_top_within001_count=ambiguity)
            arrays={k:z.detach().cpu().tolist() for k,z in values.items()}
            for index,(ii,jj) in enumerate(pos.detach().cpu().tolist()):
                key=f"row{b['audit']['original_row']}:kp{ii}:{jj}";r=result.setdefault(key,{'proposal_id':key,'sample_id':b['audit']['sample_id']})
                r.update({stage+'_'+name:vals[index] for name,vals in arrays.items()})
            aggregates.append({'sample_id':b['audit']['sample_id'],'model':stage,'pseudo_positive_count':len(pos),
                               'KL_loss':float(losses['kl']),'NLL_loss':float(losses['positive_nll']),
                               'total_loss':float(losses['loss']),'loss_contributions_verified':True})
    for r in result.values():
        r['NLL_change']=r['pilot_NLL']-r['pretrained_NLL'];r['score_change']=r['pilot_score']-r['pretrained_score']
        r['causal_training_influence_measured']=False;r['reference_is_Teacher_pseudo_not_GT']=True
    csv_write(P/'analysis/per_positive_loss_proxy.csv',list(result.values()))
    csv_write(P/'analysis/target_student_loss_comparison.csv',aggregates)
    json_write(P/'analysis/target_student_eval_completed.json',{'complete':True,'GPU':gpu,'evaluated_real_cached_pairs':4,
             'models':['pretrained','read-only pilot'],'new_optimizer_steps':0,'backward_calls':0,
             'per_point_measurement':'loss decomposition/score change proxy, not causal influence or GT precision',
             'raw_descriptor_diagnostic':'cosine agreement to Teacher proposals; not deployed normalization or true matching quality'})
    print('Read-only target before/after score/loss audit complete; zero backward/optimizer steps')


if __name__=='__main__':main()
