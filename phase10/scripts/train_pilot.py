"""Authorized FP32 AdamW pilot: <=5 accepted pairs, exactly at most20 updates."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import csv
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase10'
sys.path.insert(0,str(ROOT/'phase9'))
from common import PATHS,json_write,sha


def main():
    gate=json.loads((P/'analysis/target_gate.json').read_text());review=json.loads((P/'analysis/target_visual_review.json').read_text())
    if not gate['quantitative_pass'] or not review['pilot_allowed']:raise RuntimeError('Target quality gate not passed')
    approved=review.get('approved_files',gate['eligible_files'])
    assert set(approved)<=set(gate['eligible_files'])
    files=[P/'targets'/name for name in approved]
    assert 3<=len(files)<=5
    sys.path.insert(0,str(ROOT/'scripts'))
    from benchmark import Backend,gpu_check
    gpu=gpu_check('0')
    import torch
    import numpy as np
    import cv2
    from adapter import MatcherAdapter
    from losses import score_distillation
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    seed=20261103;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    folder=P/'training';folder.mkdir(exist_ok=False)
    steps=0;model=None
    try:
        b=Backend(SimpleNamespace(model='b128',dtype='fp32',fastpath=False),torch,np);model=b.model
        adapter=MatcherAdapter(model,True);inv=adapter.parameter_inventory()
        assert inv['total']==31784303 and inv['trainable']==11255040
        original=torch.load(PATHS['new_weights_cache']+'/loma_B128.pth',map_location='cpu',weights_only=True,mmap=True)
        assert 'loma_B.pt' not in b.loaded and not b.metadata['has_dinov2']
        blobs=[torch.load(f,map_location='cpu',weights_only=True) for f in files]
        allowed=json.loads((ROOT/'phase9/data_v2/seal.json').read_text())['manifest_hashes']['train_smoke.csv']
        for blob in blobs:
            assert blob['context']['source_manifest_sha256']==allowed and blob['audit']['city']=='citya'
            assert int(blob['audit']['scene_id'].split(':')[-2])<=7
            assert blob['audit']['target']['accepted_pair'] and len(blob['positive_pairs'])>=20
        params=[p for p in model.parameters() if p.requires_grad]
        linear_dtype_counts={};hooks=[]
        def dtype_hook(module,args,output):
            dtype=str(output.dtype);linear_dtype_counts[dtype]=linear_dtype_counts.get(dtype,0)+1
            if output.dtype!=torch.float32:raise RuntimeError('Pilot Linear operation is not FP32')
        for module in model.modules():
            if isinstance(module,torch.nn.Linear):hooks.append(module.register_forward_hook(dtype_hook))
        optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=.01,betas=(.9,.999),eps=1e-8)
        order=list(range(len(blobs)));random.Random(seed).shuffle(order)
        json_write(folder/'protocol.json',{'seed':seed,'batch_size':1,'maximum_optimizer_steps':20,'learning_rate':1e-5,
                   'optimizer':'AdamW','weight_decay':.01,'clip_max_norm':1.,'stop_if_raw_gradient_norm_exceeds':1000.,
                   'precision':'FP32_no_AMP_no_TF32','parameters':inv,'GPU':gpu,'training_files':[str(f) for f in files],
                   'target_sha256':{f.name:sha(f) for f in files},'Teacher_loaded_in_training_process':False,
                   'loss_temperature':1.,'KL_weight':1.,'NLL_weight':.1,'source_sha256':sha(Path(__file__))})
        def norm(grads):return torch.sqrt(sum((g.detach().float().square().sum() for g in grads if g is not None),torch.zeros((),device='cuda')))
        writer=None
        with (P/'pilot_training_log.csv').open('x',newline='') as log:
            for step in range(20):
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                blob=blobs[order[step%len(order)]]
                tensors={k:v.to(device='cuda',dtype=torch.float32 if v.is_floating_point() else v.dtype) for k,v in blob.items() if isinstance(v,torch.Tensor)}
                optimizer.zero_grad(set_to_none=True);adapter.train(True)
                output=adapter(tensors['keypoints0'],tensors['keypoints1'],tensors['student_descriptors0'],tensors['student_descriptors1'])
                loss=score_distillation(output['similarity'],tensors['teacher_similarity'],tensors['row_weights'],tensors['col_weights'],tensors['positive_pairs'])
                if loss['skip_batch']:raise RuntimeError('Unexpected empty trusted target')
                if not torch.isfinite(loss['loss']):raise FloatingPointError('NaN/Inf loss')
                kl_grad=torch.autograd.grad(loss['kl'],params,retain_graph=True)
                nll_grad=torch.autograd.grad(loss['positive_nll'],params,retain_graph=True)
                kl_norm=float(norm(kl_grad));nll_norm=float(norm(nll_grad));del kl_grad,nll_grad
                loss['loss'].backward()
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):raise FloatingPointError('Missing/nonfinite Transformer gradient')
                if any(p.grad is not None for n,p in model.named_parameters() if not n.startswith('transformers.')):raise RuntimeError('Frozen module has gradient')
                total_norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
                if max(total_norm,kl_norm,nll_norm)>1000:raise FloatingPointError('Excessive raw gradient; no optimizer update')
                clipped=float(norm([p.grad for p in params]));optimizer.step();steps+=1
                if any(not torch.isfinite(p).all() for p in params):raise FloatingPointError('Nonfinite parameter after update')
                torch.cuda.synchronize()
                record={'step':steps,'sample_id':blob['audit']['sample_id'],'KL_loss':float(loss['kl'].detach()),
                        'NLL_loss':float(loss['positive_nll'].detach()),'weighted_total_loss':float(loss['loss'].detach()),
                        'KL_gradient_L2':kl_norm,'NLL_gradient_L2':nll_norm,'weighted_NLL_gradient_L2':.1*nll_norm,
                        'total_gradient_L2_before_clip':total_norm,'total_gradient_L2_after_clip':clipped,
                        'learning_rate':1e-5,'trusted_rows':loss['trusted_rows'],'trusted_cols':loss['trusted_cols'],
                        'pseudo_positive_count':loss['pseudo_positive_count'],'step_sec':time.perf_counter()-start,
                        'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20}
                if writer is None:writer=csv.DictWriter(log,fieldnames=list(record));writer.writeheader()
                writer.writerow(record);log.flush();print(json.dumps(record),flush=True)
        state={n:t.detach().cpu() for n,t in model.state_dict().items()}
        changed=[n for n in original if not torch.equal(original[n],state[n])]
        if not changed or any(not n.startswith('transformers.') for n in changed):raise RuntimeError('Frozen states changed or no learning update')
        path=folder/'pilot_B128.pth'
        with path.open('xb') as f:torch.save(state,f)
        check=model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True,mmap=True),strict=True)
        json_write(folder/'completed.json',{'complete':True,'optimizer_steps':steps,'unique_training_pairs':len(blobs),
                  'total_parameters':31784303,'trainable_parameters':11255040,'changed_state_tensors':len(changed),
                  'only_Transformer_changed':True,'frozen_parameters_and_buffers_unchanged':True,
                  'missing_keys':check.missing_keys,'unexpected_keys':check.unexpected_keys,
                  'checkpoint':str(path),'checkpoint_bytes':path.stat().st_size,'checkpoint_sha256':sha(path),
                  'Teacher_in_Student_inference':False,'accuracy_improvement_claim':False})
        json_write(folder/'precision_audit.json',{'parameter_dtypes':sorted({str(p.dtype) for p in model.parameters()}),
                   'Linear_output_dtype_observations':linear_dtype_counts,'AMP_used':False,'TF32_used':False,
                   'only_Transformer_gradients':True})
    except BaseException as exc:
        if model is not None and steps:
            with (folder/'interrupted_state.pth').open('xb') as f:torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},f)
        json_write(folder/'FAILED.json',{'error':repr(exc),'optimizer_steps_completed':steps,'complete':False})
        raise


if __name__=='__main__':main()
