"""Plan by default; future GPU export is limited to5 TRAIN pairs. No training loop."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time
from common import ROOT,PATHS,sha,json_write
from dataset import Dataset


def export(a,data):
    if a.out is None or a.out.exists():raise ValueError('Require a new --out directory')
    sys.path.insert(0,str(ROOT/'scripts'))
    from benchmark import Backend,gpu_check,source_identity
    if source_identity()!=json.loads((ROOT/'analysis/phase6_freeze.json').read_text())['source_hashes']:
        raise ValueError('Pinned sources changed')
    gpu=gpu_check(a.gpu)
    import torch
    import numpy as np
    import cv2
    from adapter import extract_shared,MatcherAdapter
    from targets import teacher_targets,TargetPolicy,training_center_label_gate
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; never fall back to CPU')
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(20261103)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        teacher=Backend(SimpleNamespace(model='full',dtype='fp32',fastpath=False),torch,np)
        student=Backend(SimpleNamespace(model='b128',dtype='fp32',fastpath=False),torch,np)
        ta=MatcherAdapter(teacher.model,False)
        context={'teacher':teacher.loaded,'student':student.loaded,'GPU':gpu,'precision':'strict_fp32_no_TF32',
                 'keypoints':2048,'source_manifest_sha256':sha(a.manifest),'augmentation':'none',
                 'source_hashes':source_identity(),'phase9_sources':{p.name:sha(p) for p in sorted((ROOT/'phase9').glob('*.py'))},
                 'GT_used_as_inference_input':False,'labels':'confidence_geometry_filtered_pseudo_not_exact_GT'}
        context['training_center_labels_used_after_teacher_inference']=True
        context['offline_center_gate_maximum_m']=a.center_gate_m
        json_write(a.out/'context.json',context)
        accepted=0
        with (a.out/'targets.jsonl').open('x') as log:
            for row in data.rows:
                images=data.images(row);im0,im1,identity=images
                tensor=lambda im:torch.from_numpy(im).permute(2,0,1).float()/255.
                t0,_=teacher.wrapper.preprocess(tensor(im0));t1,_=teacher.wrapper.preprocess(tensor(im1))
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
                features=extract_shared(teacher.model,student.model,t0,t1,2048)
                with torch.no_grad():result=ta(features.k0,features.k1,features.teacher0,features.teacher1)
                p0=((features.k0[0]+1)*features.k0.new_tensor([256,256])/2-.5).cpu().numpy()
                p1=((features.k1[0]+1)*features.k1.new_tensor([512,512])/2-.5).cpu().numpy()
                target=teacher_targets(result['similarity'],p0,p1,TargetPolicy())
                target=training_center_label_gate(target,float(row['x_norm']),float(row['y_norm']),a.center_gate_m)
                torch.cuda.synchronize();duration=time.perf_counter()-start
                audit={'sample_id':row['sample_id'],'original_row':row['row'],'city':row['city'],'scene_id':row['scene_id'],
                       'keypoint_order_sha256':features.keypoint_hash(),'image_identity':identity,
                       'target':target['audit'],'generation_sec_excluding_init_decode_and_save':duration,
                       'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20}
                if target['audit']['accepted_pair']:
                    payload={'keypoints0':features.k0.cpu(),'keypoints1':features.k1.cpu(),
                             'student_descriptors0':features.student0.cpu(),'student_descriptors1':features.student1.cpu(),
                             'teacher_similarity':result['similarity'].detach().cpu(),
                             **{k:v.detach().cpu() for k,v in target.items() if isinstance(v,torch.Tensor)},
                             'audit':audit,'context':context}
                    path=a.out/f"row_{row['row']}.pt"
                    with path.open('xb') as f:torch.save(payload,f)
                    audit['file']=path.name;audit['file_bytes']=path.stat().st_size;accepted+=1
                log.write(json.dumps(audit,allow_nan=False)+'\n');log.flush()
        json_write(a.out/'completed.json',{'complete':True,'attempted':len(data.rows),'accepted':accepted,
                    'optimizer_created':False,'optimizer_steps':0,'teacher_in_deployed_inference':False})
    except BaseException as exc:
        if not(a.out/'FAILED.json').exists():json_write(a.out/'FAILED.json',{'error':repr(exc),'complete':False})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--gpu',default='0');p.add_argument('--out',type=Path);p.add_argument('--execute',action='store_true')
    p.add_argument('--center-gate-m',type=float,default=10.,help='Offline TRAIN target quality gate, never an inference input')
    a=p.parse_args();data=Dataset(a.manifest,'train')
    try:
        import math
        if not math.isfinite(a.center_gate_m) or a.center_gate_m<=0:raise ValueError('Positive finite offline gate required')
        if len(data.rows)>5:raise ValueError('Only5 target-export smoke pairs allowed in Phase9')
        if not a.execute:
            print(json.dumps({'plan_only':True,'n':len(data.rows),'teacher_targets_generated':0,'GPU_accessed':False,
                              'teacher':'Full FP32','student':'B128 FP32','shared_DaD':True,'GT_inference_input':False,
                              'training_center_label_gate_m_after_inference':a.center_gate_m},indent=2));return
        export(a,data)
    finally:data.close()


if __name__=='__main__':main()
