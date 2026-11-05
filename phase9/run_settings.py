"""Plan by default. GPU inference is disabled without explicit execution flag."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
import csv
import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path
from common import ROOT,PATHS,sha,json_write
from dataset import Dataset

CONDITIONS={'baseline':(2048,.1),'threshold_low':(2048,.05),'threshold_high':(2048,.2),
            'keypoints_low':(1024,.1),'keypoints_high':(3072,.1)}


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--condition',choices=list(CONDITIONS)+['custom'],default='baseline')
    p.add_argument('--filter-threshold',type=float)
    p.add_argument('--num-keypoints',type=int)
    p.add_argument('--model',choices=['b128','full'],default='b128')
    p.add_argument('--dtype',choices=['fp32','bf16','fp16'],default='fp32')
    p.add_argument('--gpu',default='0');p.add_argument('--out',type=Path)
    p.add_argument('--repetitions',type=int,default=5)
    p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--execute-smoke',action='store_true')
    p.add_argument('--execute-development',action='store_true')
    a=p.parse_args(argv)
    if a.execute_smoke and a.execute_development:p.error('Choose only one execution stage')
    if a.model=='full' and a.condition!='baseline':p.error('Full is reference baseline only')
    if a.repetitions!=5 or a.warmup<10:p.error('Require5 latency repeats and at least10 warmups')
    if (a.execute_smoke or a.execute_development) and a.out is None:p.error('Execution requires a new --out')
    if (a.filter_threshold is not None or a.num_keypoints is not None) and a.condition!='custom':
        p.error('Explicit parameter overrides require --condition custom')
    a.keypoints,a.threshold=CONDITIONS.get(a.condition,CONDITIONS['baseline'])
    if a.filter_threshold is not None:a.threshold=a.filter_threshold
    if a.num_keypoints is not None:a.keypoints=a.num_keypoints
    import math
    if not math.isfinite(a.threshold) or not 0<a.threshold<1 or not 1<=a.keypoints<=4096:
        p.error('Require0<threshold<1 and1<=N<=4096 for this preparation runner')
    if sum([a.keypoints!=2048,a.threshold!=.1])>1:p.error('Only one variable may differ from baseline')
    a.fastpath=False
    return a


def execute(a,data):
    if a.out.exists():raise FileExistsError('No output overwrite permitted')
    sys.path.insert(0,str(ROOT/'scripts'))
    from benchmark import gpu_check,source_identity
    gpu=gpu_check(a.gpu)
    import cv2
    import numpy as np
    import torch
    sys.path.insert(0,PATHS['reference_project'])
    from imatch.geometry import set_ransac_px
    from imatch.metrics import errors
    from backend import DiagnosticBackend
    from diagnostics import distribution,homography
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    freeze=json.loads((ROOT/'analysis/phase6_freeze.json').read_text())
    if source_identity()!=freeze['source_hashes']:raise ValueError('Pinned sources changed')
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True);set_ransac_px(3.)
    try:
        backend=DiagnosticBackend(a,torch,np)
        json_write(a.out/'model.json',backend.metadata)
        json_write(a.out/'protocol.json',{'manifest':str(a.manifest),'manifest_sha256':sha(a.manifest),
                   'gpu':gpu,'condition':a.condition,'model':a.model,'dtype':a.dtype,'angles':[0],'scale':1.,
                   'MAGSAC_original_px':3.,'keypoints':a.keypoints,'threshold':a.threshold,'batch':1,
                   'repetitions':5,'unique_accuracy_n':len(data.rows),'GT_heading_input':False,
                   'diagnostics_timing':'after headline end; pure decoded RGB-to-pose vs ZIP-read/decode/JPEG-roundtrip-to-pose',
                   'source_hashes':source_identity(),'phase9_sources':{p.name:sha(p) for p in sorted((ROOT/'phase9').glob('*.py'))}})
        def seed(row):
            value=20261103+int(row['row']);random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value);cv2.setRNGSeed(value)
            return value
        im0,im1,_=data.images(data.rows[0])
        seed(data.rows[0])
        with backend.dtype_probe():backend.infer(im0,im1,seed(data.rows[0]));torch.cuda.synchronize();backend.check_finite()
        json_write(a.out/'precision_audit.json',backend.finish_probe())
        for i in range(a.warmup):
            row=data.rows[i%len(data.rows)];im0,im1,_=data.images(row)
            backend.infer(im0,im1,seed(row));torch.cuda.synchronize();backend.check_finite()
        writer=None
        with (a.out/'samples.partial.csv').open('x',newline='') as f,(a.out/'diagnostics.jsonl').open('x') as audit:
            for repetition in range(5):
                for row in data.rows:
                    s=seed(row);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    begin=time.perf_counter();im0,im1,identity=data.images(row);compute=time.perf_counter()
                    result=backend.infer(im0,im1,s);torch.cuda.synchronize();end=time.perf_counter()
                    backend.check_finite();pose=result['pose']
                    px,py=(pose['px'],pose['py']) if pose else (float('nan'),float('nan'))
                    err,fail=errors([px],[py],[float(row['x_norm'])],[float(row['y_norm'])])
                    diagnostic={'sample_id':row['sample_id'],'repetition':repetition,'identity':identity,
                         'keypoints0':distribution(result['all0'],(256,256)),
                         'keypoints1':distribution(result['all1'],(512,512)),
                         'matches0':distribution(result['p0'],(256,256)),
                         'matches1':distribution(result['p1'],(512,512)),
                         'inliers0':distribution(result['p0'][result['inliers']],(256,256)),
                         'inliers1':distribution(result['p1'][result['inliers']],(512,512)),
                         'homography':homography(result['H'],result['p0'],result['p1'],result['inliers']),
                         'H':result['H'].tolist() if result['H'] is not None else None,
                         'matched_points0':result['p0'].tolist(),'matched_points1':result['p1'].tolist(),
                         'inlier_mask':result['inliers'].tolist()}
                    n=len(result['p0']);ni=int(result['inliers'].sum())
                    record={'sample_id':row['sample_id'],'row':row['row'],'city':row['city'],'scene_id':row['scene_id'],
                       'role':row['role'],'condition':a.condition,'model':a.model,'dtype':a.dtype,'repetition':repetition,
                       'keypoints':a.keypoints,'filter_threshold':a.threshold,'angle':0,'scale':1.,'magsac_threshold':3.,
                       'pred_x':px,'pred_y':py,'gt_x':row['x_norm'],'gt_y':row['y_norm'],
                       'n_match':n,'n_inl':ni,'inlier_ratio':ni/n if n else 0.,
                       'position_error_m':float(err[0]),'success_10m':bool(err[0]<10),'pipeline_failure':bool(fail[0]),
                       'status':'ok' if pose else 'no_homography','compute_e2e_ms':(end-compute)*1000,
                       'disk_e2e_ms':(end-begin)*1000,'FPS_compute':1/(end-compute),
                       'gpu_peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
                       'gpu_peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,
                       'uav_rgb_sha256':identity['uav_rgb_sha256'],'block_rgb_sha256':identity['block_rgb_sha256'],
                       'matched_sha256':hashlib.sha256(result['p0'].tobytes()+result['p1'].tobytes()).hexdigest()}
                    if writer is None:writer=csv.DictWriter(f,fieldnames=record);writer.writeheader()
                    writer.writerow(record);f.flush();audit.write(json.dumps(diagnostic,allow_nan=False)+'\n');audit.flush()
                    print(json.dumps({k:record[k] for k in ['sample_id','condition','repetition','compute_e2e_ms','n_match','n_inl','success_10m']}),flush=True)
        (a.out/'samples.partial.csv').rename(a.out/'samples.csv')
        json_write(a.out/'completed.json',{'complete':True,'unique_n':len(data.rows),'latency_rows':5*len(data.rows)})
    except BaseException as exc:
        if not (a.out/'FAILED.json').exists():json_write(a.out/'FAILED.json',{'error':repr(exc),'completed':False})
        raise


def main():
    a=parse();data=Dataset(a.manifest,'development')
    try:
        if not(a.execute_smoke or a.execute_development):
            print(json.dumps({'plan_only':True,'CUDA_accessed':False,'n':len(data.rows),
                   'condition':a.condition,'keypoints':a.keypoints,'threshold':a.threshold,
                   'samples':[r['sample_id'] for r in data.rows[:5]],'GPU_run_performed':False},indent=2));return
        if a.execute_smoke and len(data.rows)>5:raise ValueError('Smoke limited to5 samples')
        if a.execute_development and len(data.rows)>100:raise ValueError('Phase9 development limited to100; no final/test run')
        execute(a,data)
    finally:data.close()


if __name__=='__main__':main()
