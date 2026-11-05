"""Development-only cache benchmark; may start only after frozen final cohort completes."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse
import csv
import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark import CFG,PATHS,dump,sha,gpu_check,source_identity
from cache_backend import CachedBackend,POLICY

def parse():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dtype',choices=['bf16','fp16'],required=True)
    ap.add_argument('--mode',choices=POLICY['workloads'],required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--gpu',default='0')
    ap.add_argument('--repetition',type=int,default=0)
    ap.add_argument('--n',type=int,default=100)
    a=ap.parse_args()
    if a.n not in [5,100]:ap.error('Cache work is restricted to development smoke5 or k0..99')
    a.model='full';a.fastpath=False;a.freeze=None
    return a

def run(a):
    final=json.loads((ROOT/'runs/phase6_final_v1/completed.json').read_text())
    if not final['complete'] or final['failed_conditions']:raise RuntimeError('Frozen final evaluation must finish successfully first')
    a.out.mkdir(parents=True,exist_ok=False)
    gpu=gpu_check(a.gpu)
    import numpy as np
    import cv2
    import torch
    sys.path.insert(0,PATHS['reference_project'])
    from imatch import geometry
    from imatch.metrics import errors
    if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True);geometry.set_ransac_px(3.)
    data=Path(PATHS['dataset'])
    seal=json.loads((Path(PATHS['reference_experiment'])/'method_b_dataset.json').read_text())
    for name,digest in seal['manifest_hashes'].items():
        if sha(data/name)!=digest:raise ValueError('Dataset manifest changed')
    with (data/'samples.csv').open() as f:all_rows=list(csv.DictReader(f))
    if [int(s['k']) for s in all_rows]!=list(range(1000)):raise ValueError('Sample indices differ')
    rows=all_rows[:a.n]
    images_sha=json.loads((data/'export_provenance.json').read_text())['exported_image_sha256']
    for s in rows:
        for kind in ['uav','block']:
            name=f"3d_ho37bc/k{int(s['k']):03d}_{kind}.jpg"
            if sha(data/name)!=images_sha[name]:raise ValueError('Image changed')
    def seed(k):
        value=CFG['seed']+k;random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value);cv2.setRNGSeed(value)
    def images(k):
        result=[]
        for kind,size in [('uav',256),('block',512)]:
            im=cv2.imread(str(data/'3d_ho37bc'/f'k{k:03d}_{kind}.jpg'))
            if im is None or im.shape!=(size,size,3):raise ValueError('Input image shape changed')
            result.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
        return result
    dump(a.out/'environment.json',{'gpu':gpu,'torch':torch.__version__,'cuda':torch.version.cuda,'numpy':np.__version__,'opencv':cv2.__version__,'mode':a.mode,'dtype':a.dtype})
    seed(0);backend=CachedBackend(a,torch,np)
    dump(a.out/'model.json',backend.metadata)
    dump(a.out/'cache_context.json',backend.context)
    backend.reset('uncached')
    with backend.dtype_probe():
        backend.infer(*images(0),CFG['seed']);torch.cuda.synchronize();backend.check_finite()
    dump(a.out/'precision_audit.json',backend.finish_probe())
    # Exercise a real cache hit as an untimed correctness test, not a hit-rate benchmark.
    backend.reset('online');seed(0);first=backend.infer(*images(0),CFG['seed'])
    torch.cuda.synchronize();backend.check_finite();first_hit=backend.query_hit
    seed(0);second=backend.infer(*images(0),CFG['seed'])
    torch.cuda.synchronize();backend.check_finite();second_hit=backend.query_hit
    same=first['matched_sha256']==second['matched_sha256'] and first['n_inl']==second['n_inl'] and first['pose']==second['pose']
    if first_hit or not second_hit or not same:raise ValueError('Untimed cache-hit correctness check failed')
    dump(a.out/'cache_unit.json',{'first_miss':not first_hit,'second_hit':second_hit,'predictions_identical':same,
        'same_received_query_repeated':True,'used_for_latency_or_navigation_hit_rate':False,
        'cache_will_be_emptied_before_measurement':True})
    backend.reset('uncached')
    for i in range(10):
        k=i%5;seed(k);backend.infer(*images(k),CFG['seed']+k);torch.cuda.synchronize();backend.check_finite()
    # No query-map feature is carried from dtype-probe/warm-up into the measured cache.
    backend.reset(a.mode)
    dump(a.out/'provenance.json',{'scope':'development only','kmin':0,'kmax_exclusive':a.n,'mode':a.mode,'dtype':a.dtype,
       'repetition':a.repetition,'cache_policy':POLICY,'cache_context':backend.context,
       'reference_runtime_hashes':source_identity(),'extension_sources':{str(ROOT/'phase7/scripts'/name):sha(ROOT/'phase7/scripts'/name) for name in ['cache_backend.py','cache_benchmark.py','cache_matrix.py','feature_lru.py']},
       'final_frozen_file_sha256':sha(ROOT/'analysis/phase6_freeze.json'),
       'GT_pose_or_heading_used_by_inference':False,'future_map_features_prefilled':False,
       'navigation_performance_claim':False,'warmup_requests':10})
    measured=[]
    with (a.out/'samples.partial.csv').open('x',newline='') as f:
        writer=None
        for s in rows:
            k=int(s['k']);seed(k);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            t_disk=time.perf_counter();uav,block=images(k);t_compute=time.perf_counter()
            result=backend.infer(uav,block,CFG['seed']+k)
            torch.cuda.synchronize();t_end=time.perf_counter()
            backend.check_finite();stages=backend.timing_details()
            pose=result['pose'];px=pose['px'] if pose else np.nan;py=pose['py'] if pose else np.nan
            error,fail=errors([px],[py],[float(s['x_norm'])],[float(s['y_norm'])])
            row={'dtype':a.dtype,'mode':a.mode,'repetition':a.repetition,'k':k,
                'map_pixel_sha256':hashlib.sha256(block.tobytes()).hexdigest(),
                'pred_x':px,'pred_y':py,'pred_theta':pose['head'] if pose else np.nan,
                'gt_x':s['x_norm'],'gt_y':s['y_norm'],'gt_theta':s['theta'],
                'n_inl':result['n_inl'],'n_match':result['n_match'],'matched_sha256':result['matched_sha256'],
                'position_error_m':float(error[0]),'success_10m':bool(error[0]<10),'pipeline_failure':bool(fail[0]),
                'status':'ok' if pose else 'no_homography','compute_e2e_ms':(t_end-t_compute)*1000,
                'disk_e2e_ms':(t_end-t_disk)*1000,'io_ms':(t_compute-t_disk)*1000,
                'gpu_peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
                'gpu_peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,**stages}
            if writer is None:writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
            writer.writerow(row);f.flush();measured.append(row)
            if len(measured)%20==0 or a.n==5:print(json.dumps({'dtype':a.dtype,'mode':a.mode,'k':k,'hit':row['cache_hit'],'compute_ms':round(row['compute_e2e_ms'],3)}),flush=True)
    (a.out/'samples.partial.csv').rename(a.out/'samples.csv')
    # A representative actual feature entry is serialized AFTER timing, not used for lookup.
    disk={}
    if backend.last_entry is not None and a.repetition==0:
        kpts,desc,h,w=backend.last_entry;torch.cuda.synchronize();t=time.perf_counter()
        path=a.out/'representative_map_feature.pt'
        torch.save({'keypoints':kpts.cpu(),'descriptors':desc.cpu(),'network_h':h,'network_w':w,'context':backend.context},path)
        disk={'representative_serialized_bytes':path.stat().st_size,'serialization_sec':time.perf_counter()-t,
              'resident_entry_payload_bytes':kpts.numel()*kpts.element_size()+desc.numel()*desc.element_size(),
              'actual_disk_snapshot_bytes':path.stat().st_size,'persistent_disk_lookup_used':False}
    dump(a.out/'completed.json',{'complete':True,'dtype':a.dtype,'mode':a.mode,'repetition':a.repetition,'n':len(measured),
       'hits':backend.hits,'misses':backend.misses,'peak_cache_entries':backend.cache.peak_entries,
       'peak_cache_payload_bytes':backend.cache.peak_payload_bytes,'cache_evictions':backend.cache.evictions,
       'cache_empty_after_warmup':True,'map_key_uses_received_pixels_only':True,
       'audit_history_unique_keys':len(backend.past_queries),
       'python_index_and_audit_shallow_bytes':sys.getsizeof(backend.cache.entries)+sys.getsizeof(backend.past_queries)+sum(sys.getsizeof(k)+sys.getsizeof(v) for k,v in backend.cache.entries.items())+sum(sys.getsizeof(k) for k in backend.past_queries),
       'storage':disk})

def main():
    a=parse()
    if a.out.exists():raise SystemExit('Existing cache results preserved; choose a new output path')
    try:run(a)
    except Exception as exc:
        traceback.print_exc()
        if a.out.is_dir():dump(a.out/'FAILED.json',{'error':repr(exc),'complete':False,'dtype':a.dtype,'mode':a.mode})
        raise SystemExit(1)

if __name__=='__main__':main()
