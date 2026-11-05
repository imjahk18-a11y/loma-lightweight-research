"""Phase11 missing factorial cell inference; read-only pilot, no training."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
import csv
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'phase9'))
from common import PATHS,sha,json_write
from dataset import Dataset
import backend
import run_settings


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=['full','b128'],default='b128');p.add_argument('--condition',required=True)
    p.add_argument('--keypoints',type=int,default=2048);p.add_argument('--threshold',type=float,default=.1)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--gpu',default='0');p.add_argument('--profile',action='store_true')
    a=p.parse_args();a.dtype='fp32';a.fastpath=False;a.warmup=10;a.repetitions=5
    if a.keypoints!=2048 and a.threshold!=.1:raise ValueError('One variable at a time')
    if a.checkpoint and (a.model!='b128' or a.keypoints!=2048 or a.threshold!=.15):raise ValueError('Phase11 new measurement is only pilot N2048 threshold0.15')
    data=Dataset(a.manifest,'development')
    if len(data.rows) not in [5,100]:raise ValueError('Only frozen5/100 pairs')
    if len({r['sample_id'] for r in data.rows})!=len(data.rows):raise ValueError('Repeated sample IDs are not independent images')
    expected=ROOT/'phase9/data_v2/dev_smoke.csv' if len(data.rows)==5 else ROOT/'phase10/data_unique100/dev_100.csv'
    if a.manifest.resolve()!=expected.resolve():raise ValueError('Use the sealed unique Phase10 development cohort')
    original=backend.DiagnosticBackend;instances=[]
    class SelectedBackend(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if a.checkpoint:
                torch=self.torch
                state=torch.load(a.checkpoint,map_location='cpu',weights_only=True,mmap=True)
                before=torch.load(PATHS['new_weights_cache']+'/loma_B128.pth',map_location='cpu',weights_only=True,mmap=True)
                if set(state)!=set(before):raise ValueError('Pilot state keys differ')
                changed=[n for n in state if not torch.equal(state[n],before[n])]
                if not changed or any(not n.startswith('transformers.') for n in changed):raise ValueError('Pilot changed frozen module or has no update')
                incompatible=self.model.load_state_dict(state,strict=True);self.model.eval()
                self.metadata.update(active_checkpoint=str(a.checkpoint),active_checkpoint_sha256=sha(a.checkpoint),
                                     active_checkpoint_bytes=a.checkpoint.stat().st_size,changed_state_tensors=len(changed),
                                     pilot_missing=incompatible.missing_keys,pilot_unexpected=incompatible.unexpected_keys,
                                     Teacher_used_in_Student_inference=False)
            instances.append(self)
    backend.DiagnosticBackend=SelectedBackend
    try:
        run_settings.execute(a,data)
        active=instances[0]
        json_write(a.out/'phase11_feature_audit.json',active.features)
        if a.profile:
            import cv2
            import torch
            import imatch.geometry as geometry
            original_magsac=geometry.magsac
            def timed_magsac(*args,**kwargs):
                start=time.perf_counter();r=original_magsac(*args,**kwargs)
                active.profile_rows.append({'stage':'outer_magsac','wall_ms':1000*(time.perf_counter()-start),'cuda_event_ms':None})
                return r
            geometry.magsac=timed_magsac
            try:
                with (a.out/'profile.csv').open('x',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=['sample_id','stage','wall_ms','cuda_event_ms','bytes']);writer.writeheader()
                    with active.profiling():
                        for row in data.rows:
                            im0,im1,_=data.images(row)
                            seed=20261103+int(row['row']);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);cv2.setRNGSeed(seed)
                            active.infer(im0,im1,seed);torch.cuda.synchronize();active.check_finite()
                            for record in active.profile_rows:writer.writerow({'sample_id':row['sample_id'],**record})
            finally:geometry.magsac=original_magsac
        json_write(a.out/'phase11_completed.json',{'complete':True,'unique_n':len(data.rows),'profiling_separate_from_latency':a.profile,
                        'checkpoint':str(a.checkpoint) if a.checkpoint else 'official_pretrained','GT_heading_input':False,
                        'source_sha256':sha(Path(__file__))})
    except BaseException as exc:
        if a.out.is_dir() and not(a.out/'phase11_FAILED.json').exists():json_write(a.out/'phase11_FAILED.json',{'error':repr(exc)})
        raise
    finally:data.close();backend.DiagnosticBackend=original


if __name__=='__main__':main()
