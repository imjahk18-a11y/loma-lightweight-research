"""Local-only LoMa single-heading benchmark. No Git, training, installs or implicit downloads."""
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
import subprocess
import sys
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
PATHS=json.loads((ROOT/'configs/paths.json').read_text())
CFG=json.loads((ROOT/'configs/phase6.json').read_text())
EXPECTED={'loma_B.pt':'3a38824391e22b33bb3e10377c7736243fd8a2fbf1561446e7e133e497c35758',
 'loma_B128.pth':'b509cb295b543e6eae37dea76185e805c4e87ff7e35e0a84cad301be1b5984fc',
 'dad.pth':'7d827844649faf5213ba97e7adb43e16b936dd3d11ab2d0fc0d602c67fae781f',
 'dinov2_vitl14_pretrain.pth':'d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428'}

def dump(path,value):
    with Path(path).open('x') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while b:=f.read(2**20):h.update(b)
    return h.hexdigest()

def source_identity():
    files=[ROOT/'scripts/benchmark.py',ROOT/'scripts/run_matrix.py',ROOT/'configs/phase6.json',ROOT/'configs/paths.json']
    files+=sorted((Path(PATHS['reference_project'])/'imatch').glob('*.py'))
    vendor=Path(PATHS['vismatch_root'])
    files+=sorted((vendor/'third_party/LoMa/src/loma').rglob('*.py'))
    files += [vendor/'im_models/loma.py',vendor/'base_matcher.py',vendor/'utils.py',vendor/'import_sandbox.py']
    return {str(p):sha(p) for p in files}

def parse(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',choices=['full','b128'],required=True)
    ap.add_argument('--dtype',choices=['fp32','bf16','fp16'],required=True)
    ap.add_argument('--condition',required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--kmin',type=int,default=0)
    ap.add_argument('--kmax',type=int,default=5,help='exclusive')
    ap.add_argument('--gpu',default='0')
    ap.add_argument('--repetition',type=int,default=0)
    ap.add_argument('--warmup',type=int,default=10)
    ap.add_argument('--profile',action='store_true')
    ap.add_argument('--fastpath',action='store_true')
    ap.add_argument('--freeze',type=Path)
    ap.add_argument('--execute-final',action='store_true',help='Only after new explicit user approval')
    ap.add_argument('--dry-run',action='store_true')
    a=ap.parse_args(argv)
    if not 0<=a.kmin<a.kmax<=1000:ap.error('Require 0 <= kmin < kmax <= 1000')
    if a.kmax>100 and not(a.freeze and a.execute_final):ap.error('Final k>=100 requires --freeze and --execute-final after explicit authorization')
    if a.warmup<10:ap.error('At least ten warmups required')
    return a

def gpu_check(gpu):
    inv=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,memory.free', '--format=csv,noheader,nounits'],text=True)
    rows=list(csv.reader(inv.splitlines(),skipinitialspace=True))
    selected=[r for r in rows if r[0]==gpu or r[1]==gpu]
    if len(selected)!=1:raise RuntimeError('GPU index/UUID is not unique')
    row=selected[0]
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
    if any(r and r[0].strip()==row[1].strip() for r in csv.reader(processes.splitlines(),skipinitialspace=True)):
        raise RuntimeError('Selected GPU has another compute process; refusing to interfere')
    if float(row[4])>1024 or float(row[5])<20000:raise RuntimeError('Selected GPU is occupied or has <20GB free')
    os.environ['CUDA_VISIBLE_DEVICES']=row[1].strip()
    return {'index':row[0],'uuid':row[1],'name':row[2],'total_mib':float(row[3]),'used_before_mib':float(row[4]),'free_before_mib':float(row[5])}

class Backend:
    def __init__(self,a,torch,np):
        self.a,self.torch,self.np=a,torch,np
        self.flags=[];self.features={};self.profile_rows=[];self.profile_active=False
        self.counters={};self.audit_counts=Counter();self.audit_examples={}
        self.dtype={'fp32':torch.float32,'bf16':torch.bfloat16,'fp16':torch.float16}[a.dtype]
        self.lowp=a.dtype!='fp32'
        self.loaded={}
        t=time.perf_counter()
        previous=torch.hub.load_state_dict_from_url
        def cached(url,*args,**kwargs):
            name=kwargs.get('file_name') or Path(urlparse(url).path).name
            folder=Path(PATHS['new_weights_cache'] if name=='loma_B128.pth' else PATHS['weights_cache'])
            p=folder/name
            if name not in EXPECTED or not p.is_file() or sha(p)!=EXPECTED[name]:
                raise ValueError(f'Unverified or missing official checkpoint: {name}')
            state=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
            self.loaded[name]={'path':str(p),'sha256':EXPECTED[name],'bytes':p.stat().st_size,
                              'tensor_numel_by_dtype':dict(Counter({str(dt):sum(x.numel() for x in state.values() if isinstance(x,torch.Tensor) and x.dtype==dt) for dt in {x.dtype for x in state.values() if isinstance(x,torch.Tensor)}}))}
            return state
        torch.hub.load_state_dict_from_url=cached
        try:
            from vismatch.im_models import loma as wrapper_module
            from vismatch.import_sandbox import ImportSandbox
            self.sandbox=ImportSandbox.get('vismatch.im_models.loma')
            self.wrapper=wrapper_module.LoMaMatcher('cpu',2048,arch='LoMa-B' if a.model=='full' else 'LoMa-B128')
            self.module=wrapper_module
            self.model=self.wrapper.matcher
            name='loma_B.pt' if a.model=='full' else 'loma_B128.pth'
            checkpoint=Path(self.loaded[name]['path'])
            state=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
            # No randomly initialized parameter may survive. Strict also checks buffers.
            incompatible=self.model.load_state_dict(state,strict=True)
            self.keys={'missing_keys':list(incompatible.missing_keys),'unexpected_keys':list(incompatible.unexpected_keys)}
        finally:torch.hub.load_state_dict_from_url=previous
        self.model.float().eval()
        self.model.cfg=replace(self.model.cfg,mp=self.lowp,compile=False)
        with self.sandbox:
            from vismatch.utils import set_device_globals
            set_device_globals('loma',torch.device('cuda:0'),amp_dtype=self.dtype)
            for m in self.model.modules():
                if hasattr(m,'amp'):m.amp=self.lowp
                if hasattr(m,'amp_dtype'):m.amp_dtype=self.dtype
            self.model.to('cuda:0')
        self.wrapper.device='cuda:0'
        # Same float32 preprocessing outside autocast in every condition.
        original_preprocess=self.wrapper.preprocess
        def preprocess(image):
            with torch.autocast('cuda',enabled=False):
                result=original_preprocess(image.float())
            if result[0].dtype!=torch.float32:raise ValueError('Preprocessing changed dtype')
            self.features['preprocess_shape_'+str(len([k for k in self.features if k.startswith('preprocess_shape_')]))]=list(result[0].shape)
            return result
        self.wrapper.preprocess=preprocess
        self._guard_method(self.model._detector,'detect','detector', 'keypoints')
        self._guard_method(self.model._descriptor,'describe_keypoints','descriptor','descriptions')
        self._guard_method(self.model,'forward','matching','scores')
        torch.cuda.synchronize()
        params=sum(p.numel() for p in self.model.parameters())
        expected=341523567 if a.model=='full' else 31784303
        if params!=expected:raise ValueError(f'Parameter count differs: {params}')
        self.metadata={'model':a.model,'precision':a.dtype,'precision_label':CFG['precision_labels'][a.dtype],
          'parameters':params,'parameter_dtypes':list({str(p.dtype) for p in self.model.parameters()}),
          'descriptor_arch':self.model.cfg.descriptor,'input_dim':self.model.cfg.input_dim,
          'detector_type':type(self.model._detector).__name__,
          'descriptor_type':type(self.model._descriptor).__name__,
          'has_dinov2':any('dinov2' in n for n,_ in self.model.named_parameters()),
          'checkpoint':self.loaded[name],'loaded_files':self.loaded,'strict_keys':self.keys,
          'initialization_sec':time.perf_counter()-t,
          'initialized_allocated_mib':torch.cuda.memory_allocated()/2**20,
          'initialized_reserved_mib':torch.cuda.memory_reserved()/2**20,
          'cfg_mp':self.model.cfg.mp,'instance_amp_dtype':str(self.dtype),'pretrained_loaded':True}

    def _guard_method(self,obj,attribute,label,key):
        original=getattr(obj,attribute)
        def guarded(*args,**kwargs):
            index=self.counters.get(label,0);self.counters[label]=index+1
            name=label+str(index) if label!='matching' else label
            if self.profile_active:
                with self.stage(name):result=original(*args,**kwargs)
            else:result=original(*args,**kwargs)
            tensor=result[key]
            self.flags.append((name,self.torch.isfinite(tensor).all()))
            self.features[name+'_shape']=list(tensor.shape)
            self.features[name+'_dtype']=str(tensor.dtype)
            return result
        setattr(obj,attribute,guarded)

    @contextmanager
    def stage(self,label):
        torch=self.torch
        torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        t=time.perf_counter();start.record()
        try:yield
        finally:
            end.record();torch.cuda.synchronize()
            self.profile_rows.append({'stage':label,'wall_ms':(time.perf_counter()-t)*1000,'cuda_event_ms':start.elapsed_time(end)})

    @contextmanager
    def dtype_probe(self):
        handles=[]
        def hook(name):
            def check(module,args,result):
                if isinstance(result,self.torch.Tensor) and result.is_floating_point():
                    dt=str(result.dtype);self.audit_counts[dt]+=1
                    category='detector' if name.startswith('_detector.') else 'descriptor' if name.startswith('_descriptor.') else 'matcher'
                    self.audit_examples.setdefault(category,{})[dt]=self.audit_examples.setdefault(category,{}).get(dt,0)+1
                    if result.dtype!=self.dtype:raise ValueError(f'Unexpected Conv/Linear compute dtype {name}: {result.dtype}, wanted {self.dtype}')
            return check
        for name,m in self.model.named_modules():
            if isinstance(m,(self.torch.nn.Conv2d,self.torch.nn.Linear)):
                handles.append(m.register_forward_hook(hook(name)))
        try:yield
        finally:
            for h in handles:h.remove()

    def finish_probe(self):
        if any(not self.audit_examples.get(k) for k in ['detector','descriptor','matcher']):raise ValueError('Compute dtype probe missed a component')
        return {'expected_compute_dtype':str(self.dtype),'conv_linear_observations':dict(self.audit_counts),
                'observations_by_component':self.audit_examples,'fp32_stability_operations_expected':True,
                'all_master_parameters_fp32':all(p.dtype==self.torch.float32 for p in self.model.parameters())}

    def check_finite(self):
        for name,ok in self.flags:
            if not bool(ok.item()):raise FloatingPointError(f'NaN/Inf in {name}; precision condition failed')

    def infer(self,uav_rgb,block_rgb,cv_seed):
        # GT coordinates and heading cannot enter this function.
        torch,np=self.torch,self.np
        from imatch.geometry import magsac,pose_from_homography
        import cv2
        self.flags=[];self.features={};self.counters={};self.profile_rows=[]
        tensor=lambda im:torch.from_numpy(im).permute(2,0,1).float()/255.
        if self.profile_active:
            with self.stage('cpu_tensor_conversion'):t0,t1=tensor(uav_rgb),tensor(block_rgb)
            # Only profiling separates this operation out of BaseMatcher.forward.
            # Normal headline timing retains the unmodified reference wrapper path.
            with self.stage('host_to_device'):t0,t1=t0.to('cuda:0'),t1.to('cuda:0')
        else:t0,t1=tensor(uav_rgb),tensor(block_rgb)
        with torch.inference_mode(),torch.autocast('cuda',dtype=self.dtype if self.lowp else torch.float16,enabled=self.lowp):
            if self.a.fastpath:
                raw=self.wrapper._forward(t0.to('cuda:0'),t1.to('cuda:0'))
                # rescale_coords can already have returned NumPy coordinates.
                # The reference BaseMatcher accepts either NumPy or tensors.
                def points(value):
                    return value.float().cpu().numpy() if isinstance(value,torch.Tensor) else np.asarray(value,np.float32)
                p0,p1=points(raw[0]),points(raw[1])
                valid=((p0>=0)&(p0<[uav_rgb.shape[1],uav_rgb.shape[0]])&(p1>=0)&(p1<[block_rgb.shape[1],block_rgb.shape[0]])).all(1)
                p0,p1=p0[valid],p1[valid]
            else:
                result=self.wrapper(t0,t1)
                p0,p1=result['matched_kpts0'],result['matched_kpts1']
        p0,p1=np.asarray(p0,np.float32).reshape(-1,2),np.asarray(p1,np.float32).reshape(-1,2)
        if p0.shape!=p1.shape or not(np.isfinite(p0).all() and np.isfinite(p1).all()):raise FloatingPointError('Invalid correspondence output')
        cv2.setRNGSeed(cv_seed)
        t=time.perf_counter();_,_,H,inliers=magsac(p0,p1);geometry_ms=(time.perf_counter()-t)*1000
        pose=pose_from_homography(H,1.,0.,[uav_rgb.shape[1]/2,uav_rgb.shape[0]/2]) if H is not None and inliers.sum()>=4 else None
        if pose and not np.isfinite([pose['px'],pose['py'],pose['head']]).all():raise FloatingPointError('Invalid pose')
        self.features['matched_points_sha256']=hashlib.sha256(p0.tobytes()+p1.tobytes()).hexdigest()
        return {'pose':pose,'n_match':len(p0),'n_inl':int(inliers.sum()),'geometry_ms':geometry_ms,
                'matched_sha256':self.features['matched_points_sha256']}

    @contextmanager
    def profiling(self):
        import vismatch.base_matcher as base
        self.profile_active=True
        old_ransac=self.wrapper.compute_ransac
        old_numpy=base.to_numpy
        def ransac(*args,**kwargs):
            t=time.perf_counter();result=old_ransac(*args,**kwargs)
            self.profile_rows.append({'stage':'internal_magsac','wall_ms':(time.perf_counter()-t)*1000,'cuda_event_ms':None})
            return result
        def to_numpy(value):
            t=time.perf_counter();result=old_numpy(value)
            size=value.numel()*value.element_size() if isinstance(value,self.torch.Tensor) else 0
            self.profile_rows.append({'stage':'device_to_host','wall_ms':(time.perf_counter()-t)*1000,'cuda_event_ms':None,'bytes':size})
            return result
        self.wrapper.compute_ransac=ransac;base.to_numpy=to_numpy
        # DINO is nested in descriptor; report separately, never sum twice.
        dino=[m for m in self.model.modules() if type(m).__name__=='FrozenDINOv2']
        dino_old=[]
        for m in dino:
            original=m.forward
            def timed(*args,_fn=original,**kwargs):
                with self.stage('dinov2_nested'):return _fn(*args,**kwargs)
            m.forward=timed;dino_old.append((m,original))
        try:yield
        finally:
            self.profile_active=False;self.wrapper.compute_ransac=old_ransac;base.to_numpy=old_numpy
            for m,fn in dino_old:m.forward=fn

def run(a):
    a.out.mkdir(parents=True,exist_ok=False)
    gpu=gpu_check(a.gpu)
    import cv2
    import numpy as np
    import torch
    sys.path.insert(0,PATHS['reference_project'])
    from imatch import geometry
    from imatch.metrics import errors
    if not torch.cuda.is_available():raise RuntimeError('CUDA PyTorch not available')
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    geometry.set_ransac_px(3.)
    data=Path(PATHS['dataset'])
    seal=json.loads((Path(PATHS['reference_experiment'])/'method_b_dataset.json').read_text())
    for name,digest in seal['manifest_hashes'].items():
        if sha(data/name)!=digest:raise ValueError('Dataset manifest changed')
    with (data/'samples.csv').open() as f: samples=list(csv.DictReader(f))
    if [int(s['k']) for s in samples]!=list(range(1000)) or any(s['set']!='3d_ho37bc' for s in samples):raise ValueError('Dataset identity differs')
    selected=[s for s in samples if a.kmin<=int(s['k'])<a.kmax]
    image_hashes=json.loads((data/'export_provenance.json').read_text())['exported_image_sha256']
    for s in selected+samples[:5]:
        for kind in ['uav','block']:
            name=f"3d_ho37bc/k{int(s['k']):03d}_{kind}.jpg"
            if sha(data/name)!=image_hashes[name]:raise ValueError('Selected input image changed')
    identity=source_identity()
    if a.freeze:
        freeze=json.loads(a.freeze.read_text())
        if freeze['source_hashes']!=identity or freeze['protocol']!=CFG:raise ValueError('Code/protocol differs from frozen development setup')
    dump(a.out/'environment.json',{'gpu':gpu,'torch':torch.__version__,'torch_cuda':torch.version.cuda,
        'cuda_name':torch.cuda.get_device_name(0),'numpy':np.__version__,'opencv':cv2.__version__,
        'python':sys.version,'executable':sys.executable,'tf32':False,'threads':4,'batch':1})
    def seed(k):
        value=CFG['seed']+k;random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value);cv2.setRNGSeed(value)
    def images(k):
        result=[]
        for kind,size in [('uav',256),('block',512)]:
            bgr=cv2.imread(str(data/'3d_ho37bc'/f'k{k:03d}_{kind}.jpg'))
            if bgr is None or bgr.shape!=(size,size,3):raise ValueError('Image shape/decode mismatch')
            result.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        return result
    seed(0)
    backend=Backend(a,torch,np)
    dump(a.out/'model.json',backend.metadata)
    probe_images=images(0)
    with backend.dtype_probe():
        backend.infer(*probe_images,CFG['seed'])
        torch.cuda.synchronize();backend.check_finite()
    dump(a.out/'precision_audit.json',backend.finish_probe())
    dump(a.out/'feature_audit.json',backend.features)
    t=time.perf_counter()
    for i in range(a.warmup):
        k=i%5;seed(k);backend.infer(*images(k),CFG['seed']+k)
        torch.cuda.synchronize();backend.check_finite()
    dump(a.out/'warmup.json',{'n':a.warmup,'k':[i%5 for i in range(a.warmup)],'seconds':time.perf_counter()-t,'excluded_from_measurement':True})
    dump(a.out/'provenance.json',{'condition':a.condition,'model':a.model,'dtype':a.dtype,'fastpath':a.fastpath,
       'kmin':a.kmin,'kmax_exclusive':a.kmax,'repetition':a.repetition,'protocol':CFG,
       'source_hashes':identity,'samples_sha256':sha(data/'samples.csv'),'weights':backend.loaded,
       'gt_heading_used_for_inference':False,'timing_note':CFG['timing']})
    measured=[]
    with (a.out/'samples.partial.csv').open('x',newline='') as f:
        writer=None
        for s in selected:
            k=int(s['k']);seed(k);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            begin=time.perf_counter();uav,block=images(k);compute=time.perf_counter()
            result=backend.infer(uav,block,CFG['seed']+k)
            torch.cuda.synchronize();end=time.perf_counter()
            backend.check_finite()
            pose=result['pose'];px=pose['px'] if pose else np.nan;py=pose['py'] if pose else np.nan
            err,fail=errors([px],[py],[float(s['x_norm'])],[float(s['y_norm'])])
            row={'condition':a.condition,'model':a.model,'dtype':a.dtype,'fastpath':a.fastpath,
                 'repetition':a.repetition,'set':'3d_ho37bc','city':'Singapore','k':k,
                 'gt_x':s['x_norm'],'gt_y':s['y_norm'],'gt_theta':s['theta'],
                 'pred_x':px,'pred_y':py,'pred_theta':pose['head'] if pose else np.nan,
                 'n_match':result['n_match'],'n_inl':result['n_inl'],'position_error_m':float(err[0]),
                 'success_10m':bool(err[0]<10),'pipeline_failure':bool(fail[0]),
                 'status':'ok' if pose else 'no_homography','angle':0,'scale':1,'magsac_threshold':3,
                 'compute_e2e_ms':(end-compute)*1000,'disk_e2e_ms':(end-begin)*1000,'io_ms':(compute-begin)*1000,
                 'outer_geometry_ms':result['geometry_ms'],'gpu_peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
                 'gpu_peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,'matched_sha256':result['matched_sha256']}
            if writer is None:writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
            writer.writerow(row);f.flush();measured.append(row)
            if len(measured)%20==0 or a.kmax-a.kmin<=5:print(json.dumps({'condition':a.condition,'rep':a.repetition,'k':k,'compute_ms':round(row['compute_e2e_ms'],3),'inliers':row['n_inl'],'error_m':round(row['position_error_m'],3)}),flush=True)
    (a.out/'samples.partial.csv').rename(a.out/'samples.csv')
    if a.profile:
        with (a.out/'profile.csv').open('x',newline='') as f:
            fields=['k','stage','wall_ms','cuda_event_ms','bytes'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            with backend.profiling():
                for s in selected:
                    k=int(s['k']);seed(k);backend.infer(*images(k),CFG['seed']+k);torch.cuda.synchronize();backend.check_finite()
                    for record in backend.profile_rows:writer.writerow({'k':k,**record})
                    f.flush()
    dump(a.out/'completed.json',{'condition':a.condition,'kmin':a.kmin,'kmax_exclusive':a.kmax,'n':len(measured),
       'valid_pose_count':sum(r['status']=='ok' for r in measured),'precision_probe_passed':True,'complete':True})

def main():
    a=parse()
    if a.dry_run:
        print(json.dumps({**vars(a),'out':str(a.out),'freeze':str(a.freeze) if a.freeze else None,'protocol':CFG},ensure_ascii=False,indent=2));return
    if a.out.exists():raise SystemExit('Output already exists; use a new path. No existing output modified.')
    try:run(a)
    except Exception as exc:
        traceback.print_exc()
        if a.out.is_dir() and not (a.out/'FAILED.json').exists():
            dump(a.out/'FAILED.json',{'condition':a.condition,'error':repr(exc),'complete':False})
        raise SystemExit(1)

if __name__=='__main__':main()
