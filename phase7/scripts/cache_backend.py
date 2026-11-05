"""Process-local map feature memoization; reference wrapper and geometry stay unchanged."""
import hashlib
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark import Backend,source_identity,sha
from feature_lru import FeatureLRU,cache_key

POLICY=json.loads((ROOT/'phase7/cache_protocol.json').read_text())

class CachedBackend(Backend):
    def __init__(self,a,torch,np):
        super().__init__(a,torch,np)
        self.cache=FeatureLRU(POLICY['capacity_entries'],POLICY['capacity_payload_bytes'])
        self.mode='uncached';self.events=[];self.feature_calls={};self.last_entry=None
        self.past_queries=set();self.requests=0;self.hits=0;self.misses=0
        self.context={'weights':{k:v['sha256'] for k,v in self.loaded.items()},'precision':a.dtype,
            'reference_source_hashes':source_identity(),'cache_implementation_sha256':sha(__file__),
            'lru_implementation_sha256':sha(Path(__file__).with_name('feature_lru.py')),
            'policy_sha256':sha(ROOT/'phase7/cache_protocol.json'),'torch':str(torch.__version__),
            'preprocess':'RGB uint8 to float32/255, resize divisor14, antialias, no augmentation',
            'max_keypoints':2048,'model_eval':not self.model.training}
        if self.model.training:raise ValueError('Only deterministic eval-mode image features can be cached')
        self.context_digest=hashlib.sha256(json.dumps(self.context,sort_keys=True).encode()).hexdigest()
        self._events_on(self.model._detector,'detect','detector')
        self._events_on(self.model._descriptor,'describe_keypoints','descriptor')
        self._events_on(self.model,'forward','matching')
        original=self.model.detect_and_describe
        def image_features(image,num_keypoints=None):
            index=self.image_index;self.image_index+=1
            if index==0:return original(image,num_keypoints)
            if index!=1:raise ValueError('Expected exactly UAV then map feature extraction')
            if self.mode=='uncached':return original(image,num_keypoints)
            entry=self.cache.get(self.current_key)
            if entry is not None:
                if self.current_key not in self.past_queries:raise ValueError('Noncausal cache hit')
                self.query_hit=True;self.hits+=1;self.last_entry=entry
                kpts,desc,h,w=entry
                self.flags.extend([('cached_map_keypoints',self.torch.isfinite(kpts).all()),
                                   ('cached_map_descriptors',self.torch.isfinite(desc).all())])
                return entry
            self.misses+=1
            event0=torch.cuda.Event(enable_timing=True);event1=torch.cuda.Event(enable_timing=True)
            event0.record();value=original(image,num_keypoints);event1.record()
            self.events.append(('map_feature_build',event0,event1))
            kpts,desc,h,w=value
            event0=torch.cuda.Event(enable_timing=True);event1=torch.cuda.Event(enable_timing=True)
            event0.record();entry=(kpts.detach().clone(),desc.detach().clone(),h,w);event1.record()
            self.events.append(('cache_clone_store',event0,event1))
            size=entry[0].numel()*entry[0].element_size()+entry[1].numel()*entry[1].element_size()
            if not self.cache.put(self.current_key,entry,size):raise ValueError('Entry exceeds cache policy')
            self.last_entry=entry
            return entry
        self.model.detect_and_describe=image_features

    def _events_on(self,obj,name,label):
        original=getattr(obj,name)
        def timed(*args,**kwargs):
            index=self.feature_calls.get(label,0);self.feature_calls[label]=index+1
            stage=label if label=='matching' else ('uav_' if index==0 else 'map_')+label
            start=self.torch.cuda.Event(enable_timing=True);end=self.torch.cuda.Event(enable_timing=True)
            start.record();result=original(*args,**kwargs);end.record()
            self.events.append((stage,start,end));return result
        setattr(obj,name,timed)

    def reset(self,mode):
        if mode not in POLICY['workloads']:raise ValueError('Unknown cache workload')
        self.mode=mode;self.cache=FeatureLRU(POLICY['capacity_entries'],POLICY['capacity_payload_bytes'])
        self.last_entry=None;self.past_queries=set();self.requests=self.hits=self.misses=0

    def infer(self,uav_rgb,block_rgb,cv_seed):
        self.events=[];self.feature_calls={};self.image_index=0;self.query_hit=False;self.key_ms=0.
        if self.mode!='uncached':
            if self.mode=='cold':self.cache.clear();self.last_entry=None
            t=time.perf_counter()
            self.current_key=cache_key(self.context_digest,block_rgb.shape,block_rgb.tobytes())
            self.key_ms=(time.perf_counter()-t)*1000
        result=super().infer(uav_rgb,block_rgb,cv_seed)
        if self.image_index!=2:raise ValueError('Unexpected feature extraction call order')
        self.requests+=1
        if self.mode!='uncached':self.past_queries.add(self.current_key)
        return result

    def timing_details(self):
        # Caller synchronizes before reading; never force extra synchronization in stage wrappers.
        result={'uav_detector_gpu_ms':0.,'uav_descriptor_gpu_ms':0.,'map_detector_gpu_ms':0.,'map_descriptor_gpu_ms':0.,
                'matching_gpu_ms':0.,'map_feature_build_gpu_ms':0.,'cache_clone_store_gpu_ms':0.}
        for label,start,end in self.events:
            field=label+'_gpu_ms'
            result[field]=result.get(field,0.)+start.elapsed_time(end)
        result.update(cache_hit=self.query_hit,cache_entries=len(self.cache),cache_payload_bytes=self.cache.payload_bytes,
                      cache_evictions=self.cache.evictions,key_hash_cpu_ms=self.key_ms)
        return result
