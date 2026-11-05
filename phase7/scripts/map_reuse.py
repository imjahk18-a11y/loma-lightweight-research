"""Inspect image identity and causal reuse without GT positions/headings or navigation claims."""
import csv
import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark import PATHS,dump

def lru_trace(keys,capacity):
    cache=OrderedDict();rows=[]
    for index,key in enumerate(keys):
        hit=key in cache
        if hit:cache.move_to_end(key)
        else:
            cache[key]=index
            if len(cache)>capacity:cache.popitem(last=False)
        rows.append({'sequence_index':index,'cache_hit':hit,'entries_after':len(cache)})
    return rows

def main():
    import cv2
    data=Path(PATHS['dataset']);records=[]
    for k in range(1000):
        pixels={}
        for kind in ['uav','block']:
            image=cv2.imread(str(data/'3d_ho37bc'/f'k{k:03d}_{kind}.jpg'))
            if image is None:raise ValueError('Missing image')
            rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            pixels[kind]=hashlib.sha256(rgb.tobytes()).hexdigest()
        records.append({'k':k,'uav_pixel_sha256':pixels['uav'],'map_pixel_sha256':pixels['block']})
    out=ROOT/'phase7/analysis'
    with (out/'map_identity_manifest.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    report={'dataset':'T1 reconstructed Singapore','order':'original k order, random evaluation identities; no time-contiguous flight trace available',
       'ground_truth_coordinates_or_heading_read':False,'gpu_inference_run':False,'navigation_hit_rate_claim':False}
    for name,part in [('development_k0_99',records[:100]),('all_1000_identity_audit_only',records)]:
        keys=[r['map_pixel_sha256'] for r in part];trace=lru_trace(keys,64)
        report[name]={'n_queries':len(part),'unique_uav_images':len({r['uav_pixel_sha256'] for r in part}),
            'unique_map_pixel_images':len(set(keys)),'repeated_map_queries_unbounded':len(keys)-len(set(keys)),
            'causal_lru64_hits':sum(r['cache_hit'] for r in trace),
            'causal_lru64_hit_pct':100*sum(r['cache_hit'] for r in trace)/len(trace),
            'first_request_cache_empty':True,'future_keys_prefetched':False,
            'interpretation':'Identity/reuse count under supplied GT-block T1 requests; NOT real navigation hit rate'}
    dump(out/'map_reuse.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
