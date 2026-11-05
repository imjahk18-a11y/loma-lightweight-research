"""Decode ONLY the selected5 development pairs, twice; never infer with a model."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
import json
from pathlib import Path
from common import json_write
from dataset import Dataset


def run(folder,out):
    data=Dataset(folder/'dev_smoke.csv','development');checks=[]
    try:
        for row in data.rows:
            a,b,identity=data.images(row);aa,bb,second=data.images(row)
            assert a.shape==aa.shape==(256,256,3) and b.shape==bb.shape==(512,512,3)
            assert a.dtype.name==b.dtype.name=='uint8' and identity==second
            sidecar=json.loads(data.z.read(row['target_path'].removesuffix('.jpg')+'.json'))
            assert sidecar['width_pixel']==sidecar['height_pixel']==256
            assert sidecar['width_meter']==sidecar['height_meter']==64
            assert sidecar['latm_per_pixel']==sidecar['lngm_per_pixel']==.25
            checks.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],
                           'UAV_shape':list(a.shape),'map_shape':list(b.shape),'meters_per_pixel':.25,**identity})
    finally:data.close()
    refused=[]
    for name in ['test_locked','historical_quarantine','train','spatial_buffer']:
        try:
            wrong=Dataset(folder/f'{name}.csv','development');wrong.close()
        except ValueError:refused.append(name)
        else:raise AssertionError('Role guard failed')
    json_write(out,{'passed':True,'CPU_decode_pairs':len(checks),'same_pixel_hashes_on_repeat':True,
                    'refused_roles':refused,'checks':checks,'images_written':0,'model_inference_executed':False})
    print('CPU5pair decode/hash/role validation passed; no images exported or models run')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.folder,a.out)
