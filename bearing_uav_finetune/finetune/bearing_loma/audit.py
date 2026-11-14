"""Reproducible local environment/assets/source audit (no test image decoding)."""
import argparse
import csv
import io
import importlib.metadata as md
import json
from pathlib import Path
import platform
import shutil
import subprocess
import zipfile
from collections import Counter
import torch
from .common import config, DEFAULT, ROOT, dump, sha

def command(args):
    r=subprocess.run(args,capture_output=True,text=True)
    return dict(command=args,returncode=r.returncode,stdout=r.stdout.strip(),stderr=r.stderr.strip())

def main(c,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    packages={}
    for name in ('torch','torchvision','numpy','scipy','opencv-python','opencv-python-headless','pillow','timm','einops','vismatch','lomatch','tyro'):
        try:packages[name]=md.version(name)
        except md.PackageNotFoundError:packages[name]='not installed'
    env=dict(python=platform.python_version(),executable=__import__('sys').executable,packages=packages,
             torch_cuda_runtime=torch.version.cuda,cuda_available=torch.cuda.is_available(),cuda_device_count=torch.cuda.device_count(),
             devices=[dict(name=torch.cuda.get_device_name(i),vram_bytes=torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())],
             nvidia_smi=command(['nvidia-smi']),pci=command(['lspci']),disk=dict(zip(('total','used','free'),shutil.disk_usage(ROOT))))
    dump(out/'environment.json',env)
    sources={}
    for name,path,url in [('LoMa-train','third_party/LoMa-train','https://github.com/davnords/LoMa'),('vismatch-audit','third_party/vismatch-audit','https://github.com/gmberton/vismatch')]:
        p=ROOT/path
        sources[name]=dict(url=url,commit=command(['git','-C',str(p),'rev-parse','HEAD'])['stdout'],
                           files={str(f.relative_to(p)):sha(f) for f in sorted(p.rglob('*.py')) if '.git' not in f.parts})
    sources['Bearing-UAV']=dict(url='https://github.com/liukejia121/bearinguav',upstream_HEAD_observed='d16e558a14bd0a9142c6901793fe6a6813e4e954',
                               local_source='/home/gpu_02/loma-week2-20261110/vendor/bearinguav-main',
                               local_snapshot_commit='unknown; ZIP without git history; do not equate to upstream HEAD',
                               dataset_url='https://huggingface.co/datasets/HaoyZhou/bearinguav/tree/main')
    dump(out/'sources.json',sources)
    z=zipfile.ZipFile(c['archive']);names=z.namelist();member='Bearing_UAV_90K/c4m_254k_96bc_b15_s100_v3d/metadata/metadata.csv'
    metadata=z.read(member);rr=list(csv.DictReader(io.StringIO(metadata.decode('utf-8-sig'))))
    keys=Counter();examples={}
    for p in names:
        if p.endswith('_v3d.json') and ('/citya/' in p or '/cityb/' in p):
            obj=json.loads(z.read(p));keys.update(obj.keys())
            if '/citya/' in p and 'Tokyo' not in examples:examples['Tokyo']=dict(path=p,content=obj)
            if '/cityb/' in p and 'Taipei' not in examples:examples['Taipei']=dict(path=p,content=obj)
    assets=dict(archive=c['archive'],archive_bytes=Path(c['archive']).stat().st_size,archive_sha256=sha(c['archive']),
                entries=len(names),metadata_fields=list(rr[0]),n_rows=len(rr),train_city_json_key_counts=dict(keys),json_examples=examples,
                geometry_candidates=[p for p in names if any(x in p.lower() for x in ('depth','intrinsic','extrinsic','homogr','.ply','.obj','.mp4','.avi'))],
                camera_note='Georeferencing resolution, lat/lng, alt and image bounds supplied; no calibrated K/R/t or per-pixel depth/correspondences found.',
                weights={p.name:dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(Path(c['weights_dir']).glob('*')) if p.is_file()},
                applicable_AGENTS='none at /AGENTS.md, /home/AGENTS.md, /home/gpu_02/AGENTS.md or inside project (excluding audit dependencies)')
    dump(out/'assets.json',assets)
    (out/'pip-freeze.txt').write_text(command([__import__('sys').executable,'-m','pip','freeze'])['stdout']+'\n')
    print(json.dumps(env,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(DEFAULT));p.add_argument('--out',required=True);a=p.parse_args();main(config(a.config),a.out)
