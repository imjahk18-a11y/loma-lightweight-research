"""Local-only Phase9 utilities. No Git, installs, downloads or implicit execution."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PATHS=json.loads((ROOT/'configs/paths.json').read_text())
METADATA='Bearing_UAV_90K/c4m_254k_96bc_b15_s100_v3d/metadata/metadata.csv'
METADATA_SHA='f5e3f1ac3943793da33e7dffee4ff81b3eab05c1a32a5c057c3b79767052c3fa'
ZIP=Path(PATHS['dataset']).parent/'Bearing_UAV_90K.zip'
def role_for(city,grid_x):
    if not 0<=grid_x<=14:raise ValueError('Unknown grid coordinate for this90K source')
    if city=='citya':
        return 'train' if grid_x<=7 else 'spatial_buffer' if grid_x<=9 else 'development'
    if city=='cityb':return 'test_locked'
    if city in ['cityc','cityd']:return 'historical_quarantine'
    raise ValueError('Unknown city')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while b:=f.read(2**20):h.update(b)
    return h.hexdigest()


def json_write(path,obj):
    with Path(path).open('x') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def csv_read(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def csv_write(path,rows):
    with Path(path).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def clean(name):
    name=name.removeprefix('./')
    if not name.startswith('Bearing_UAV_90K/') or '..' in Path(name).parts or '\\' in name:
        raise ValueError('Unsafe or unexpected ZIP member')
    return name
