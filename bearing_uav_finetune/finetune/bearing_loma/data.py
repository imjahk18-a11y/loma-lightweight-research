"""Read immutable official ZIP, block-held-out splits with a wide exclusion strip."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
from collections import Counter, defaultdict
import cv2
import numpy as np
from .common import config, DEFAULT, dump

MEMBER = 'Bearing_UAV_90K/c4m_254k_96bc_b15_s100_v3d/metadata/metadata.csv'
CITIES = {'citya': ('Tokyo', '34bc'), 'cityb': ('Taipei', '36bc'),
          'cityc': ('Singapore', '37bc'), 'cityd': ('SF', '38bc')}

def rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))

def write_rows(path, data):
    with Path(path).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

class Archive:
    def __init__(self, path):
        self.z = zipfile.ZipFile(path)
    def image(self, member):
        im = cv2.imdecode(np.frombuffer(self.z.read(member.removeprefix('./')), np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError(f'Image decode failed: {member}')
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    def pair(self, r):
        u = self.image(r['target_path'])
        p = [self.image(r[f'p{i}_path']) for i in range(1, 5)]
        b = np.concatenate([np.concatenate(p[:2], axis=1), np.concatenate(p[2:], axis=1)], axis=0)
        if u.shape != (256,256,3) or b.shape != (512,512,3):
            raise ValueError(f'Unexpected shape: {u.shape}, {b.shape}')
        return u, b

def dhash(im):
    s = cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (9,8))
    out = 0
    for bit in (s[:,1:] > s[:,:-1]).ravel():
        out = (out << 1) | int(bit)
    return out

def prepare(c, out, content_audit=True):
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    z = Archive(c['archive']); raw = z.z.read(MEMBER)
    source = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    names = set(z.z.namelist()); splits = defaultdict(list)
    for idx, orig in enumerate(source):
        r = {k: v.removeprefix('./') if k.endswith('_path') else v for k,v in orig.items()}
        city, code = CITIES[r['target_path'].split('/')[1]]
        paths = [r[k] for k in ['target_path', 'p1_path', 'p2_path', 'p3_path', 'p4_path']]
        assert all(p in names and code in p for p in paths)
        x,y = int(r['block_x']),int(r['block_y'])
        # Entire capture/block group together; original groups have 100 samples each.
        split = 'test' if code in ('37bc','38bc') else ('train' if x <= 7 else 'validation' if x >= 12 else 'buffer')
        splits[split].append(dict(id=r['target_path'], source_row=idx, city=city, city_code=code,
                                  split=split, group=f'{code}:{x}:{y}', **r))
    assert len(source) == 90000
    for part, rs in splits.items():
        assert len({r['id'] for r in rs}) == len(rs)
        assert all(n == 100 for n in Counter(r['group'] for r in rs).values())
        write_rows(out / f'{part}.csv', sorted(rs, key=lambda r:r['id']))
    train, val = splits['train'], splits['validation']
    assert not {r['group'] for r in train} & {r['group'] for r in val}
    for city in ('Tokyo','Taipei'):
        assert max(int(r['block_x']) for r in train if r['city']==city) + 4 < min(int(r['block_x']) for r in val if r['city']==city)
    path_sets = {s:{r[k] for r in splits[s] for k in ['target_path','p1_path','p2_path','p3_path','p4_path']} for s in ('train','validation','test')}
    assert all(not path_sets[a] & path_sets[b] for a,b in [('train','validation'),('train','test'),('validation','test')])
    audit = dict(seed=c['seed'], metadata_member=MEMBER, metadata_sha256=hashlib.sha256(raw).hexdigest(),
                 counts={k:len(v) for k,v in splits.items()}, rule='train block_x<=7; buffer 8..11; validation >=12; ALL 37bc/38bc test',
                 group_definition='city/block_x/block_y; all 100 samples retained together; no temporal order supplied',
                 map_gap_px=768, map_gap_m=192, map_overlap_train_validation=0,
                 warning='No camera geometry: rendered off-footprint visibility cannot be proved absent. Conservative wide spatial gap.',
                 path_overlap=0, exact_content_overlap=None, near_duplicate_candidates=None,
                 geometry_candidates=[n for n in names if any(s in n.lower() for s in ('depth','intrinsic','extrinsic','homogr','.ply','.obj'))])
    # Training cities ONLY: do not decode test images/labels for training or inspection.
    if content_audit:
        digest_sets={}; hashes={}; thumbs={}
        for part in ('train','validation'):
            digests=set(); ph=[]; gray=[]
            for i,p in enumerate(sorted(path_sets[part])):
                payload=z.z.read(p); digests.add(hashlib.sha256(payload).hexdigest())
                if '/uav_' in p:
                    im=z.image(p); ph.append((p,dhash(im))); gray.append(cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(16,16)))
                if i%5000==0: print('content audit',part,i,flush=True)
            digest_sets[part]=digests; hashes[part]=ph; thumbs[part]=gray
        overlaps=digest_sets['train'] & digest_sets['validation']
        audit['exact_content_overlap']=len(overlaps)
        # Hamming<=4 must share >=4 of eight bytes: union lookup has no missed candidates at that radius.
        buckets=defaultdict(set)
        for i,(_,h) in enumerate(hashes['train']):
            for b in range(8): buckets[b,(h>>(8*b))&255].add(i)
        flagged=[]
        for j,(p,h) in enumerate(hashes['validation']):
            cand=set().union(*(buckets[b,(h>>(8*b))&255] for b in range(8)))
            for i in cand:
                if (h^hashes['train'][i][1]).bit_count()<=4:
                    mae=float(np.abs(thumbs['train'][i].astype(float)-thumbs['validation'][j]).mean())
                    if mae<3:
                        flagged.append(dict(train=hashes['train'][i][0], validation=p, thumbnail_mae=mae))
        audit['near_duplicate_candidates']=flagged
        dump(out/'audit.json',audit)
        if overlaps or flagged:
            raise ValueError('Split content leakage candidates require inspection; no training authorized by this manifest')
    audit['manifest_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')}
    dump(out/'audit.json',audit)
    print(json.dumps(audit,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(DEFAULT));p.add_argument('--out',required=True);p.add_argument('--skip-content-audit',action='store_true')
    a=p.parse_args();prepare(config(a.config),a.out,not a.skip_content_audit)
