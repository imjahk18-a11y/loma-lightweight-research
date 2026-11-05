"""Reproduce the Phase10 duplicate-row correction without predictions or GT selection."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'phase9'))
from common import csv_read,csv_write,json_write,sha


def main(out):
    original=csv_read(ROOT/'phase9/data_v2/dev_pilot.csv');full=csv_read(ROOT/'phase9/data_v2/development.csv')
    unique={r['sample_id']:r for r in original};assert len(original)==100 and len(unique)==75
    salt='phase10_unique100_repair_20261103';groups=defaultdict(list)
    for row in full:groups[row['scene_id']].append(row)
    scenes=sorted(groups,key=lambda s:hashlib.sha256((salt+':scene:'+s).encode()).hexdigest())[:25]
    additional=[min((r for r in groups[s] if r['sample_id'] not in unique),
                    key=lambda r:hashlib.sha256((salt+':row:'+r['sample_id']).encode()).hexdigest()) for s in scenes]
    rows=list(unique.values())+additional
    assert len(rows)==len({r['sample_id'] for r in rows})==100
    out.mkdir(parents=True,exist_ok=False)
    csv_write(out/'dev_100.csv',rows);csv_write(out/'supplement25.csv',additional)
    seal=json.loads((ROOT/'phase9/data_v2/seal.json').read_text());seal['manifest_hashes']={f.name:sha(f) for f in out.glob('*.csv')}
    seal['status']='Phase10_corrected_unique100_development_reference_only';json_write(out/'seal.json',seal)
    print('100 unique images,75 scenes; source metadata preserved; fixed SHA256-ID selection')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
