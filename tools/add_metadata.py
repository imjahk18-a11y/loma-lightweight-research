"""Add only three authorized Singapore reconstruction manifests; no external code."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from export_archive import ROOT,SECRETS,sha,write_csv,write_json


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--singapore-data',required=True,type=Path)
    a=ap.parse_args();base=a.singapore_data.resolve()
    bindings=json.loads((ROOT/'.export-audit/path_bindings_original.json').read_text())
    rows=[];before={}
    for name in ['samples.csv','source_mapping.csv','export_provenance.json']:
        src=base/name;raw=src.read_bytes();text=raw.decode();h=sha(src);before[str(src)]=h
        assert not any(pattern.search(text) for pattern in SECRETS.values())
        for old,token in bindings.items():text=text.replace(old,token)
        text=re.sub(r'\blinuxserver\d+\b','research-host',text)
        text=re.sub(r'GPU-[0-9a-fA-F]{8}-[0-9a-fA-F-]{20,}','GPU-REDACTED',text)
        dest=ROOT/'datasets/singapore'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as f:f.write(text.encode())
        rows.append({'source_relative_path':f'external_dataset_metadata/{name}',
                     'export_relative_path':str(dest.relative_to(ROOT)), 'source_bytes':len(raw),'source_sha256':h,
                     'export_bytes':dest.stat().st_size,'export_sha256':sha(dest),
                     'transformation':'none' if raw==dest.read_bytes() else 'path/host/GPU-UUID redaction only'})
    write_csv(ROOT/'provenance/external_metadata.csv',rows,list(rows[0]))
    write_json(ROOT/'.export-audit/external_before.json',before)
    print('Added3 authorized reconstruction metadata files; no images/code copied')


if __name__=='__main__':main()
