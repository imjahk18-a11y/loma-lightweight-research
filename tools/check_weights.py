"""Read-only official checkpoint integrity check; no torch load or downloads."""
import argparse
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--full-cache',type=Path,required=True);p.add_argument('--b128-cache',type=Path,required=True)
    a=p.parse_args();spec=json.loads((ROOT/'configs/weights.expected.json').read_text())
    results=[]
    for name,record in spec.items():
        path=(a.b128_cache if name=='loma_B128.pth' else a.full_cache)/name
        if not path.is_file():raise FileNotFoundError(f'Missing {name}; use official URL in configs/weights.expected.json')
        with path.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
        assert h==record['sha256'],f'Wrong checkpoint: {name}'
        results.append({'file':name,'bytes':path.stat().st_size,'sha256_verified':True})
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
