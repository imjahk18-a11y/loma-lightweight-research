"""Download only the official, hash-pinned B128 checkpoint into this local study."""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://github.com/davnords/storage/releases/download/loma/loma_B128.pth'
SHA = 'b509cb295b543e6eae37dea76185e805c4e87ff7e35e0a84cad301be1b5984fc'
SIZE = 127498077

def main():
    folder = ROOT/'assets/weights'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/'loma_B128.pth'
    if not target.exists():
        partial = folder/'loma_B128.pth.partial'
        req = urllib.request.Request(URL, headers={'User-Agent':'LoMa-local-benchmark'})
        with urllib.request.urlopen(req, timeout=120) as response, partial.open('xb') as out:
            while chunk := response.read(2**20):
                out.write(chunk)
        if partial.stat().st_size != SIZE or hashlib.sha256(partial.read_bytes()).hexdigest() != SHA:
            raise ValueError('Official checkpoint size/hash mismatch; no replacement permitted')
        partial.rename(target)
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if target.stat().st_size != SIZE or actual != SHA:
        raise ValueError('Existing local B128 checkpoint is not the pinned official file')
    result={'url':URL, 'path':str(target), 'bytes':SIZE, 'sha256':actual,
            'download_verified':True, 'pretrained_model_loaded':False}
    with (ROOT/'analysis/b128_download.json').open('x') as out:
        json.dump(result,out,indent=2);out.write('\n')
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    main()
