"""Recreate eight review images locally from original ZIP, without Teacher/Pilot weights."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True);p.add_argument('--zip',dest='zip_path',type=Path,required=True)
    a=p.parse_args();work=a.work.resolve()
    assert work!=ROOT and (work/'WORKSPACE_PROVENANCE.json').exists(),'Use a materialized local workspace'
    import cv2
    import numpy as np
    tasks=json.loads((work/'phase12/annotations/tasks.json').read_text())
    rows=sorted({int(t['original_row']) for t in tasks});assert rows==[0,2400,5400,11400]
    spec=json.loads((work/'phase9/data_v2/seal.json').read_text())
    expected=json.loads((ROOT/'provenance/review_image_hashes.json').read_text())
    outputs=[]
    with zipfile.ZipFile(a.zip_path) as z:
        raw=z.read(spec['metadata_member']);assert hashlib.sha256(raw).hexdigest()==spec['metadata_sha256']
        metadata=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
        for i in rows:
            s=metadata[i]
            assert s['target_path'].removeprefix('./').startswith('Bearing_UAV_90K/citya/') and 0<=int(s['block_x'])<=7
            def read(key):
                name=s[key].removeprefix('./');assert '..' not in name.split('/')
                im=cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_COLOR)
                assert im is not None and im.shape==(256,256,3)
                return im
            tiles=[read(f'p{k}_path') for k in range(1,5)]
            block=np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])])
            for kind,im in [('uav',read('target_path')),('map',block)]:
                ok,jpeg=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,97]);assert ok
                im=cv2.imdecode(jpeg,cv2.IMREAD_COLOR)
                ok,png=cv2.imencode('.png',im);assert ok
                name=f'row{i}_{kind}.png';h=hashlib.sha256(png.tobytes()).hexdigest()
                assert h==expected[name],'Review pixels/PNG encoding do not match original annotation inputs'
                for phase in ['phase11','phase12']:
                    dest=work/phase/'annotations/images'/name;dest.parent.mkdir(exist_ok=True)
                    if dest.exists():raise FileExistsError(dest)
                    dest.write_bytes(png.tobytes())
                outputs.append({'image':name,'sha256':h})
    report={'unique_images':8,'two_local_UI_copies':True,'original_review_image_bytes_verified':True,
            'human_labels_created':0,'Teacher_precision_measured':False,'outputs':outputs}
    (work/'review_image_restoration.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
