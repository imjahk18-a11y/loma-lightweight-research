"""Read selected reference rows directly from ZIP. Test and Singapore are locked."""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
from common import METADATA,role_for,clean,sha,csv_read


class Dataset:
    def __init__(self,manifest,allowed_role):
        self.manifest=Path(manifest).resolve();self.seal=json.loads((self.manifest.parent/'seal.json').read_text())
        if allowed_role not in ['train','development']:raise ValueError('No test/quarantine execution in Phase9')
        if self.seal['manifest_hashes'].get(self.manifest.name)!=sha(self.manifest):raise ValueError('Manifest is not sealed')
        self.rows=csv_read(self.manifest)
        if not self.rows or any(r['role']!=allowed_role or role_for(r['city'],int(r['grid_x']))!=allowed_role or r['city'] in ['cityc','cityd'] for r in self.rows):
            raise ValueError('Wrong role or historical Singapore source')
        self.z=zipfile.ZipFile(self.seal['zip'])
        try:
            if Path(self.seal['zip']).stat().st_size!=self.seal['zip_bytes']:raise ValueError('ZIP size changed')
            raw=self.z.read(METADATA)
            if hashlib.sha256(raw).hexdigest()!=self.seal['metadata_sha256']:raise ValueError('Metadata changed')
            self.source=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
            for row in self.rows:self.verify(row)
        except BaseException:self.z.close();raise

    def verify(self,row):
        s=self.source[int(row['row'])];target=clean(s['target_path'])
        if target!=row['target_path'] or target.split('/')[1]!=row['city']:raise ValueError('Source row mismatch')
        if int(row['grid_x'])!=int(s['block_x']) or int(row['grid_y'])!=int(s['block_y']):raise ValueError('Grid identity mismatch')
        if role_for(row['city'],int(s['block_x']))!=row['role']:raise ValueError('Wrong source role')
        if row['sample_id']!=f"bearing90k:v3d:row:{int(row['row'])}":raise ValueError('Sample ID mismatch')
        if any(row[k]!=s[k] for k in ['x_norm','y_norm','theta']):raise ValueError('Ground truth modified')
        maps=[clean(s[f'p{i}_path']) for i in range(1,5)]
        if hashlib.sha256('\n'.join(maps).encode()).hexdigest()!=row['map_members_sha256']:raise ValueError('Map identity changed')
        return s

    def images(self,row):
        import cv2
        import numpy as np
        s=self.verify(row);hashes={}
        def read(name):
            name=clean(name);raw=self.z.read(name);hashes[name]=hashlib.sha256(raw).hexdigest()
            im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if im is None or im.shape!=(256,256,3):raise ValueError('Unexpected source shape')
            return im
        parts=[read(s[f'p{i}_path']) for i in range(1,5)]
        block=np.vstack([np.hstack(parts[:2]),np.hstack(parts[2:])]);uav=read(s['target_path'])
        def roundtrip(im):
            ok,raw=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,97])
            if not ok:raise ValueError('JPEG encode failed')
            return cv2.cvtColor(cv2.imdecode(raw,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        uav,block=roundtrip(uav),roundtrip(block)
        return uav,block,{'source_jpeg_sha256':hashes,'uav_rgb_sha256':hashlib.sha256(uav.tobytes()).hexdigest(),
                          'block_rgb_sha256':hashlib.sha256(block.tobytes()).hexdigest(),
                          'preprocessing':self.seal['preprocessing']}

    def close(self):self.z.close()
