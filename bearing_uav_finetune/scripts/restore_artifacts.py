"""Restore compressed text artifacts, validating hashes without overwriting data."""
import gzip,hashlib,json
from pathlib import Path
r=Path(__file__).resolve().parents[1]
j=json.loads((r/'EXPORT_INVENTORY.json').read_text())
for record in j['files']:
 p=r/record['destination']
 if p.suffix!='.gz':continue
 if hashlib.sha256(p.read_bytes()).hexdigest()!=record['exported_sha256']:raise ValueError(p)
 data=gzip.decompress(p.read_bytes());target=p.with_suffix('')
 if target.exists():
  if target.read_bytes()!=data:raise FileExistsError(target)
 else:target.write_bytes(data)
print('Text manifests and logs restored; weights and images remain external.')
