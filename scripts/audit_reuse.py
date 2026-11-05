"""Read-only checks of protected code, existing data and cached model files. No Git."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    paths = json.loads((ROOT/'configs/paths.json').read_text())
    before = json.loads((ROOT/'analysis/protected_project_before.json').read_text())
    project = Path(before['root'])
    current = {str(f.relative_to(project)):sha256(f) for f in project.rglob('*')
               if f.is_file() and '.git' not in f.relative_to(project).parts and '__pycache__' not in f.parts}
    if current != before['sha256']:
        changed = sorted(k for k in current.keys() | before['sha256'].keys()
                         if current.get(k) != before['sha256'].get(k))
        raise ValueError(f'Protected project differs from initial snapshot: {changed}')
    data = Path(paths['dataset'])
    seal = json.loads((Path(paths['reference_experiment'])/'method_b_dataset.json').read_text())
    for name, digest in seal['manifest_hashes'].items():
        if sha256(data/name) != digest:
            raise ValueError(f'Manifest hash mismatch: {name}')
    provenance = json.loads((data/'export_provenance.json').read_text())
    images = provenance['exported_image_sha256']
    if len(images) != 2000:
        raise ValueError('Expected 2000 reconstructed evaluation images')
    for name, digest in images.items():
        if sha256(data/name) != digest:
            raise ValueError(f'Image hash mismatch: {name}')
    # Explicit hashes below retain the published official cache identity.
    weights = {'loma_B.pt':'3a38824391e22b33bb3e10377c7736243fd8a2fbf1561446e7e133e497c35758',
               'dad.pth':'7d827844649faf5213ba97e7adb43e16b936dd3d11ab2d0fc0d602c67fae781f',
               'dinov2_vitl14_pretrain.pth':'d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428'}
    checked=[]
    for name, digest in weights.items():
        path=Path(paths['weights_cache'])/name
        if sha256(path) != digest:
            raise ValueError(f'Cached weight hash mismatch: {name}')
        checked.append({'name':name,'bytes':path.stat().st_size,'sha256':digest})
    result={'protected_project_files_unchanged':len(current),
            'evaluation_manifest_hashes_verified':len(seal['manifest_hashes']),
            'evaluation_image_hashes_verified':len(images),
            'new_sampling_or_GT_created':False, 'cached_weights_verified':checked,
            'b128_checkpoint_in_existing_cache':(Path(paths['weights_cache'])/'loma_B128.pth').exists(),
            'gpu_inference_run':False,'git_commands_run':False}
    with (ROOT/'analysis/reuse_audit.json').open('x') as f:
        json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
