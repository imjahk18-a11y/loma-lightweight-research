"""Count registered model parameters on CPU, without inference or downloads.

LoMa-B loads existing official cached weights. B128 is architecture-only until
its official checkpoint has been downloaded and verified in a later phase.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import gc
import hashlib
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
paths = json.loads((ROOT / 'configs/paths.json').read_text())

import torch
torch.set_num_threads(4)
assert not torch.cuda.is_available(), 'Inventory must not access GPU'
cache = Path(paths['weights_cache'])
loaded = {}

def cached_only(url, *args, **kwargs):
    filename = kwargs.get('file_name') or Path(urlparse(url).path).name
    path = cache / filename
    if not path.is_file():
        raise FileNotFoundError(f'No download permitted in analysis: {filename}')
    loaded[filename] = {'url': url, 'bytes': path.stat().st_size}
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)

def inventory(model):
    counts = Counter()
    dtypes = Counter()
    for name, param in model.named_parameters():
        category = ('detector' if name.startswith('_detector.') else
                    'descriptor' if name.startswith('_descriptor.') else 'matcher')
        counts[category] += param.numel()
        dtypes[str(param.dtype)] += param.numel()
    total = sum(p.numel() for p in model.parameters())
    dino = sum(p.numel() for n, p in model.named_parameters() if 'dinov2' in n)
    return {'registered_parameters': total, 'component_parameters': dict(counts),
            'dinov2_parameters': dino,
            'buffer_elements': sum(b.numel() for b in model.buffers()),
            'cpu_construction_parameter_dtypes': dict(dtypes),
            'fp32_parameter_bytes_theoretical': total * 4,
            'fp16_parameter_bytes_theoretical': total * 2,
            'note': 'Theoretical parameter bytes exclude buffers/serialization; AMP does not halve files.'}

original_loader = torch.hub.load_state_dict_from_url
torch.hub.load_state_dict_from_url = cached_only
try:
    from vismatch.im_models.loma import LoMaMatcher
    full = LoMaMatcher('cpu', 2048, arch='LoMa-B')
    full_result = inventory(full.matcher)
    full_result.update(pretrained_loaded=True, gpu_loaded=False, inference_run=False,
                       loaded_cache_files=list(loaded))
    del full
    gc.collect()
    # This is only an architecture inventory. No inference with random weights.
    # vismatch isolates vendored imports; use the symbols its wrapper exports.
    from vismatch.im_models.loma import LoMa, LoMaB128
    small = LoMa(replace(LoMaB128(), weights_url=None, compile=False))
    small_result = inventory(small)
    small_result.update(pretrained_loaded=False, architecture_only=True,
                        gpu_loaded=False, inference_run=False,
                        checkpoint_status='Not downloaded. No B128 matching experiment performed.')
    del small
    gc.collect()
finally:
    torch.hub.load_state_dict_from_url = original_loader

result = {'analysis_only': True, 'device': 'cpu', 'torch': torch.__version__,
          'cuda_build': torch.version.cuda, 'gpu_inference_run': False,
          'downloads': False, 'full_loma': full_result,
          'loma_b128_architecture': small_result, 'cache_files_read': loaded}
out = ROOT / 'analysis/cpu_model_inventory.json'
with out.open('x') as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
    f.write('\n')
print(json.dumps(result, ensure_ascii=False, indent=2))
