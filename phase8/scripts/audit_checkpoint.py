"""CPU tensor inventory only: no model construction, forward, backward or CUDA use."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]


def parameters(state):
    return {k: v for k, v in state.items() if not k.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while b := f.read(2**20):
            h.update(b)
    return h.hexdigest()


def main(out):
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=False)
    paths = json.loads((ROOT/'configs/paths.json').read_text())
    paths = {'full': Path(paths['weights_cache'])/'loma_B.pt',
             'b128': Path(paths['new_weights_cache'])/'loma_B128.pth'}
    expected = {'full': '3a38824391e22b33bb3e10377c7736243fd8a2fbf1561446e7e133e497c35758',
                'b128': 'b509cb295b543e6eae37dea76185e805c4e87ff7e35e0a84cad301be1b5984fc'}
    states, report = {}, {}
    for model, p in paths.items():
        h = digest(p)
        assert h == expected[model]
        state = torch.load(p, map_location='cpu', mmap=True, weights_only=True)
        states[model] = state
        param = parameters(state)
        counts = Counter()
        for k, v in param.items():
            component = 'detector' if k.startswith('_detector.') else 'descriptor' if k.startswith('_descriptor.') else k.split('.')[0]
            counts[component] += v.numel()
        n = sum(v.numel() for v in param.values())
        assert n == {'full':341523567, 'b128':31784303}[model]
        report[model] = {'file': str(p), 'sha256': h, 'file_bytes': p.stat().st_size,
                         'parameters': n, 'components': dict(counts),
                         'parameter_dtype_elements': dict(Counter({str(dt):sum(v.numel() for v in param.values() if v.dtype==dt) for dt in {v.dtype for v in param.values()}})),
                         'buffer_filter': 'exclude BatchNorm running_mean/running_var/num_batches_tracked; total checked against strict-loaded Phase6 inventory'}
    detector_keys = [k for k in states['full'] if k.startswith('_detector.')]
    equal = all(k in states['b128'] and torch.equal(states['full'][k], states['b128'][k]) for k in detector_keys)
    assert equal
    counts = report['b128']['components']
    matcher = sum(v for k,v in counts.items() if k not in ['detector','descriptor'])
    params = parameters(states['b128'])
    last = sum(v.numel() for k,v in params.items() if k.startswith('log_assignment.8.'))
    train_final_head = matcher - 8*last
    pure_transformer = counts['transformers']
    report['training_options'] = {
        'detector_state_tensors_bitwise_equal_full_b128': equal, 'detector_tensor_count': len(detector_keys),
        'all_matching_parameters': matcher,
        'pure_transformer_parameters': pure_transformer,
        'final_assignment_head_parameters': last,
        'matching_with_final_head_only_parameters': train_final_head,
        'score_distillation_final_head_without_matchability_parameters': train_final_head-257,
        'trainable_ratio_all_matcher_pct': 100*matcher/report['b128']['parameters'],
        'adamw_fp32_parameter_gradient_m_v_bytes': matcher*16,
        'adamw_increment_over_existing_parameters_bytes': matcher*12,
        'fp32_score_matrix_bytes_at_N2048': 2048*2048*4,
        'full_teacher_fp32_master_parameter_bytes': report['full']['parameters']*4,
        'student_fp32_master_parameter_bytes': report['b128']['parameters']*4,
        'estimate_scope': 'tensor storage lower bounds only; no activation/workspace or measured training peak/time',
        'inference_or_training_executed': False,
    }
    (out/'checkpoint_inventory.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    main(ap.parse_args().out)
