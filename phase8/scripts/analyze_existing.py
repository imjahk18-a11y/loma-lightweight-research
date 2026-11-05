"""CPU-only descriptive analysis of existing results. Never select/tune a setting."""
import argparse
import csv
import hashlib
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ['A_full_fp32', 'D_b128_fp32', 'E_b128_fp16']


def read(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    rows = list(rows)
    with Path(path).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(rows):
    result = {'n': len(rows)}
    for field in ['n_match', 'n_inl', 'inlier_ratio', 'position_error_m', 'heading_error_deg']:
        values = [float(r[field]) for r in rows if r[field] is not None]
        result[field + '_mean'] = st.mean(values) if values else None
        result[field + '_median'] = st.median(values) if values else None
    result.update(
        no_pose=sum(r['status'] != 'ok' for r in rows),
        below_four_matches=sum(r['n_match'] < 4 for r in rows),
        below_four_inliers=sum(r['n_inl'] < 4 for r in rows),
        raw_prediction_outside_1_1=sum(r['outside_1_1'] for r in rows),
        success_count=sum(r['success'] for r in rows),
    )
    return result


def category(full, student):
    return ('both_success' if student else 'full_only') if full else ('student_only' if student else 'both_fail')


def convert(row):
    d = dict(row)
    for f in ['k', 'n_match', 'n_inl']:
        d[f] = int(d[f])
    for f in ['position_error_m', 'pred_x', 'pred_y', 'pred_theta', 'gt_theta']:
        d[f] = float(d[f])
    d['success'] = d['success_10m'].lower() == 'true'
    assert d['success'] == (d['position_error_m'] < 10)
    assert 0 <= d['n_inl'] <= d['n_match'] <= 2048
    d['inlier_ratio'] = d['n_inl'] / d['n_match'] if d['n_match'] else None
    d['outside_1_1'] = any(math.isfinite(d[f]) and abs(d[f]) > 1.1 for f in ['pred_x', 'pred_y'])
    d['heading_error_deg'] = abs((d['pred_theta']-d['gt_theta']+180)%360-180) if math.isfinite(d['pred_theta']) else None
    return d


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    paths = json.loads((ROOT / 'configs/paths.json').read_text())
    mapping = {int(r['k']): r for r in read(Path(paths['dataset']) / 'source_mapping.csv')}
    results = {}
    inputs = {}
    for condition in CONDITIONS:
        p = ROOT / 'runs/phase6_final_v1' / condition / 'r0/samples.csv'
        rows = [convert(r) for r in read(p)]
        assert [r['k'] for r in rows] == list(range(100, 1000))
        results[condition] = {r['k']: r for r in rows}
        inputs[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        for rep in range(1, 5):
            repeat = read(p.parents[1] / f'r{rep}/samples.csv')
            assert len(repeat) == 900
            for a, b in zip(rows, repeat):
                for key in ['k', 'n_match', 'n_inl', 'matched_sha256', 'status', 'success_10m', 'pred_x', 'pred_y']:
                    # NaN string representations stay identical; do not compare float NaNs.
                    assert str(a[key]).lower() == b[key].lower(), (condition, rep, key)
    all_groups, all_pairs = [], []
    for condition in CONDITIONS[1:]:
        groups = defaultdict(list)
        for k in range(100, 1000):
            f, s = results[CONDITIONS[0]][k], results[condition][k]
            assert all(f[x] == s[x] for x in ['gt_x', 'gt_y', 'gt_theta', 'angle', 'scale', 'magsac_threshold'])
            group = category(f['success'], s['success'])
            pair = {'student': condition, 'k': k, 'original_row': mapping[k]['row'],
                    'target_path': mapping[k]['target_path'], 'satellite_p1': mapping[k]['p1_path'],
                    'category': group, 'error_delta_m_student_minus_full': s['position_error_m']-f['position_error_m']}
            for label, r in [('full', f), ('student', s)]:
                for field in ['success', 'n_match', 'n_inl', 'inlier_ratio', 'status', 'position_error_m', 'outside_1_1', 'pred_x', 'pred_y', 'heading_error_deg']:
                    pair[label + '_' + field] = r[field]
            all_pairs.append(pair)
            groups[group].append((f, s))
        for group in ['all', 'both_success', 'full_only', 'both_fail', 'student_only']:
            items = [(results[CONDITIONS[0]][k], results[condition][k]) for k in range(100,1000)] if group == 'all' else groups[group]
            for side, index in [('full', 0), ('student', 1)]:
                all_groups.append({'student': condition, 'category': group, 'side': side, **summary([r[index] for r in items])})
    write(out / 'sample_pairs.csv', all_pairs)
    write(out / 'group_summary.csv', all_groups)
    profiles = []
    for condition in CONDITIONS:
        p = ROOT / 'runs/phase6_development_v1' / condition / 'r0/profile.csv'
        stages = defaultdict(lambda: defaultdict(float))
        for r in read(p):
            stages[r['stage']][int(r['k'])] += float(r['wall_ms'])
        assert all(set(rows) == set(range(100)) for rows in stages.values())
        for stage, values in stages.items():
            profiles.append({'condition': condition, 'split': 'development_k0_99', 'stage': stage,
                             'unique_samples': len(values), 'mean_profiled_wall_ms': st.mean(values.values()),
                             'median_profiled_wall_ms': st.median(values.values()),
                             'note': 'separate synchronized profiling pass; nested stages must not be double-counted'})
    write(out / 'existing_stage_profile.csv', profiles)
    feature_audits = {c: json.loads((ROOT/'runs/phase6_final_v1'/c/'r0/feature_audit.json').read_text()) for c in CONDITIONS}
    evidence = {'scope': 'exploratory historical final900 analysis only; no tuning, no new inference',
                'unique_final_samples_per_condition': 900, 'repeat_predictions_verified': 5,
                'input_sha256': inputs, 'feature_audit_scope': 'one probe k0 per model, not a per-sample distribution',
                'probe_shapes': feature_audits,
                'not_recorded': ['per-sample keypoint coordinates/distribution', 'descriptor norms', 'raw score/similarity matrices',
                                 'raw matched coordinates (only SHA256 preserved)', 'homography matrices/residuals/conditioning'],
                'homography_note': 'status=ok means finite pose derived from non-None H with >=4 inliers, not proof of geometrically correct H',
                'success_note': 'official <10m after clipping/center fallback; no-pose can still count successful',
                'preprocessing_correction': 'actual audits and resize_to_divisible use round: 256->252, 512->518; Phase7 prose 504 is a documentation error; no old files changed'}
    (out/'evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'groups': all_groups, 'profile': profiles}, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    run(ap.parse_args().out)
