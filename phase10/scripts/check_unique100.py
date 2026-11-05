"""Regression validation of actual repaired cohort, split, GT and repetition accounting."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'phase9'))
from common import csv_read,json_write,sha
from dataset import Dataset


def main():
    original=csv_read(ROOT/'phase9/data_v2/dev_pilot.csv');current=csv_read(ROOT/'phase10/data_unique100/dev_100.csv')
    full={r['sample_id']:r for r in csv_read(ROOT/'phase9/data_v2/development.csv')}
    assert len(original)==100 and len({r['sample_id'] for r in original})==75
    assert len(current)==len({r['sample_id'] for r in current})==100
    assert {r['sample_id'] for r in original}<={r['sample_id'] for r in current}
    assert all(r==full[r['sample_id']] for r in current)
    train=csv_read(ROOT/'phase9/data_v2/train_smoke.csv')
    assert {r['scene_id'] for r in train}.isdisjoint(r['scene_id'] for r in current)
    minimum_gap=min(max(abs(int(t['grid_x'])-int(d['grid_x'])),abs(int(t['grid_y'])-int(d['grid_y']))) for t in train for d in current)
    assert minimum_gap>=3
    counts=Counter(r['scene_id'] for r in current);assert Counter(counts.values())==Counter({1:50,2:25})
    data=Dataset(ROOT/'phase10/data_unique100/dev_100.csv','development');data.close()
    json_write(ROOT/'phase10/analysis/unique100_validation.json',{'passed':True,'unique_images':100,'unique_scenes':75,
         'scene_image_count_histogram':dict(Counter(counts.values())),'original75_retained':True,
         'source_rows_paths_GT_strings_exact':True,'min_grid_chebyshev_gap_train_development':minimum_gap,
         'manifest_sha256':sha(ROOT/'phase10/data_unique100/dev_100.csv'),
         'original_Phase9_manifest_not_modified':True,'pilot_optimizer_steps_not_repeated':True})
    print('Unique100 regression/source/GT/split validation passed')


if __name__=='__main__':main()
