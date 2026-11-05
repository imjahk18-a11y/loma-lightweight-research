"""Materialize a writable local reproduction workspace; archive evidence stays unchanged.

Without external paths this supports offline statistical analysis and CPU tests.
GPU/data use requires authorized external team code, dataset and official weights.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,default=ROOT/'.reproduce/work')
    ap.add_argument('--reference-project',type=Path)
    ap.add_argument('--reference-experiment',type=Path)
    ap.add_argument('--original-e3e4-project',type=Path)
    ap.add_argument('--singapore-data',type=Path)
    ap.add_argument('--dataset-zip',type=Path)
    ap.add_argument('--weights-cache',type=Path)
    ap.add_argument('--b128-weights-cache',type=Path)
    ap.add_argument('--vismatch-root',type=Path)
    ap.add_argument('--python',type=Path,default=Path(sys.executable))
    ap.add_argument('--freeze-new-runtime',action='store_true',help='Record new runtime hashes for NEW runs; preserve archived freeze separately')
    a=ap.parse_args();work=a.work.resolve()
    if work.exists():raise FileExistsError('Choose a new workspace; never overwrite existing results')
    if work==ROOT or ROOT.is_relative_to(work):raise ValueError('Unsafe workspace root')
    missing=work/'.external_not_supplied'
    vals={
        '@RESEARCH_ROOT@':str(work),'@PYTHON@':str(a.python.resolve()),
        '@REFERENCE_PROJECT@':str((a.reference_project or missing/'authorized_team_checkout').resolve()),
        '@REFERENCE_EXPERIMENT@':str((a.reference_experiment or (a.reference_project or missing/'authorized_team_checkout')/'experiments/2026-11-06_scale_ransac').resolve()),
        '@ORIGINAL_E3E4_PROJECT@':str((a.original_e3e4_project or missing/'authorized_e3e4_checkout').resolve()),
        '@SINGAPORE_DATA@':str((a.singapore_data or missing/'data/im_t1_3d_1000_reconstructed').resolve()),
        '@DATASET_ZIP@':str((a.dataset_zip or missing/'data/Bearing_UAV_90K.zip').resolve()),
        '@WEIGHTS_CACHE@':str((a.weights_cache or missing/'official_weights').resolve()),
        '@NEW_WEIGHTS_CACHE@':str((a.b128_weights_cache or missing/'official_B128').resolve()),
        '@VISMATCH_ROOT@':str((a.vismatch_root or missing/'vismatch').resolve()),
        '@USER_HOME@':str(Path.home()),'@SYSTEM_PYTHON@':str(a.python.resolve()),'@PYTHON_BASE@':str(Path(sys.prefix)),
    }
    work.mkdir(parents=True)
    with (ROOT/'provenance/source_files.csv').open(newline='') as f:records=list(csv.DictReader(f))
    if (ROOT/'provenance/external_metadata.csv').exists():
        with (ROOT/'provenance/external_metadata.csv').open(newline='') as f:records+=list(csv.DictReader(f))
    for r in records:
        source=ROOT/r['export_relative_path'];dest=work/r['export_relative_path']
        assert hashlib.sha256(source.read_bytes()).hexdigest()==r['export_sha256']
        # Preserve CSV CRLF bytes: sealed manifests hash the exact original file.
        text=source.read_bytes().decode('utf-8')
        for token,value in vals.items():text=text.replace(token,value)
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(text.encode('utf-8'))
    # The ZIP can live anywhere; the historical loader derives it from Singapore's parent.
    # Rebind that one path in the local workspace only, and record this adapter below.
    common=work/'phase9/common.py'
    text=common.read_text().replace("ZIP=Path(PATHS['dataset']).parent/'Bearing_UAV_90K.zip'",
                                     "ZIP=Path(PATHS.get('dataset_zip',str(Path(PATHS['dataset']).parent/'Bearing_UAV_90K.zip')))")
    common.write_text(text)
    paths_path=work/'configs/paths.json';paths=json.loads(paths_path.read_text())
    paths['dataset_zip']=vals['@DATASET_ZIP@'];paths['archive_reproduction_workspace']=True
    paths_path.write_text(json.dumps(paths,indent=2)+'\n')
    local_changes={'phase9/common.py':'Only ZIP path resolution is generalized; masks, coordinates and scoring unchanged.',
                   'configs/paths.json':'External local resource bindings; no downloaded resources or credentials.'}
    if a.freeze_new_runtime:
        for key in ['@REFERENCE_PROJECT@','@REFERENCE_EXPERIMENT@','@SINGAPORE_DATA@','@WEIGHTS_CACHE@','@NEW_WEIGHTS_CACHE@','@VISMATCH_ROOT@']:
            if not Path(vals[key]).exists():raise FileNotFoundError(f'External resource required for runtime freeze: {key}')
        sys.path.insert(0,str(work/'scripts'))
        import benchmark
        frozen=work/'analysis/phase6_freeze.json';old=json.loads(frozen.read_text())
        provenance=work/'historical_provenance';provenance.mkdir()
        shutil.copyfile(frozen,provenance/'phase6_freeze_original_relocated.json')
        new=dict(old,source_hashes=benchmark.source_identity(),archive_original_freeze_sha256=hashlib.sha256((ROOT/'analysis/phase6_freeze.json').read_bytes()).hexdigest(),
                 archive_reproduction_new_runtime=True,historical_results_revalidated_against_new_runtime=False,
                 explanation='New hash freeze for newly executed runs only; does NOT certify old measurements used this relocated runtime.')
        frozen.write_text(json.dumps(new,indent=2)+'\n')
        shutil.copyfile(frozen,work/'analysis/reproduction_freeze.json')
        local_changes['analysis/phase6_freeze.json']='New runtime hashes for NEW runs; archived evidence is preserved unchanged in repository and historical_provenance.'
    report={'workspace':str(work),'bindings':vals,'local_adapter_changes':local_changes,'external_resources_copied':False,
            'new_runtime_freeze':a.freeze_new_runtime,'model_inference_or_training_executed':False,
            'archive_evidence_changed':False,'old_results_must_not_be_relabelled_as_new_runtime':True}
    (work/'WORKSPACE_PROVENANCE.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'workspace':str(work),'new_runtime_freeze':a.freeze_new_runtime,'external_resources_copied':False},indent=2))


if __name__=='__main__':main()
