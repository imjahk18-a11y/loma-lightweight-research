"""Verify candidate payload, preserved originals, dependency scope and research facts."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from export_archive import SECRETS,sha,snapshot

ROOT=Path(__file__).resolve().parents[1]
IGNORED={'.git','.export-audit','.runtime','.reproduce','.local'}
BINARY={'.pt','.pth','.ckpt','.safetensors','.zip','.png','.jpg','.jpeg','.pdf','.webp','.tif','.tiff','.bin','.npz','.npy'}


def files():
    return [p for p in sorted(ROOT.rglob('*')) if p.is_file() and p.relative_to(ROOT).parts[0] not in IGNORED]


def csv_read(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check-originals',action='store_true')
    a=ap.parse_args();payload=files();issues=[];abs_paths=[];secrets=[]
    for p in payload:
        rel=p.relative_to(ROOT)
        if rel.parts[0] in ['phase13','phase14_generalization','three_model_benchmark','assets'] or p.suffix in BINARY:
            issues.append({'file':str(rel),'reason':'out-of-scope or binary'})
        if p.is_symlink():issues.append({'file':str(rel),'reason':'symlink'})
        if p.stat().st_size>=50_000_000:issues.append({'file':str(rel),'reason':'>=50MB'})
        try:text=p.read_text()
        except UnicodeDecodeError:issues.append({'file':str(rel),'reason':'non-text payload'});continue
        for kind,pattern in SECRETS.items():
            if pattern.search(text):secrets.append({'file':str(rel),'type':kind})
        if re.search(r'/home/[a-zA-Z0-9_.-]+|\blinuxserver[0-9]+\b|GPU-[0-9a-fA-F]{8}-',text):abs_paths.append(str(rel))
        if re.search(r'data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/]{20,}',text):
            issues.append({'file':str(rel),'reason':'embedded image'})
        if p.suffix=='.py':ast.parse(text,filename=str(rel))
    records=csv_read(ROOT/'provenance/source_files.csv')+csv_read(ROOT/'provenance/external_metadata.csv')
    for r in records:
        assert sha(ROOT/r['export_relative_path'])==r['export_sha256'],r['export_relative_path']
    # All local Python imports have a corresponding source module or a documented external contract.
    python=[p for p in payload if p.suffix=='.py'];local={p.stem for p in python}
    known={'torch':'torch','torchvision':'torchvision','numpy':'numpy','pandas':'pandas','scipy':'scipy',
           'cv2':'opencv-python','PIL':'Pillow','vismatch':'external official VisMatch','loma':'external official LoMa',
           'imatch':'UNBUNDLED authorized team dependency'}
    imports=[];missing=set()
    for p in python:
        for node in ast.walk(ast.parse(p.read_text())):
            names=[node.module] if isinstance(node,ast.ImportFrom) and node.module else [n.name for n in node.names] if isinstance(node,ast.Import) else []
            for name in names:
                first=name.split('.')[0]
                category='stdlib' if first in sys.stdlib_module_names else 'bundled local module' if first in local else known.get(first,'UNRESOLVED')
                imports.append({'file':str(p.relative_to(ROOT)),'import':name,'resolution':category})
                if category=='UNRESOLVED':missing.add(first)
    assert not missing,missing
    with (ROOT/'audit/python_dependencies.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['file','import','resolution']);w.writeheader();w.writerows(imports)
    preservation={'checked':False}
    if a.check_originals:
        before=json.loads((ROOT/'.export-audit/source_before.json').read_text())
        source=Path(before['source_root']);team=Path(before['team_root'])
        current=snapshot(source);team_now=snapshot(team)
        changed=[k for k in set(current)|set(before['research']) if current.get(k)!=before['research'].get(k)]
        team_changed=[k for k in set(team_now)|set(before['team']) if team_now.get(k)!=before['team'].get(k)]
        assert not changed,('Original research changed',changed)
        assert not team_changed,('Team checkout/Git metadata changed',team_changed)
        external=json.loads((ROOT/'.export-audit/external_before.json').read_text())
        assert all(sha(path)==h for path,h in external.items())
        syms=ROOT/'.export-audit/symlinks_before.json'
        if syms.exists():
            import os
            assert all(os.readlink(source/rel)==target for rel,target in json.loads(syms.read_text()).items())
        preservation={'checked':True,'research_files':len(current),'team_files_including_git_metadata':len(team_now),
                      'external_metadata_files':len(external),'changed_or_missing_files':0,'originals_written':False,
                      'team_HEAD_index_refs_objects_verified_by_hash':True}
    # Validate README against authoritative measured CSVs, not against user-provided rounded claims.
    final=csv_read(ROOT/'phase7/final_analysis/comparison.csv')
    expected={'A_full_fp32':(664,257.13344791409975),'B_full_bf16':(658,187.94607695308514),
              'C_full_fp16':(655,180.6248000313321),'D_b128_fp32':(606,139.68588205693393),'E_b128_fp16':(594,115.19418115787104)}
    for r in final:
        count,latency=expected[r['condition']]
        assert int(r['n_unique_samples'])==900 and int(r['timing_measurements'])==4500
        assert int(r['success_count'])==count and abs(float(r['compute_mean_ms'])-latency)<1e-9
    city=csv_read(ROOT/'phase11/threshold_distillation_comparison.csv')
    assert [int(r['success_count']) for r in city]==[38,41,41,39]
    assert all(r['unique_images']=='100' and r['unique_scenes']=='75' for r in city)
    summary=json.loads((ROOT/'phase12/analysis/phase12_summary.json').read_text())
    assert summary['human_quality']['final_labels']==0 and summary['human_quality']['Teacher_precision'] is None
    assert summary['loss_ablation']['actual_training_steps']==0
    assert all(not json.loads((ROOT/f'phase12/configs/{n}.json').read_text())['execution_permitted'] for n in ['nll_only','kl_only','nll_kl'])
    cli_files=['tools/prepare_workspace.py','tools/run_cpu_checks.py','tools/reanalyze_results.py','tools/restore_singapore.py',
               'tools/restore_review_images.py','tools/check_weights.py','scripts/run_matrix.py','phase12/scripts/analyze_reviews.py']
    assert all((ROOT/name).is_file() for name in cli_files)
    assert not issues and not secrets and not abs_paths,(issues,secrets,abs_paths)
    report={'passed':True,'scope':'Private Phase6-12 archive only','source_files_copied':len(records),
            'original_byte_identical_files':sum(r['transformation']=='none' for r in records),
            'redacted_source_files':sum(r['transformation']!='none' for r in records),
            'source_and_export_hashes_recorded':True,'numeric_research_results_checked':True,
            'python_files_syntax_checked':len(python),'unresolved_local_imports':sorted(missing),
            'unbundled_external_team_dependency':'imatch: explicitly excluded, required for full GPU replay',
            'files_ge_50MB':[],'binary_data_or_weights_in_payload':[],'credential_patterns_found':[],
            'personal_server_paths_or_GPU_UUID_found':[],'preservation':preservation,
            'licenses':'LoMa MIT and VisMatch BSD notices included; no blanket license granted to dataset/weights/team code',
            'metadata_private_archival_permission':'explicitly confirmed by user2026-11-05',
            'remote_configured_by_exporter':False,'push_or_PR':False,'GPU_run_during_export':False}
    write_json(ROOT/'audit/precommit_verification.json',report)
    # Inventory excludes itself from its own content hash (avoids circular hashing).
    inventory=ROOT/'audit/file_inventory.csv'
    size_report=ROOT/'audit/payload_size.json'
    payload=[p for p in files() if p not in [inventory,size_report]]
    with inventory.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['file','bytes','sha256']);w.writeheader()
        for p in payload:w.writerow({'file':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)})
    if not size_report.exists():size_report.write_text('{}\n')
    # Include the size-report file in totals; converge its own decimal-length contribution.
    for _ in range(6):
        payload=files()
        write_json(size_report,{'files_including_reports':len(payload),
            'bytes_including_reports':sum(p.stat().st_size for p in payload),
            'MB':sum(p.stat().st_size for p in payload)/1e6,
            'largest_files':[{'file':str(p.relative_to(ROOT)),'bytes':p.stat().st_size}
                             for p in sorted(payload,key=lambda p:p.stat().st_size,reverse=True)[:12]],
            'inventory_hash_exclusions':['audit/file_inventory.csv','audit/payload_size.json']})
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
