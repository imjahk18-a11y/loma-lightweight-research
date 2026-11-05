"""Copy only Phase6-12 research text, with a reversible path-token manifest.

No source writes, Git operations, package installation or model execution.
Run once in an empty export; original snapshot stays in ignored .export-audit.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_TOP = {'scripts','configs','analysis','runs','phase7','phase8','phase9','phase10','phase11','phase12',
               'PHASE6_ARTIFACT_SHA256.json','PHASE6_REPORT.md'}
TEXT_EXT = {'.py','.json','.csv','.jsonl','.log','.txt','.md','.html','.cjs','.diff','.yaml','.yml','.sh'}
SECRETS = {
    'private_key': re.compile(r'-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----'),
    'github_token': re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b'),
    'aws_access_key': re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'),
    'authenticated_url': re.compile(r'https?://[^\s/@:]+:[^\s/@]+@'),
    'literal_credential': re.compile(r'''(?im)(?:password|passwd|api_key|access_token|secret_key)\s*[=:]\s*["']([^"'\s]{12,})["']'''),
}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()


def write_json(path,obj):
    with Path(path).open('x') as f: json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')


def write_csv(path,rows,fields):
    with Path(path).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def snapshot(root):
    return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',required=True,type=Path)
    ap.add_argument('--team',required=True,type=Path)
    a=ap.parse_args();source=a.source.resolve();team=a.team.resolve()
    assert source!=ROOT and not ROOT.is_relative_to(source) and not source.is_relative_to(ROOT)
    assert not (ROOT/'provenance/source_files.csv').exists(),'Export already generated'
    old=json.loads((source/'configs/paths.json').read_text())
    private={
        str(source):'@RESEARCH_ROOT@', str(source/'assets/weights'):'@NEW_WEIGHTS_CACHE@',
        old['reference_experiment']:'@REFERENCE_EXPERIMENT@',old['reference_project']:'@REFERENCE_PROJECT@',
        old['python']:'@PYTHON@',old['vismatch_root']:'@VISMATCH_ROOT@',
        old['dataset']:'@SINGAPORE_DATA@',old['weights_cache']:'@WEIGHTS_CACHE@',
    }
    e3=Path(old['dataset']).parent.parent
    private[str(Path(old['dataset']).parent/'Bearing_UAV_90K.zip')]='@DATASET_ZIP@'
    private[str(e3)]='@ORIGINAL_E3E4_PROJECT@'
    private[str(source.parent)]='@USER_HOME@'
    private[str(Path(sys.base_prefix)/'bin/python')]='@SYSTEM_PYTHON@'
    private[str(Path(sys.base_prefix))]='@PYTHON_BASE@'
    private=dict(sorted(private.items(),key=lambda t:len(t[0]),reverse=True))
    write_json(ROOT/'.export-audit/path_bindings_original.json',private)
    print('Hashing original research and team repository, including Git metadata (read-only)...',flush=True)
    before={'research':snapshot(source),'team':snapshot(team),'source_root':str(source),'team_root':str(team)}
    write_json(ROOT/'.export-audit/source_before.json',before)
    copied=[];excluded=[];warnings=[]
    for rel,h in before['research'].items():
        p=source/rel;parts=Path(rel).parts;size=p.stat().st_size
        reason=None
        if parts[0] not in ALLOWED_TOP:reason='outside Phase6-12/common-code scope'
        elif any(x in parts for x in ['.git','__pycache__','.venv','venv','.cache']):reason='Git/environment/cache'
        elif p.suffix not in TEXT_EXT:reason='image, checkpoint, tensor cache or unsupported binary; regenerate locally'
        elif size>=50_000_000:reason='file >=50MB'
        if reason:
            excluded.append({'source_relative_path':rel,'bytes':size,'reason':reason});continue
        raw=p.read_bytes()
        try:text=raw.decode('utf-8')
        except UnicodeDecodeError:
            excluded.append({'source_relative_path':rel,'bytes':size,'reason':'non-UTF8 binary'});continue
        findings=[name for name,regex in SECRETS.items() if regex.search(text)]
        if findings:
            excluded.append({'source_relative_path':rel,'bytes':size,'reason':'credential scanner quarantine: '+','.join(findings)})
            warnings.append({'file':rel,'finding_types':findings});continue
        original=text
        for original_path,token in private.items():text=text.replace(original_path,token)
        text=re.sub(r'\blinuxserver\d+\b','research-host',text)
        text=re.sub(r'GPU-[0-9a-fA-F]{8}-[0-9a-fA-F-]{20,}', 'GPU-REDACTED',text)
        if 'data:image/' in text:
            excluded.append({'source_relative_path':rel,'bytes':size,'reason':'embedded imagery'});continue
        out=ROOT/rel;out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():raise FileExistsError(out)
        exported=raw if text==original else text.encode('utf-8')
        out.write_bytes(exported)
        # Numerical data and all other cells are preserved except explicit path/host/UUID substitutions.
        if p.suffix=='.csv':
            import io
            source_rows=list(csv.reader(io.StringIO(original)))
            exported_rows=list(csv.reader(io.StringIO(text)))
            assert len(source_rows)==len(exported_rows)
            assert [len(r) for r in source_rows]==[len(r) for r in exported_rows]
            for sr,er in zip(source_rows,exported_rows):
                for x,y in zip(sr,er):
                    try:float(x)
                    except ValueError:continue
                    assert x==y,'A numeric CSV cell changed'
        copied.append({'source_relative_path':rel,'export_relative_path':rel,'source_bytes':size,'source_sha256':h,
                       'export_bytes':len(exported),'export_sha256':hashlib.sha256(exported).hexdigest(),
                       'transformation':'none' if exported==raw else 'path/host/GPU-UUID redaction only'})
    write_csv(ROOT/'provenance/source_files.csv',copied,list(copied[0]))
    write_csv(ROOT/'audit/excluded_files.csv',excluded,['source_relative_path','bytes','reason'])
    write_json(ROOT/'audit/export_operation.json',{
        'source_files_copied':len(copied),'source_files_byte_identical':sum(r['transformation']=='none' for r in copied),
        'source_files_redacted':sum(r['transformation']!='none' for r in copied),'payload_bytes_from_source':sum(r['export_bytes'] for r in copied),
        'excluded_files':len(excluded),'credential_findings_quarantined':warnings,'numeric_CSV_cells_preserved':True,
        'original_untouched_verification':'ignored .export-audit/source_before.json checked again at final verification',
        'scope':'Phase6-12 and root shared code/results only; no Phase13+, no three-model benchmark',
        'metadata_rights':'2026-11-05 user explicitly confirmed personal Private GitHub archival permission for manifests/GT/matching coordinates',
        'raw_imagery_rights':'not assumed; all imagery and pixel derivatives excluded',
        'team_code_rights':'not assumed; no team source copied',
        'remote_or_public_release_authorized':False
    })
    write_json(ROOT/'provenance/path_tokens.json',{
        'tokens':sorted(set(private.values())),
        'meaning':'Historical text path placeholders. tools/prepare_workspace.py resolves them in an ignored local workspace.',
        'GPU_UUID_and_server_hostname':'intentionally redacted, not needed for reproducing algorithms',
        'hashes':'source hashes record original bytes; export hashes attest redacted archive bytes. Never present a redacted file as byte-identical.'})
    print(json.dumps({'copied':len(copied),'excluded':len(excluded),'bytes':sum(r['export_bytes'] for r in copied),'quarantined':warnings},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
