"""Publish a completed full run to an isolated research branch, never main.

Standard library only. Long-running watcher is independent of GPU training.
No model tensors, datasets, images, credentials or third-party source are exported.
"""
import argparse
import compileall
import datetime
import gzip
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REPO='imjahk18-a11y/loma-lightweight-research'
BRANCH='research/bearing-uav-finetune'
PREFIX='bearing_uav_finetune'
TEXT={'.py','.json','.jsonl','.csv','.md','.txt','.log','.toml'}

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def dump(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def command(args,cwd=None,check=True):
    env=dict(os.environ,GIT_TERMINAL_PROMPT='0')
    r=subprocess.run(args,cwd=cwd,capture_output=True,text=True,env=env)
    if check and r.returncode:raise RuntimeError(f'{args[0:3]} failed ({r.returncode}): {r.stderr[:3000]}')
    return r

def package(run,checkout,completed):
    if command(['git','branch','--show-current'],checkout).stdout.strip()!=BRANCH:raise ValueError('Wrong export branch')
    origin=command(['git','remote','get-url','origin'],checkout).stdout.strip()
    if origin!=f'https://github.com/{REPO}.git':raise ValueError('Wrong repository')
    root=checkout/PREFIX
    if root.exists():
        if not (root/'.publisher-generated').exists():raise ValueError('Export path is not owned by this publisher')
        previous=checkout.parent/f'{checkout.name}-preview-{time.time_ns()}'
        root.rename(previous)  # Preserve prior review snapshots, never delete them.
    root.mkdir();(root/'.publisher-generated').write_text('Generated export of the Bearing-UAV fine-tuning experiment.\n')
    inventory=[];compressed=[]
    def copy(src,rel):
        if src.is_symlink() or not src.is_file():return
        if src.suffix not in TEXT:return
        dest=root/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        raw=src.read_bytes();original_digest=hashlib.sha256(raw).hexdigest()
        # Existing repo excludes all imagery; render notices instead of broken embedded images.
        if src.suffix=='.md':
            text=raw.decode('utf-8')
            text=re.sub(r'!\[([^\]]*)\]\(([^)]*)\)',lambda m:f'*Figure generated locally (omitted from Git): `{m.group(2)}`.*',text)
            raw=text.encode()
        if len(raw)>1024*1024:
            compressed.append(str(rel));dest=dest.with_name(dest.name+'.gz')
            with dest.open('wb') as stream:
                with gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0) as f:f.write(raw)
        else:dest.write_bytes(raw)
        inventory.append(dict(source=str(src.relative_to(ROOT)),destination=str(dest.relative_to(root)),source_sha256=original_digest,
                              exported_sha256=sha(dest),source_bytes=src.stat().st_size,exported_bytes=dest.stat().st_size))
    for src in sorted((ROOT/'imatch').glob('*.py')):copy(src,Path('imatch')/src.name)
    copy(ROOT/'finetune/__init__.py',Path('finetune/__init__.py'))
    for src in sorted(HERE.rglob('*')):
        rel=src.relative_to(HERE)
        if 'artifacts'in rel.parts or '__pycache__'in rel.parts:continue
        copy(src,Path('finetune/bearing_loma')/rel)
    # Frozen prior experiments plus the finished run, without tensors or raw imagery.
    artifacts=HERE/'artifacts'
    selected=['splits_v1','audit_gpu_v1','train_gpu_pilot_v1','resume_gpu_pilot_v1','train_gpu_128_v1','test_gpu_128_v1','followup_v1']
    for folder in [artifacts/name for name in selected]+[run]:
        for src in sorted(folder.rglob('*')):
            if any(s in src.parts for s in ('__pycache__','.git')):continue
            if src.name=='run.lock' or src.name.startswith('publication_'):continue
            copy(src,Path('finetune/bearing_loma/artifacts')/src.relative_to(artifacts))
    for src in sorted(artifacts.glob('*')):
        if src.is_file() and not src.name.startswith('full_train_24k_v1.'):copy(src,Path('finetune/bearing_loma/artifacts')/src.name)
    dump(root/'EXPORT_INVENTORY.json',dict(files=inventory,compressed_original_paths=compressed,excluded=['all .pt/.pth weights and pseudo-label tensors','source imagery and visual overlays','datasets/ZIPs','third_party source (fetch pinned official commit)','credential files and workstation settings']))
    ignore=['__pycache__/','*.py[cod]','third_party/','data/','weights/','*.pt','*.pth','*.ckpt','*.zip','*.npz','*.npy','*.png','*.jpg','*.pdf']+['/'+p for p in compressed]
    (root/'.gitignore').write_text('\n'.join(ignore)+'\n')
    scripts=root/'scripts';scripts.mkdir()
    (scripts/'restore_artifacts.py').write_text('''"""Restore compressed text artifacts, validating hashes without overwriting data."""\nimport gzip,hashlib,json\nfrom pathlib import Path\nr=Path(__file__).resolve().parents[1]\nj=json.loads((r/'EXPORT_INVENTORY.json').read_text())\nfor record in j['files']:\n p=r/record['destination']\n if p.suffix!='.gz':continue\n if hashlib.sha256(p.read_bytes()).hexdigest()!=record['exported_sha256']:raise ValueError(p)\n data=gzip.decompress(p.read_bytes());target=p.with_suffix('')\n if target.exists():\n  if target.read_bytes()!=data:raise FileExistsError(target)\n else:target.write_bytes(data)\nprint('Text manifests and logs restored; weights and images remain external.')\n''')
    (scripts/'setup_loma.py').write_text('''"""Fetch the exact official LoMa training source; never vendor model weights."""\nimport subprocess\nfrom pathlib import Path\nr=Path(__file__).resolve().parents[1];p=r/'third_party/LoMa-train'\nif p.exists():raise FileExistsError(p)\np.parent.mkdir(exist_ok=True)\nsubprocess.run(['git','clone','https://github.com/davnords/LoMa.git',str(p)],check=True)\nsubprocess.run(['git','-C',str(p),'checkout','b865749154ff3047ab7fc9cf9912ae269aa5ef69'],check=True)\n''')
    final=json.loads((run/'COMPLETE.json').read_text()) if completed else None
    (root/'README.md').write_text(f'''# Bearing-UAV LoMa-B fine-tuning\n\nThis branch contains runnable iMatch/LoMa fine-tuning code, fixed spatial splits, prior paired diagnostics, and the full-data run's actual results. It adds this directory without replacing the repository's earlier research.\n\nRun state at export: **{'completed and validation-selected' if completed else 'PREVIEW: training is still running; not committed or pushed'}**. Full run: `{run.name}`. New full-run models are selected using Tokyo/Taipei validation only; no new test results are claimed.\n\n## Reproduce\n\n```bash\ncd {PREFIX}\npython scripts/restore_artifacts.py\npython scripts/setup_loma.py\n# Use Python 3.11 and install finetune/bearing_loma/followup/requirements.txt\n# Configure archive and weights_dir in a NEW config for your local asset paths.\npython -m finetune.bearing_loma.train --help\n```\n\nOfficial source commit and weight checksums are pinned in the code and audit files. Original server paths in frozen logs/configs are provenance, not portable defaults. Source data and weights are obtained separately from the official URLs in the experiment README. The full matcher remains compatible with the public frozen backbone.\n\n- [Full run report](FULL_RUN_REPORT.md)\n- [Experiment README and commands](finetune/bearing_loma/README.md)\n- [Initial experiment](finetune/bearing_loma/REPORT.md)\n- [Paired diagnosis and balanced-sampling follow-up](finetune/bearing_loma/artifacts/followup_v1/REPORT.md)\n- [File inventory and checksums](EXPORT_INVENTORY.json)\n\nDatasets, pretrained weights, fine-tuned checkpoint tensors, pseudo-label tensors, raw images and overlays stay on the server. Large text manifests/logs are stored as `.gz` and restored by the script. Plot/overlay code is provided; imagery follows this repository's existing exclusion policy. No PR, merge or main-branch update is performed.\n''')
    if final:
        best=final['selected'];q=final['label_quality'];ss=best['validation']
        lines=['# Full train-data run: measured results','',f'Completed UTC: {datetime.datetime.fromtimestamp(final["finished_unix"],datetime.timezone.utc).isoformat()}',
               '',f'Candidates {q["candidates"]}; approved pairs {q["approved"]}; city counts {q["approved_by_city"]}; unique groups {q["unique_groups_by_city"]}.',
               '',f'Validation-selected model: **{best["model"]}**. Test evaluated: **false**. Public baseline remained eligible.',
               '', '| City | n | Success <10m | Raw mean m | Heading mean degrees | Heading valid |','|---|---:|---:|---:|---:|---:|']
        for city,s in ss.items():lines.append(f'| {city} | {s["n"]} | {s["success_under10m"]:.4f} | {s["raw_mean_m"]} | {s["heading_mean_deg"]} | {s["heading_valid_rate"]} |')
        lines.extend(['','Checkpoints are not Git blobs. Server paths and SHA256 are recorded below and in the full run selection JSON.','',f'Selected checkpoint: `{best.get("checkpoint")}`',f'SHA256: `{best.get("checkpoint_sha256","public pretrained baseline")}`','',
                      'Training/validation CSVs, step logs, strict-load evidence, configuration, label generation settings and fixed manifests are included under the full run artifact directory. This report contains no substituted historical metrics.'])
        (root/'FULL_RUN_REPORT.md').write_text('\n'.join(lines)+'\n')
        dump(root/'CHECKPOINT_REFERENCES.json',dict(selected=best.get('checkpoint'),selected_sha256=best.get('checkpoint_sha256'),
                                                   candidates=json.loads((run/'validation_selection.json').read_text())['candidates'],
                                                   server_directory=str(run),stored_in_git=False))
    else:(root/'FULL_RUN_REPORT.md').write_text('# Preview only\n\nThe full run is still running. No final performance numbers or completion claims are included.\n')
    if not compileall.compile_dir(str(root),quiet=1):raise RuntimeError('Export syntax verification failed')
    # Check compressed manifests/logs now; the source byte hash remains separate for transformed Markdown.
    for item in inventory:
        dest=root/item['destination']
        if sha(dest)!=item['exported_sha256']:raise ValueError('Export hash mismatch')
        if dest.suffix=='.gz':gzip.decompress(dest.read_bytes())
        if dest.stat().st_size>50*1024*1024:raise ValueError('Oversized Git blob')
    dump(run/'publication_preview.json',dict(repository=REPO,branch=BRANCH,directory=str(root),completed=completed,files=len(inventory),bytes=sum(x['exported_bytes'] for x in inventory),syntax_and_hash_checks=True))
    return root

def publish(run,checkout):
    if not (run/'COMPLETE.json').exists() or not (run/'selected_strict_load.json').exists():raise RuntimeError('Training/strict-load completion missing')
    if command(['git','diff','--name-only'],checkout).stdout.strip():raise RuntimeError('Tracked export checkout files changed; refusing to include unrelated edits')
    existing=command(['git','ls-remote','--heads','origin',f'refs/heads/{BRANCH}'],checkout).stdout.strip()
    if existing:raise RuntimeError('Remote branch already exists; refusing to overwrite it')
    package(run,checkout,True)
    readme=checkout/'README.md';text=readme.read_text();entry=f'\n\n## Bearing-UAV LoMa-B fine-tuning\n\nFull-data fine-tuning code, validation-selected results, and reproducibility: [{PREFIX}]({PREFIX}/README.md).\n'
    if f'[{PREFIX}]' not in text:readme.write_text(text+entry)
    command(['git','add','--',PREFIX,'README.md'],checkout)
    staged=command(['git','diff','--cached','--name-only'],checkout).stdout.splitlines()
    if not staged or any(p!='README.md' and not p.startswith(PREFIX+'/') for p in staged):raise ValueError('Unexpected files staged')
    command(['git','diff','--cached','--check','--','*.py'],checkout)
    command(['git','commit','-m','Add Bearing-UAV LoMa-B fine-tuning and full-data validation results'],checkout)
    commit=command(['git','rev-parse','HEAD'],checkout).stdout.strip()
    command(['git','push','--set-upstream','origin',f'HEAD:refs/heads/{BRANCH}'],checkout)
    actual=command(['git','ls-remote','--heads','origin',f'refs/heads/{BRANCH}'],checkout).stdout.split()[0]
    if actual!=commit:raise RuntimeError('Remote commit verification failed')
    result=dict(repository=REPO,branch=BRANCH,commit=commit,url=f'https://github.com/{REPO}/tree/{BRANCH}',main_unchanged=True,merged=False,published_unix=time.time())
    dump(run/'publication_result.json',result);return result

def main(run,checkout,wait=False,preview=False):
    run=Path(run).resolve();checkout=Path(checkout).resolve()
    lock=(run/'publication.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if preview:return package(run,checkout,False)
    def status(stage,**extra):dump(run/'publication_status.json',dict(stage=stage,pid=os.getpid(),updated_unix=time.time(),repository=REPO,branch=BRANCH,**extra))
    try:
        while not (run/'COMPLETE.json').exists():
            state=json.loads((run/'status.json').read_text())
            if state['stage']=='failed':status('training_failed_not_published');return
            if not wait:raise RuntimeError('Training still running')
            try:os.kill(state['pid'],0)
            except ProcessLookupError:raise RuntimeError('Training supervisor stopped before completion; resume training first')
            status('waiting_for_training',training_stage=state['stage']);time.sleep(15)
        if (run/'publication_result.json').exists():return
        status('packaging_and_pushing');result=publish(run,checkout);status('pushed',commit=result['commit'],url=result['url'])
    except Exception as e:
        status('failed',error=str(e));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--checkout',required=True);p.add_argument('--wait',action='store_true');p.add_argument('--preview',action='store_true');a=p.parse_args();main(a.run,a.checkout,a.wait,a.preview)
