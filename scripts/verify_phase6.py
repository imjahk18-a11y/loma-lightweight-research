"""Verify local experiment evidence and preservation, without any Git or GPU calls."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from analyze_phase6 import read
from benchmark import PATHS,ROOT,dump,sha,source_identity
from source_compatibility import compatible_sources

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cohorts',nargs='+',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    protected=json.loads((ROOT/'analysis/protected_project_before.json').read_text())
    project=Path(protected['root'])
    current={str(f.relative_to(project)):sha(f) for f in project.rglob('*') if f.is_file() and '.git' not in f.relative_to(project).parts and '__pycache__' not in f.parts}
    if current!=protected['sha256']:raise ValueError('Protected original team project changed')
    data=Path(PATHS['dataset'])
    seal=json.loads((Path(PATHS['reference_experiment'])/'method_b_dataset.json').read_text())
    for name,digest in seal['manifest_hashes'].items():
        if sha(data/name)!=digest:raise ValueError('Protected data manifest changed')
    images=json.loads((data/'export_provenance.json').read_text())['exported_image_sha256']
    for name,digest in images.items():
        if sha(data/name)!=digest:raise ValueError('Original dataset image changed')
    tree=ast.parse((ROOT/'scripts/benchmark.py').read_text())
    infer=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='infer')
    if [arg.arg for arg in infer.args.args]!=['self','uav_rgb','block_rgb','cv_seed']:raise ValueError('Unexpected inference arguments/possible GT input')
    inventory=[]
    identity=source_identity()
    for cohort in a.cohorts:
        matrix,conditions,failed=read(cohort)
        if failed:raise ValueError(f'Failed condition: {failed}')
        if matrix['kmax_exclusive']>100:raise ValueError('Final-range data used during phase6')
        if not compatible_sources(matrix['source_hashes'],identity):raise ValueError('Incompatible inference source revision')
        for name,r in conditions.items():
            for repeat in range(matrix['repetitions']):
                precision=json.loads((cohort/name/f'r{repeat}/precision_audit.json').read_text())
                dtype={'fp32':'torch.float32','bf16':'torch.bfloat16','fp16':'torch.float16'}[r['model']['precision']]
                if precision['expected_compute_dtype']!=dtype or set(precision['conv_linear_observations'])!={dtype}:raise ValueError('Actual compute precision differs from label')
                if not precision['all_master_parameters_fp32']:raise ValueError('Master parameter precision changed')
            inventory.append({'cohort':str(cohort),'condition':name,'unique_samples':len(r['accuracy']),
                'timing_rows':len(r['timings']),'repetitions':int(r['timings'].repetition.nunique()),
                'strict_pretrained_keys_zero':not any(r['model']['strict_keys'].values()),
                'registered_parameters':r['model']['parameters'],'repeat_predictions_identical':r['repeat_prediction_identical']})
    dump(a.out,{'protected_project_files_unchanged':len(current),'protected_image_hashes_verified':len(images),
        'protected_manifest_hashes_verified':len(seal['manifest_hashes']),
        'gt_not_in_inference_arguments':True,'precision_audits_verified':True,'source_identity_verified':True,
        'source_compatibility_policy':'Exact shared source hashes, except documented AST-identical reference path for the fastpath-only NumPy conversion fix',
        'cohorts':inventory,'git_commands_run':False,'training_performed':False,'final_k100_999_executed':False})
    print('Preservation, sample coverage, actual dtype, pretrained/parameter identities verified:',a.out)

if __name__=='__main__':main()
