"""Run meaningful archive tests in isolated processes; never initializes CUDA models."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();work=a.work.resolve();out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    selected=[
        ('phase6_statistics',work/'scripts',['test_phase6.StatisticsTests']),
        ('phase7_lru',work/'phase7/scripts',[
            'test_cache.CacheTests.test_actual_lru_recency_and_eviction',
            'test_cache.CacheTests.test_payload_budget_and_oversized_entry',
            'test_cache.CacheTests.test_key_invalidates_precision_shape_or_pixels',
            'test_cache.CacheTests.test_real_development_queries_are_causal_not_prefilled',
            'test_cache.CacheTests.test_cache_runner_rejects_final_range']),
        ('phase7_analysis',work/'phase7/scripts',['test_cache_analysis']),
        ('phase8_failure_analysis',work/'phase8/scripts',['test_analysis']),
        ('phase9_adapter_and_stats',work/'phase9',['test_phase9']),
        ('phase12_review_and_losses',work/'phase12/tests',['test_phase12']),
    ]
    results=[]
    for name,cwd,tests in selected:
        cmd=[sys.executable,'-B','-m','unittest','-v',*tests]
        if name=='phase6_statistics':
            # The legacy summarizer records current model-runtime hashes even in synthetic
            # CPU tests. Replace only that metadata callback, not statistics or model code.
            code=';'.join([
                'import sys,unittest',f'sys.path.insert(0,{str(ROOT/"tools")!r})',
                'from archive_identity import offline_identity','import analyze_phase6',
                f'analyze_phase6.source_identity=lambda:offline_identity({str(work)!r})',
                f'suite=unittest.defaultTestLoader.loadTestsFromNames({tests!r})',
                'result=unittest.TextTestRunner(verbosity=2).run(suite)','sys.exit(not result.wasSuccessful())'])
            cmd=[sys.executable,'-B','-c',code]
        with (out/f'{name}.log').open('x') as f:
            proc=subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT)
        text=(out/f'{name}.log').read_text()
        import re
        n=re.search(r'Ran (\d+) tests?',text)
        results.append({'group':name,'returncode':proc.returncode,'tests_run':int(n.group(1)) if n else 0,
                        'log':f'{name}.log'})
    report={'passed':all(r['returncode']==0 for r in results),'results':results,
            'tests_run':sum(r['tests_run'] for r in results),
            'not_run':[{'tests':'Phase6 SourceIsolationTests (3), Phase7 original_frozen_files_are_unchanged (1)',
                        'reason':'Depend on original private runtime paths/hash identity. They are retained; source preservation is separately checked by export manifest and original snapshot.'}],
            'actual_GPU_inference':False,'training':False,'human_labels_created':False}
    report['phase6_CPU_metadata_callback']='Archive code hashes only; original model-runtime equality not certified, statistics unchanged.'
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
