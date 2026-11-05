"""Read-only hashes, manifests and runtime preflight; original sources remain sealed."""
import json
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase10'
sys.path.insert(0,str(ROOT/'phase9'))
from common import PATHS,sha,json_write
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark import source_identity,EXPECTED


def main():
    counts={}
    for phase,name in [('phase6','PHASE6_ARTIFACT_SHA256.json'),('phase7','phase7/ARTIFACT_SHA256.json'),('phase8','phase8/ARTIFACT_SHA256.json'),('phase9','phase9/ARTIFACT_SHA256.json')]:
        entries=json.loads((ROOT/name).read_text());base=ROOT/phase if phase in ['phase8','phase9'] else ROOT
        for path,h in entries.items():assert sha(base/path)==h,(phase,path)
        counts[phase]=len(entries)
    assert source_identity()==json.loads((ROOT/'analysis/phase6_freeze.json').read_text())['source_hashes']
    weights={}
    for name,h in EXPECTED.items():
        path=Path(PATHS['new_weights_cache'] if name=='loma_B128.pth' else PATHS['weights_cache'])/name
        assert sha(path)==h;weights[name]={'path':str(path),'bytes':path.stat().st_size,'sha256':h}
    seal=json.loads((ROOT/'phase9/data_v2/seal.json').read_text())
    for name,h in seal['manifest_hashes'].items():assert sha(ROOT/'phase9/data_v2'/name)==h
    inventory=subprocess.check_output(['nvidia-smi'],text=True)
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
    if processes.strip():raise RuntimeError('Another compute process is present')
    import torch
    assert torch.cuda.is_available()
    json_write(P/'analysis/preflight.json',{'passed':True,'preserved_artifacts':counts,'source_files':len(source_identity()),
                'weights':weights,'split':seal['split_policy'],'manifest_hashes':seal['manifest_hashes'],
                'torch':torch.__version__,'torch_cuda_runtime':torch.version.cuda,'python':sys.version,
                'GPU':torch.cuda.get_device_name(0),'GPU_inventory':inventory,'compute_processes':processes,
                'driver':'580.178.04','toolkit_note':'nvcc absent on PATH; no toolkit installation needed for existing CUDA PyTorch',
                'model_inference_or_training_started':False})
    print('Phase6–9 hashes, official weights, manifests and free GPU preflight passed')


if __name__=='__main__':main()
