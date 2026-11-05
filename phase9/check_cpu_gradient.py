"""One CPU autograd wiring check on official checkpoints and SYNTHETIC features.

No optimizer, parameter update, image matching benchmark or GPU use.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse
from dataclasses import replace
from pathlib import Path
import sys
from urllib.parse import urlparse
from common import ROOT,PATHS,sha,json_write


def run(out):
    import torch
    from adapter import MatcherAdapter
    from losses import score_distillation
    torch.set_num_threads(2);torch.manual_seed(20261103)
    if torch.cuda.is_available() or torch.cuda.is_initialized():raise RuntimeError('CPU-only check required')
    out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(ROOT/'scripts'))
    from benchmark import EXPECTED,source_identity
    import json
    if source_identity()!=json.loads((ROOT/'analysis/phase6_freeze.json').read_text())['source_hashes']:
        raise ValueError('Original sources changed')
    loaded={};previous=torch.hub.load_state_dict_from_url
    def cached(url,*args,**kwargs):
        name=kwargs.get('file_name') or Path(urlparse(url).path).name
        p=Path(PATHS['new_weights_cache'] if name=='loma_B128.pth' else PATHS['weights_cache'])/name
        if name not in EXPECTED or sha(p)!=EXPECTED[name]:raise ValueError('Missing/unverified checkpoint')
        loaded[name]={'path':str(p),'sha256':EXPECTED[name]}
        return torch.load(p,map_location='cpu',mmap=True,weights_only=True)
    torch.hub.load_state_dict_from_url=cached
    try:
        from vismatch.im_models.loma import LoMaMatcher
        from vismatch.import_sandbox import ImportSandbox
        sandbox=ImportSandbox.get('vismatch.im_models.loma')
        models=[];keys=[]
        for arch,name in [('LoMa-B','loma_B.pt'),('LoMa-B128','loma_B128.pth')]:
            wrapper=LoMaMatcher('cpu',16,arch=arch);model=wrapper.matcher
            state=torch.load(loaded[name]['path'],map_location='cpu',mmap=True,weights_only=True)
            result=model.load_state_dict(state,strict=True);keys.append({'arch':arch,'missing':result.missing_keys,'unexpected':result.unexpected_keys})
            model.float().eval();model.cfg=replace(model.cfg,mp=False,compile=False)
            with sandbox:
                from vismatch.utils import set_device_globals
                set_device_globals('loma',torch.device('cpu'),amp_dtype=torch.float32)
            for m in model.modules():
                if hasattr(m,'amp'):m.amp=False
                if hasattr(m,'amp_dtype'):m.amp_dtype=torch.float32
            models.append(model)
    finally:torch.hub.load_state_dict_from_url=previous
    teacher,student=models
    ta=MatcherAdapter(teacher,False);sa=MatcherAdapter(student,True)
    inventory=sa.parameter_inventory()
    assert inventory['total']==31784303 and inventory['trainable']==11255040
    assert all(n.startswith('transformers.') for n in inventory['trainable_names'])
    before={n:t.detach().clone() for n,t in student.state_dict().items()}
    # Deliberately inference-mode tensors: the adapter MUST convert these safely.
    with torch.inference_mode():
        k0=torch.rand(1,16,2)*1.8-.9;k1=torch.rand(1,16,2)*1.8-.9
        td0=torch.randn(1,16,256);td1=torch.randn(1,16,256)
        sd0=torch.randn(1,16,128);sd1=torch.randn(1,16,128)
    with torch.no_grad(),sandbox:
        reference=student(k0,k1,sd0,sd1)['scores']
        t=ta(k0,k1,td0,td1)
    output=sa(k0,k1,sd0,sd1)
    torch.testing.assert_close(output['scores'],reference,rtol=0,atol=0)
    result=score_distillation(output['similarity'],t['similarity'],torch.ones(1,16),torch.ones(1,16),torch.empty((0,2),dtype=torch.long),positive_weight=0.)
    result['loss'].backward()  # ONLY a connectivity test. Never optimizer.step().
    gradients={n:float(p.grad.abs().max()) for n,p in student.named_parameters() if p.grad is not None}
    assert gradients and all(n.startswith('transformers.') for n in gradients)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for n,p in student.named_parameters() if p.requires_grad)
    assert any(v>0 for v in gradients.values())
    assert all(p.grad is None for p in teacher.parameters())
    assert all(torch.equal(before[n],t) for n,t in student.state_dict().items())
    assert not teacher.training and not student._detector.training and not student._descriptor.training
    record={'passed':True,'device':'cpu','official_checkpoints_strict_loaded':keys,'checkpoints':loaded,
            'total_student_parameters':inventory['total'],'trainable_transformer_parameters':inventory['trainable'],
            'trainable_parameter_tensors':len(inventory['trainable_names']),'finite_gradient_tensors':len(gradients),
            'only_transformers_have_gradients':True,'teacher_gradients':False,
            'frozen_input_projection_posenc_assignment_detector_descriptor_gradients':False,
            'student_parameters_and_buffers_bitwise_unchanged':True,'adapter_eval_scores_exactly_equal_original_forward':True,
            'feature_input':'synthetic16keypoints; NOT real UAV descriptors or performance data',
            'inference_tensor_inputs_handled':True,'GPU_image_extraction_checked':False,
            'optimizer_created':False,'optimizer_steps':0,'training_experiment_executed':False,
            'synthetic_KL_value_not_accuracy':float(result['loss'].detach())}
    json_write(out/'gradient_cpu.json',record)
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
