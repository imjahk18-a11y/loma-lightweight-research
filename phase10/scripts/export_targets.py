"""Actual5pair Teacher target export with additional score/order and visual audits."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import json
import sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase10'
sys.path.insert(0,str(ROOT/'phase9'))
from common import json_write
from dataset import Dataset


def main():
    import torch
    import numpy as np
    import cv2
    import adapter
    import export_teacher_targets
    original_extract=adapter.extract_shared;OriginalAdapter=adapter.MatcherAdapter
    feature_audits=[];teacher_audits=[]
    def extract(teacher,student,im0,im1,n):
        f=original_extract(teacher,student,im0,im1,n)
        with torch.inference_mode():s=OriginalAdapter(student,False)(f.k0,f.k1,f.student0,f.student1)
        feature_audits.append({'shared_keypoint_hash':f.keypoint_hash(),
           'keypoints0_shape':list(f.k0.shape),'keypoints1_shape':list(f.k1.shape),
           'teacher_descriptor_shape':list(f.teacher0.shape),'student_descriptor_shape':list(f.student0.shape),
           'student_score_shape':list(s['scores'].shape),'student_score_dtype':str(s['scores'].dtype),
           'Student_finite':bool(torch.isfinite(s['scores']).all()),'same_order_by_construction':True})
        return f
    class AuditedTeacher(OriginalAdapter):
        def forward(self,*args,**kwargs):
            with torch.inference_mode():r=super().forward(*args,**kwargs)
            scores=r['scores'][0]
            v,j=scores.max(-1);back=scores.argmax(-2)
            mutual=torch.arange(len(j),device=j.device)==back[j]
            vals=v[mutual]
            teacher_audits.append({'teacher_score_shape':list(r['scores'].shape),'teacher_score_dtype':str(r['scores'].dtype),
                 'Teacher_finite':bool(torch.isfinite(r['scores']).all()),'mutual_count':int(mutual.sum()),
                 'Teacher_torch_inference_mode':True,
                 'mutual_confidence_quantiles':torch.quantile(vals,vals.new_tensor([0.,.25,.5,.75,1.])).cpu().tolist() if len(vals) else [],
                 'mutual_confident_gt01':int((mutual&(v>.1)).sum())})
            return r
    adapter.extract_shared=extract;adapter.MatcherAdapter=AuditedTeacher
    manifest=ROOT/'phase9/data_v2/train_smoke.csv';data=Dataset(manifest,'train')
    try:
        a=SimpleNamespace(out=P/'targets',gpu='0',manifest=manifest,center_gate_m=10.)
        export_teacher_targets.export(a,data)
        logs=[json.loads(line) for line in (P/'targets/targets.jsonl').read_text().splitlines()]
        assert len(logs)==len(feature_audits)==len(teacher_audits)==5
        rich=[];canvases=[]
        for row,log,features,teacher in zip(data.rows,logs,feature_audits,teacher_audits):
            assert features['shared_keypoint_hash']==log['keypoint_order_sha256']
            assert teacher['teacher_score_shape']==features['student_score_shape']==[1,2048,2048]
            entry={**log,**features,**teacher};rich.append(entry)
            uav,block,_=data.images(row)
            canvas=np.hstack([cv2.cvtColor(cv2.resize(uav,(512,512)),cv2.COLOR_RGB2BGR),cv2.cvtColor(block,cv2.COLOR_RGB2BGR)])
            if log.get('file'):
                blob=torch.load(P/'targets'/log['file'],map_location='cpu',weights_only=True)
                k0=((blob['keypoints0'][0]+1)*128-.5).numpy();k1=((blob['keypoints1'][0]+1)*256-.5).numpy()
                positive=blob['positive_pairs'].numpy()
                for index in np.linspace(0,len(positive)-1,min(30,len(positive)),dtype=int):
                    i,j=positive[index];a0=tuple(np.round(k0[i]*2).astype(int));a1=tuple(np.round(k1[j]+[512,0]).astype(int))
                    cv2.line(canvas,a0,a1,(180,200,40),1);cv2.circle(canvas,a0,3,(0,255,255),-1);cv2.circle(canvas,a1,3,(0,255,255),-1)
            target=log['target'];H=target['H']
            truth=(int(512+256+128*float(row['x_norm'])),int(256+128*float(row['y_norm'])))
            cv2.drawMarker(canvas,truth,(0,255,0),cv2.MARKER_CROSS,20,3)
            if H is not None:
                H=np.asarray(H);q=H@np.array([128.,128.,1.]);q=q[:2]/q[2]
                cv2.circle(canvas,(int(q[0]+512),int(q[1])),10,(0,0,255),2)
            title=f"row{row['row']} accepted={target['accepted_pair']} positives={target['trusted_pseudo_positive_count']} center_m={target['offline_train_center_label_gate']['raw_error_m']}"
            cv2.rectangle(canvas,(0,0),(1024,48),(0,0,0),-1);cv2.putText(canvas,title[:115],(8,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
            cv2.putText(canvas,'UAV display2x | green=training center label; red=Teacher center; lines=pseudo matches',(8,43),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
            ok,encoded=cv2.imencode('.png',canvas);assert ok
            with (P/'targets'/f"review_row{row['row']}.png").open('xb') as out:out.write(encoded.tobytes())
            canvases.append(canvas)
        json_write(P/'analysis/target_detailed_audit.json',rich)
        ok,encoded=cv2.imencode('.png',np.vstack(canvases));assert ok
        with (P/'targets/review_contact_sheet.png').open('xb') as out:out.write(encoded.tobytes())
        json_write(P/'analysis/target_export_QA.json',{'passed':True,'actual_pairs':5,'shared_order_checked':True,
                    'teacher_and_student_score_shape':[1,2048,2048],'QA_student_matcher_extra_compute_in_generation_time':True,
                    'true_correspondence_precision_GT_available':False})
    finally:data.close();adapter.extract_shared=original_extract;adapter.MatcherAdapter=OriginalAdapter


if __name__=='__main__':main()
