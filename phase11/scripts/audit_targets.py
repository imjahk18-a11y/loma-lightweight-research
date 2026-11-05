"""CPU audit of preserved Teacher proposals. Produces NO human truth or precision."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import csv
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase11'
sys.path.insert(0,str(ROOT/'phase9'))
from common import csv_read,csv_write,json_write,sha
from dataset import Dataset
from diagnostics import distribution,project


def main():
    import torch
    import cv2
    torch.set_num_threads(2)
    protocol=json.loads((ROOT/'phase10/training/protocol.json').read_text())
    files=[Path(f) for f in protocol['training_files']]
    train=Dataset(ROOT/'phase9/data_v2/train_smoke.csv','train');rows={r['sample_id']:r for r in train.rows}
    point_rows=[];audits=[];subset=[];pictures=P/'annotations/images';pictures.mkdir(exist_ok=False)
    raw_images={}
    try:
        for path in files:
            assert sha(path)==protocol['target_sha256'][path.name]
            b=torch.load(path,map_location='cpu',weights_only=True);s=b['teacher_similarity'].float()[0]
            scores=s.softmax(-1)*s.softmax(-2);j=scores.argmax(-1);back=scores.argmax(-2)
            pairs=b['positive_pairs'].numpy();ii,jj=pairs.T;n=len(pairs)
            assert len(set(ii))==len(set(jj))==n
            mutual=(back[torch.as_tensor(jj)]==torch.as_tensor(ii)).numpy() & (j[torch.as_tensor(ii)].numpy()==jj)
            conf=scores[ii,jj].numpy();assert mutual.all() and (conf>.1-1e-6).all()
            p0=((b['keypoints0'][0]+1)*128-.5).numpy();p1=((b['keypoints1'][0]+1)*256-.5).numpy()
            a0,a1=p0[ii],p1[jj];H=np.asarray(b['audit']['target']['H'],float)
            e0=np.linalg.norm(project(H,a0)-a1,axis=1);e1=np.linalg.norm(project(np.linalg.inv(H),a1)-a0,axis=1)
            def normalizer(p):
                c=p.mean(0);scale=np.sqrt(2)/np.linalg.norm(p-c,axis=1).mean()
                return np.array([[scale,0,-scale*c[0]],[0,scale,-scale*c[1]],[0,0,1.]])
            normalized=normalizer(a1)@H@np.linalg.inv(normalizer(a0))
            corners=np.array([[0,0],[255,0],[255,255],[0,255]],float);den=np.c_[corners,np.ones(4)]@H[2]
            mapped=project(H,corners).astype(np.float32)
            sample=b['audit']['sample_id'];row=rows[sample];sid=int(row['row'])
            uav,block,identity=train.images(row)
            assert identity['uav_rgb_sha256']==b['audit']['image_identity']['uav_rgb_sha256']
            assert identity['block_rgb_sha256']==b['audit']['image_identity']['block_rgb_sha256']
            for name,im in [('uav',uav),('map',block)]:
                out=pictures/f'row{sid}_{name}.png';ok,encoded=cv2.imencode('.png',cv2.cvtColor(im,cv2.COLOR_RGB2BGR));assert ok
                with out.open('xb') as f:f.write(encoded.tobytes())
            ordered=np.argsort(conf,kind='stable');strata=np.array_split(ordered,4);point_stratum={};chosen=set()
            for level,indices in enumerate(strata):
                count=min(5,len(indices));selected=np.random.default_rng(20261104+sid+level).choice(indices,size=count,replace=False)
                for index in indices:point_stratum[int(index)]=(level,len(indices),count)
                chosen.update(int(v) for v in selected)
            for k,(i,match) in enumerate(pairs):
                level,pop,selected_n=point_stratum[k]
                r={'proposal_id':f'row{sid}:kp{int(i)}:{int(match)}','sample_id':sample,'original_row':sid,
                   'keypoint0_index':int(i),'keypoint1_index':int(match),
                   'teacher_uav_x':float(a0[k,0]),'teacher_uav_y':float(a0[k,1]),
                   'teacher_map_x':float(a1[k,0]),'teacher_map_y':float(a1[k,1]),
                   'teacher_confidence':float(conf[k]),'mutual':bool(mutual[k]),
                   'forward_residual_px_to_Teacher_H':float(e0[k]),'reverse_residual_px_to_Teacher_H':float(e1[k]),
                   'loss_weight':float(min(b['row_weights'][0,i],b['col_weights'][0,match])),
                   'confidence_stratum':level,'stratum_population_n':pop,'stratum_review_n':selected_n,
                   'selection_inclusion_weight':pop/selected_n,'selected_for_initial_review':k in chosen,
                   'uav_image':f'images/row{sid}_uav.png','map_image':f'images/row{sid}_map.png',
                   'review_status':'pending_human_review','reviewer_id':'','reviewer_role':'','reviewed_at':'',
                   'decision':'','human_uav_x':'','human_uav_y':'','human_map_x':'','human_map_y':'',
                   'visibility':'','occlusion':'','repeat_ambiguity':'','viewpoint_notes':'','reason':''}
                point_rows.append(r)
                if k in chosen:subset.append(r)
            details=b['audit']['target'];d0=distribution(a0,(256,256));d1=distribution(a1,(512,512))
            confidence_all=scores.max(-1).values[(torch.arange(2048)==back[j])].numpy()
            audit={'sample_id':sample,'original_row':sid,'pseudo_positive_count':n,'mutual_verified_count':int(mutual.sum()),
                   'accepted_conf_min':float(conf.min()),'accepted_conf_median':float(np.median(conf)),
                   'accepted_conf_P25':float(np.quantile(conf,.25)),'accepted_conf_P75':float(np.quantile(conf,.75)),
                   'all_mutual_conf_median':float(np.median(confidence_all)),
                   'pre_geometry_confident_count':details['mutual_confident_count'],
                   'symmetric_inlier_count':details['symmetric_inlier_count'],
                   'symmetric_inlier_ratio_vs_confident':details['symmetric_inlier_count']/details['mutual_confident_count'],
                   'forward_residual_median_px':float(np.median(e0)),'reverse_residual_median_px':float(np.median(e1)),
                   'UAV_hull_fraction':d0['hull_area_fraction'],'map_hull_fraction':d1['hull_area_fraction'],
                   'UAV_occupied4x4':d0['occupied_4x4'],'map_occupied4x4':d1['occupied_4x4'],
                   'UAV_duplicate_fraction':d0['duplicate_fraction'],'map_duplicate_fraction':d1['duplicate_fraction'],
                   'H_full_rank':bool(np.linalg.matrix_rank(H)==3),'H_raw_condition':float(np.linalg.cond(H)),
                   'H_point_normalized_condition':float(np.linalg.cond(normalized)),
                   'corner_denominator_same_sign':bool((den>0).all() or (den<0).all()),
                   'warped_quad_convex':bool(cv2.isContourConvex(mapped)),
                   'center_error_m_used_in_original_train_gate':details['offline_train_center_label_gate']['raw_error_m'],
                   'manual_review_selected':len(chosen),'human_reviewed_count':0,'human_precision':'','human_effective_correspondence_rate':'',
                   'GT_correspondence_claim':False,'risk_notes':'repeated roofs/road lines or vegetation; self-consistent H is not pixel GT'}
            audits.append(audit)
        csv_write(P/'teacher_target_audit.csv',audits)
        csv_write(P/'annotations/annotation_manifest.csv',point_rows)
        csv_write(P/'annotations/review_subset.csv',subset)
        json_write(P/'analysis/teacher_audit_scope.json',{'pairs':len(files),'proposals':len(point_rows),'human_review_subset':len(subset),
             'selection':'four confidence quartiles per pair; five seeded uniformly sampled proposals per stratum; seed20261104+row+quartile',
             'target_pixel_tolerance_native_UAV_px':3.,'target_pixel_tolerance_native_map_px':3.,
             'independent_reviewer_disagreement_tolerance_px':2.,'required_reviewers':2,
             'human_annotations_completed':False,'true_pixel_precision':None,
             'inference_heading_GT_used':False,'new_training_steps':0,
             'precision_denominator':'resolved visible judged proposals; report resolution coverage and stratification weights separately',
             'generalization_scope':'only464 selected Teacher proposals in four already-used training pairs'})
        print('4targets/464pseudo positives audited;80 human-review tasks prepared; no GT labels/statistics generated')
    finally:train.close()


if __name__=='__main__':main()
