"""Unlabelled human review assets. Does not supply manual truth or precision statistics."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase11'
sys.path.insert(0,str(ROOT/'phase9'))
from common import csv_read,csv_write,json_write


def main():
    import cv2
    folder=P/'annotations';allrows=csv_read(folder/'annotation_manifest.csv');groups=defaultdict(list)
    for r in allrows:groups[int(r['original_row'])].append(r)
    selected=[]
    for sid,rows in groups.items():
        rows.sort(key=lambda r:int(r['keypoint0_index']))
        ordered=np.argsort([float(r['teacher_confidence']) for r in rows],kind='stable')
        chosen=set()
        for level,indices in enumerate(np.array_split(ordered,4)):
            n=min(5,len(indices));chosen.update(int(i) for i in np.random.default_rng(20261104+sid+level).choice(indices,size=n,replace=False))
        for i,r in enumerate(rows):
            r['selected_for_initial_review']=str(i in chosen)
            if i in chosen:selected.append(r)
    # These are Phase11 generated, still entirely pending. Replacing selection before any review.
    assert all(r['review_status']=='pending_human_review' and not r['reviewer_id'] and not r['decision'] for r in allrows)
    for path,rows in [(folder/'annotation_manifest.csv',allrows),(folder/'review_subset.csv',selected)]:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    scope=json.loads((P/'analysis/teacher_audit_scope.json').read_text())
    scope['selection']='stratified random: confidence quartiles within each pair,5 per stratum, seed20261104+row+quartile'
    (P/'analysis/teacher_audit_scope.json').write_text(json.dumps(scope,indent=2)+'\n')
    patches=folder/'patches';patches.mkdir(exist_ok=False)
    overviews=folder/'overviews';overviews.mkdir(exist_ok=False)
    for sid,rows in groups.items():
        u=cv2.imread(str(folder/f'images/row{sid}_uav.png'));m=cv2.imread(str(folder/f'images/row{sid}_map.png'))
        canvas=np.hstack([cv2.resize(u,(512,512)),m]);chosen=[r for r in selected if int(r['original_row'])==sid]
        for number,r in enumerate(chosen,1):
            x,y=float(r['teacher_uav_x']),float(r['teacher_uav_y']);xx,yy=float(r['teacher_map_x']),float(r['teacher_map_y'])
            a=tuple(np.round([x*2,y*2]).astype(int));b=tuple(np.round([xx+512,yy]).astype(int))
            color=(int(255*(1-float(r['teacher_confidence']))),220,int(255*float(r['teacher_confidence'])))
            cv2.line(canvas,a,b,color,1);cv2.circle(canvas,a,3,(0,255,255),1);cv2.circle(canvas,b,3,(0,255,255),1)
            cv2.putText(canvas,str(number),a,cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,255),1)
            cv2.putText(canvas,str(number),b,cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,255),1)
            def crop(im,point,size):
                pad=64;im=cv2.copyMakeBorder(im,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=(110,110,110))
                return cv2.resize(cv2.getRectSubPix(im,(size,size),(point[0]+pad,point[1]+pad)),(192,192),interpolation=cv2.INTER_NEAREST)
            patch=np.hstack([crop(u,(x,y),32),crop(m,(xx,yy),48)])
            cv2.drawMarker(patch,(96,96),(0,0,255),cv2.MARKER_CROSS,20,1)
            cv2.drawMarker(patch,(288,96),(0,0,255),cv2.MARKER_CROSS,20,1)
            patch=cv2.copyMakeBorder(patch,45,35,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
            cv2.putText(patch,f'row{sid} task{number} kp{r["keypoint0_index"]}:{r["keypoint1_index"]}',(5,18),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),1)
            cv2.putText(patch,'Teacher proposal, NOT human ground truth',(5,37),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),1)
            cv2.putText(patch,'native crops: UAV32px / map48px; gray=outside',(4,246),cv2.FONT_HERSHEY_SIMPLEX,.36,(0,0,0),1)
            path=patches/f"row{sid}_kp{r['keypoint0_index']}_{r['keypoint1_index']}.png"
            ok,enc=cv2.imencode('.png',patch);assert ok
            with path.open('xb') as f:f.write(enc.tobytes())
            r['patch_image']=str(path.relative_to(folder))
        cv2.rectangle(canvas,(0,0),(1024,32),(0,0,0),-1)
        cv2.putText(canvas,f'row{sid}: 20 unreviewed Teacher proposals; UAV display2x, map1x; labels are NOT GT',(6,23),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        ok,enc=cv2.imencode('.png',canvas);assert ok
        with (overviews/f'row{sid}_overview.png').open('xb') as f:f.write(enc.tobytes())
    html=Path(__file__).with_name('review_template.html').read_text()
    html=html.replace('__TASKS_JSON__',json.dumps(selected,ensure_ascii=False))
    with (folder/'review.html').open('x') as f:f.write(html)
    manual=[{'landmark_id':f'row{sid}:manual_slot{k}','original_row':sid,'uav_image':f'images/row{sid}_uav.png',
             'map_image':f'images/row{sid}_map.png','landmark_description':'','human_uav_x':'','human_uav_y':'','human_map_x':'','human_map_y':'',
             'visibility':'','occlusion':'','repeat_ambiguity':'','reviewer1_id':'','reviewer2_id':'','adjudicator_id':'','review_status':'empty_slot_not_GT'}
            for sid in groups for k in range(1,11)]
    csv_write(folder/'independent_landmark_template.csv',manual)
    json_write(P/'analysis/review_assets.json',{'review_tasks':len(selected),'proposal_manifest':len(allrows),'manual_GT_completed':False,
             'annotation_coordinate_system':'native zero-based pixel centers; UAV256x256/map512x512, no display scaling in CSV',
             'reviewer_pair_agreement_tolerance_px':2,'Teacher_correct_tolerance_per_image_px':3,
             'independent_landmark_slots':40,'slots_are_not_completed_correspondences':True})
    print('80 unreviewed patches,4 overviews,blinded review UI and empty manual-GT slots prepared')


if __name__=='__main__':main()
