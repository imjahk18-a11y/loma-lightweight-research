"""CPU-only cached-Teacher audit/sample preparation. No model or GT-based selection."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import json
from collections import Counter,defaultdict
import numpy as np
from common import ROOT,P,sha,read_csv,write_csv,write_json,conf_bin,cell


def main():
    import torch,cv2
    torch.set_num_threads(2)
    seals={}
    for phase,path,base in [('phase6','PHASE6_ARTIFACT_SHA256.json',ROOT),('phase7','phase7/ARTIFACT_SHA256.json',ROOT)]+[(f'phase{i}',f'phase{i}/ARTIFACT_SHA256.json',ROOT/f'phase{i}') for i in range(8,12)]:
        entries=json.loads((ROOT/path).read_text())
        for name,h in entries.items():assert sha(base/name)==h,(phase,name)
        seals[phase]={'manifest':str(ROOT/path),'manifest_sha256':sha(ROOT/path),'base':str(base),'files':len(entries)}
    write_json(P/'analysis/protected_before.json',seals)
    protocol=json.loads((ROOT/'phase10/training/protocol.json').read_text())
    images=P/'annotations/images';images.mkdir(exist_ok=False)
    old=read_csv(ROOT/'phase11/annotations/review_subset.csv');old_ids={r['proposal_id'] for r in old}
    old_population=read_csv(ROOT/'phase11/annotations/annotation_manifest.csv')
    rows=[];pair_audit=[]
    for file in protocol['training_files']:
        assert sha(file)==protocol['target_sha256'][__import__('pathlib').Path(file).name]
        b=torch.load(file,map_location='cpu',weights_only=True)
        s=b['teacher_similarity'][0].float();scores=s.softmax(-1)*s.softmax(-2)
        values,js=scores.max(-1);back=scores.argmax(-2)
        p0=((b['keypoints0'][0]+1)*128-.5).numpy();p1=((b['keypoints1'][0]+1)*256-.5).numpy()
        idx=np.flatnonzero((values>.1).numpy());j=js.numpy()[idx]
        valid=((p0[idx]>=0)&(p0[idx]<256)).all(1)&((p1[j]>=0)&(p1[j]<512)).all(1)
        idx,j=idx[valid],j[valid];mutual=back.numpy()[j]==idx
        mi,mj=idx[mutual],j[mutual]
        cv2.setRNGSeed(b['audit']['target']['policy']['seed'])
        H,raw=cv2.findHomography(p0[mi],p1[mj],cv2.USAC_MAGSAC,3.,maxIters=2000,confidence=.995)
        assert np.allclose(H,np.asarray(b['audit']['target']['H']),atol=1e-8,rtol=1e-8)
        raw_pairs={(int(i),int(jj)) for i,jj,inl in zip(mi,mj,raw[:,0]) if inl}
        saved_pairs={tuple(v) for v in b['positive_pairs'].tolist()}
        def project(h,p):
            v=np.c_[p,np.ones(len(p))]@h.T
            return v[:,:2]/v[:,2:]
        forward=np.linalg.norm(project(H,p0[idx])-p1[j],axis=1)
        reverse=np.linalg.norm(project(np.linalg.inv(H),p1[j])-p0[idx],axis=1)
        recomputed={(int(i),int(jj)) for i,jj,m,e in zip(idx,j,mutual,reverse) if m and (int(i),int(jj)) in raw_pairs and e<=3}
        assert recomputed==saved_pairs
        sid=b['audit']['original_row']
        for image in ['uav','map']:
            (images/f'row{sid}_{image}.png').symlink_to(ROOT/f'phase11/annotations/images/row{sid}_{image}.png')
        for k,(i,jj) in enumerate(zip(idx,j)):
            pid=f'row{sid}:kp{i}:{jj}';c=float(values[i])
            rows.append({'proposal_id':pid,'sample_id':b['audit']['sample_id'],'original_row':sid,
                'keypoint0_index':int(i),'keypoint1_index':int(jj),'teacher_uav_x':float(p0[i,0]),'teacher_uav_y':float(p0[i,1]),
                'teacher_map_x':float(p1[jj,0]),'teacher_map_y':float(p1[jj,1]),'teacher_confidence':c,
                'confidence_bin':conf_bin(c),'mutual':bool(mutual[k]),
                'magsac_inlier':bool((int(i),int(jj)) in raw_pairs) if mutual[k] else '',
                'magsac_membership_source':'CPU replay, saved H and final positive set verified' if mutual[k] else 'not submitted to original MAGSAC',
                'geometric_pass':(int(i),int(jj)) in saved_pairs,
                'forward_residual_px':float(forward[k]),'reverse_residual_px':float(reverse[k]),
                'uav_region':cell(p0[i,0],p0[i,1],256),'map_region':cell(p1[jj,0],p1[jj,1],512),
                'uav_image':f'images/row{sid}_uav.png','map_image':f'images/row{sid}_map.png',
                'mask_A':True,'mask_B':bool(mutual[k]),'mask_C':(int(i),int(jj)) in saved_pairs,
                'review_status':'pending_human_review','decision':'','reviewer_id':'','reviewed_at':''})
        pair_audit.append({'original_row':sid,'confidence_top1':len(idx),'mutual_confident':len(mi),'MAGSAC_inliers_CPU_replay':len(raw_pairs),
                           'geometric_final_positives':len(saved_pairs),'H_replay_matches_saved':True})
    assert sum(r['mask_C'] for r in rows)==464 and old_ids<=set(r['proposal_id'] for r in rows)
    byid={r['proposal_id']:r for r in rows}
    # Separate probability sample. Do not pool its inclusion weights with the old panel.
    strata=defaultdict(list)
    for r in rows:strata[(r['original_row'],r['geometric_pass'],r['confidence_bin'],r['uav_region'])].append(r)
    extra=[]
    for n,(key,rs) in enumerate(sorted(strata.items())):
        rs.sort(key=lambda r:r['proposal_id']);count=min(2,len(rs))
        draw=np.random.default_rng(20261112+n).choice(len(rs),size=count,replace=False)
        for i in draw:
            r=dict(rs[int(i)]);r.update(panel='expanded_probability',stratum_id='|'.join(map(str,key)),
                stratum_population_n=len(rs),stratum_review_n=count,selection_inclusion_weight=len(rs)/count)
            extra.append(r)
    original=[]
    for r in old:
        v=dict(byid[r['proposal_id']]);v.update(panel='legacy80',stratum_id=f"{r['original_row']}|quartile{r['confidence_stratum']}",
            stratum_population_n=int(r['stratum_population_n']),stratum_review_n=int(r['stratum_review_n']),selection_inclusion_weight=float(r['selection_inclusion_weight']))
        original.append(v)
    write_csv(P/'annotations/candidate_universe.csv',rows)
    write_csv(P/'annotations/legacy80.csv',original)
    write_csv(P/'annotations/expanded_panel.csv',extra)
    # UI deduplicates work, but panel membership/weights remain in separate manifests.
    combined={r['proposal_id']:dict(r) for r in original+extra}
    for pid,r in combined.items():r['panels']=','.join(name for name,rs in [('legacy80',original),('expanded_probability',extra)] if any(v['proposal_id']==pid for v in rs))
    write_csv(P/'annotations/review_tasks.csv',list(combined.values()))
    representation=[]
    for panel,pop,sample in [('legacy80',[byid[r['proposal_id']] for r in old_population],original),('expanded_probability',rows,extra)]:
        for axis in ['original_row','confidence_bin','uav_region','map_region','magsac_inlier','geometric_pass']:
            totals=Counter(str(r[axis]) for r in pop);seen=Counter(str(r[axis]) for r in sample)
            for k,n in sorted(totals.items()):
                representation.append({'panel':panel,'axis':axis,'category':k,'population_count':n,'sample_count':seen[k],
                    'population_fraction':n/len(pop),'sample_fraction':seen[k]/len(sample),'unrepresented':seen[k]==0})
    write_csv(P/'analysis/representativeness.csv',representation)
    write_json(P/'analysis/preparation.json',{'source_pairs':4,'universe':len(rows),'legacy80':80,'expanded_panel':len(extra),
        'overlap':len(old_ids&{r['proposal_id'] for r in extra}),'unique_review_tasks':len(combined),'pair_audit':pair_audit,
        'environment':{'torch':torch.__version__,'opencv':cv2.__version__,'numpy':np.__version__,'device':'CPU'},
        'teacher_target_sha256':protocol['target_sha256'],
        'selection_uses_GT_or_success':False,'candidate_universe':'row-best confidence >0.1 with image bounds, within four previously selected training pairs',
        'limitations':['no below-confidence0.1 precision coverage','four pairs were previously selected by Teacher+geometry+center-label gate',
                      'all legacy80 are geometric inliers; no inlier/outlier precision contrast from legacy80 alone',
                      'expanded panel is a separate estimator; do not pool weights or claim all-city representativeness'],
        'human_precision':None,'human_labels_completed':0,'GPU_calls':0,'optimizer_steps':0})
    write_json(P/'annotations/tasks.json',list(combined.values()))
    print(json.dumps({'universe':len(rows),'expanded':len(extra),'tasks':len(combined),'pairs':pair_audit},indent=2))


if __name__=='__main__':main()
