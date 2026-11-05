"""Actual human exports only. No labels -> no precision. Two-person consensus required."""
import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import json
import math
import numpy as np
from common import ROOT,P,read_csv,write_csv,write_json,sha

ALIASES={'correct':'correct','incorrect':'incorrect','uncertain':'uncertain',
         'proposed_correct':'correct','proposed_incorrect':'incorrect','unverifiable':'uncertain'}


def validate_review(r,known):
    if r.get('proposal_id') not in known:raise ValueError('Unknown proposal ID')
    t=known[r['proposal_id']]
    if str(r.get('human_declaration','')).lower()!='true':raise ValueError('Actual human declaration required')
    if not str(r.get('reviewer_id','')).strip() or r.get('reviewer_role') not in ['reviewer1','reviewer2','adjudicator']:raise ValueError('Reviewer identity/role required')
    stamp=datetime.fromisoformat(r.get('reviewed_at','').replace('Z','+00:00'))
    if stamp.tzinfo is None:raise ValueError('Actual timezone-aware review time required')
    decision=ALIASES.get(r.get('decision'))
    if decision is None or not r.get('reason','').strip():raise ValueError('Decision and human reason required')
    if r.get('repeat_ambiguity') not in ['yes','no','uncertain']:raise ValueError('Repeat pattern field required')
    if r.get('visibility') not in ['both_visible','occluded','uncertain']:raise ValueError('Visibility required')
    points={}
    for image,side in [('uav',256),('map',512)]:
        coords=[r.get(f'human_{image}_{axis}','') for axis in ['x','y']]
        if coords==['','']:continue
        if '' in coords:raise ValueError('Incomplete coordinate pair')
        coords=[float(v) for v in coords]
        if not all(math.isfinite(v) and 0<=v<side for v in coords):raise ValueError('Out of image or nonfinite human coordinates')
        points[image]=coords
    if decision!='uncertain':
        if len(points)!=2 or r['visibility']!='both_visible':raise ValueError('Visible same landmark must be clicked in both images')
        e0=math.dist(points['uav'],[float(t['teacher_uav_x']),float(t['teacher_uav_y'])])
        e1=math.dist(points['map'],[float(t['teacher_map_x']),float(t['teacher_map_y'])])
        if e0>3 or (decision=='correct' and e1>3) or (decision=='incorrect' and e1<=3):raise ValueError('Human label inconsistent with predeclared query/3px criterion')
    return {k:r.get(k,'') for k in ['proposal_id','reviewer_id','reviewer_role','reviewed_at','visibility','repeat_ambiguity','reason']}|{'decision':decision,'points':points}


def reconcile(records):
    by=defaultdict(dict)
    for r in records:
        seen=by[r['proposal_id']]
        if r['reviewer_id'] in seen and seen[r['reviewer_id']]!=r:raise ValueError('Conflicting duplicate exports from same reviewer; submit one explicit final version')
        seen[r['reviewer_id']]=r
    final={};pending=[]
    for pid,reviewers in by.items():
        rs=list(reviewers.values());ind=[r for r in rs if r['reviewer_role']!='adjudicator']
        adj=[r for r in rs if r['reviewer_role']=='adjudicator']
        if len(ind)!=2 or {r['reviewer_role'] for r in ind}!={'reviewer1','reviewer2'}:
            pending.append({'proposal_id':pid,'reason':'require exactly two distinct independent reviewers/roles'});continue
        a,b=ind
        agreement=a['decision']==b['decision'] and (a['decision']=='uncertain' or all(math.dist(a['points'][im],b['points'][im])<=2 for im in ['uav','map']))
        if len(adj)>1:raise ValueError('Provide one final adjudication, preserving prior records separately')
        if not agreement and not adj:pending.append({'proposal_id':pid,'reason':'decision/coordinate conflict; actual third-person adjudication required'});continue
        chosen=adj[0] if adj else a
        repeat=chosen['repeat_ambiguity'] if adj else a['repeat_ambiguity'] if a['repeat_ambiguity']==b['repeat_ambiguity'] else 'uncertain'
        final[pid]={'proposal_id':pid,'decision':chosen['decision'],'repeat_ambiguity':repeat,
                    'review_status':'human_adjudicated' if adj else 'two_human_consensus',
                    'human_reviewer_ids':','.join(sorted(reviewers)),'human_reviewed_at':max(r['reviewed_at'] for r in rs)}
    return final,pending


def wilson(p,n):
    if n<=0:return None,None
    z=1.959963984540054;d=1+z*z/n;c=(p+z*z/(2*n))/d;r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,c-r),min(1,c+r)


def metrics(sample,labels):
    judged=[(r,labels[r['proposal_id']]) for r in sample if r['proposal_id'] in labels]
    out={'sample_n':len(sample),'human_final_n':len(judged),'pending_n':len(sample)-len(judged),
         'correct_n':sum(l['decision']=='correct' for _,l in judged),'incorrect_n':sum(l['decision']=='incorrect' for _,l in judged),
         'uncertain_n':sum(l['decision']=='uncertain' for _,l in judged)}
    resolved=[(r,l) for r,l in judged if l['decision']!='uncertain']
    keys=['precision','precision_Wilson95_low','precision_Wilson95_high','weighted_precision','weighted_precision_Kish_Wilson95_low',
          'weighted_precision_Kish_Wilson95_high','resolved_Kish_effective_n','weighted_uncertain_rate','weighted_effective_correct_rate',
          'weighted_wrong_inclusion_rate','repeat_error_share_among_incorrect','weighted_repeat_error_share_among_incorrect']
    out.update({k:None for k in keys})
    if not judged:return out
    ws=lambda r:float(r['selection_inclusion_weight'])
    total=sum(ws(r) for r,_ in judged);den=sum(ws(r) for r,_ in resolved)
    out['weighted_uncertain_rate']=sum(ws(r) for r,l in judged if l['decision']=='uncertain')/total
    out['weighted_effective_correct_rate']=sum(ws(r) for r,l in judged if l['decision']=='correct')/total
    out['weighted_wrong_inclusion_rate']=sum(ws(r) for r,l in judged if l['decision']=='incorrect')/total
    if resolved:
        n=len(resolved);p=sum(l['decision']=='correct' for _,l in resolved)/n;out['precision']=p
        out['precision_Wilson95_low'],out['precision_Wilson95_high']=wilson(p,n)
        wp=sum(ws(r) for r,l in resolved if l['decision']=='correct')/den;neff=den*den/sum(ws(r)**2 for r,_ in resolved)
        out['weighted_precision']=wp;out['resolved_Kish_effective_n']=neff
        out['weighted_precision_Kish_Wilson95_low'],out['weighted_precision_Kish_Wilson95_high']=wilson(wp,neff)
    wrong=[(r,l) for r,l in judged if l['decision']=='incorrect']
    if wrong:
        out['repeat_error_share_among_incorrect']=sum(l['repeat_ambiguity']=='yes' for _,l in wrong)/len(wrong)
        out['weighted_repeat_error_share_among_incorrect']=sum(ws(r) for r,l in wrong if l['repeat_ambiguity']=='yes')/sum(ws(r) for r,_ in wrong)
    return out


def load_reviews(paths,known):
    records=[]
    for path in paths:
        if path.suffix.lower()=='.json':
            content=json.loads(path.read_text());rows=content.get('reviews') if isinstance(content,dict) else content
            if not isinstance(rows,list):raise ValueError('Expected actual reviews array')
        else:rows=read_csv(path)
        records.extend(validate_review(r,known) for r in rows)
    return records


def analyze(paths,out,calibration=None):
    if out.exists():raise FileExistsError('Use a new output directory')
    universe=read_csv(P/'annotations/candidate_universe.csv');known={r['proposal_id']:r for r in universe}
    records=load_reviews(paths,known);labels,pending=reconcile(records)
    panels={'legacy80':read_csv(P/'annotations/legacy80.csv'),'expanded_probability':read_csv(P/'annotations/expanded_panel.csv')}
    rule=None
    if calibration:
        rule=json.loads(calibration.read_text())
        if rule.get('rule_frozen') is not True or not rule.get('calibration_sample_ids') or not rule.get('human_label_provenance_sha256'):raise ValueError('Frozen human-derived calibration provenance required')
        if not set(rule.get('kept_confidence_bins',[]))<=set(r['confidence_bin'] for r in universe):raise ValueError('Unknown calibrated confidence bin')
        if not set(rule['calibration_sample_ids'])<=set(r['sample_id'] for r in universe):raise ValueError('Calibration scenes outside auditable four-pair scope')
        if rule.get('human_label_provenance_sha256') not in [sha(path) for path in paths]:raise ValueError('Calibration must reference a supplied actual human export')
        used=[l for pid,l in labels.items() if known[pid]['sample_id'] in rule['calibration_sample_ids']]
        if not used:raise ValueError('No two-human calibration labels available')
    report=[]
    axes={'overall':lambda r:'all','image_pair':lambda r:r['original_row'],'confidence_bin':lambda r:r['confidence_bin'],
          'magsac_inlier':lambda r:r['magsac_inlier'] or 'not_evaluated','uav_region':lambda r:r['uav_region'],'map_region':lambda r:r['map_region']}
    for panel,rs in panels.items():
        for axis,fun in axes.items():
            groups=defaultdict(list)
            for r in rs:groups[fun(r)].append(r)
            for group,sub in sorted(groups.items()):report.append({'panel':panel,'axis':axis,'group':group,**metrics(sub,labels),
                 'interpretation':'conditional visible human precision; partial labels have response bias; Wilson/Kish intervals approximate, ignore scene/spatial dependence'})
    maskrows=[]
    for mask in 'ABCD':
        selected=[r for r in universe if (r[f'mask_{mask}']=='True' if mask!='D' else rule is not None and r['mask_C']=='True' and r['confidence_bin'] in rule['kept_confidence_bins'])]
        # D calibration/evaluation separation by complete image pair/scene, never same-point holdout.
        sample=[r for r in panels['expanded_probability'] if r['proposal_id'] in {v['proposal_id'] for v in selected} and (mask!='D' or r['sample_id'] not in rule['calibration_sample_ids'])]
        available={r['proposal_id'] for r in selected};unreviewed=sum(pid not in labels for pid in available)
        maskrows.append({'mask':mask,'status':'not_configured_pending_human_calibration' if mask=='D' and rule is None else 'automatic_selector_not_GT',
              'selected_pseudo_candidates':len(selected) if mask!='D' or rule else None,
              'unreviewed_candidate_count':unreviewed if mask!='D' or rule else None,
              'unreviewed_candidate_fraction':unreviewed/len(selected) if selected else None,
              **metrics(sample,labels),'rates_scope':'expanded probability panel only; D excludes calibration image pairs; no generalization certificate'})
    out.mkdir(parents=True)
    write_csv(out/'quality_by_group.csv',report);write_csv(out/'mask_comparison.csv',maskrows)
    fields=['proposal_id','decision','repeat_ambiguity','review_status','human_reviewer_ids','human_reviewed_at']
    write_csv(out/'human_consensus.csv',list(labels.values()),fields)
    write_json(out/'pending_conflicts.json',pending)
    write_json(out/'scope.json',{'actual_human_files':{str(p):sha(p) for p in paths},'actual_human_records':len(records),'final_human_labels':len(labels),
        'precision_computed':any(l['decision']!='uncertain' for l in labels.values()),'human_coverage_metrics_available':bool(labels),'calibration_used':str(calibration) if calibration else None,
        'no_human_labels_means_all_precision_fields_null':not labels,
        'same_4_preselected_pairs_only':True,'panels_must_not_be_pooled':True,'uncertain_is_not_incorrect':True,
        'CI_limit':'Wilson/Kish sensitivity intervals; conditional on visible/resolved points, ignores clustering and nonresponse; no all-city precision claim',
        'selection_status':'partial panel reviews are descriptive respondents only; complete panel before design-weighted interpretation'})
    return len(labels)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--reviews',type=Path,action='append',default=[])
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--calibration',type=Path)
    a=parser.parse_args();print('Final human labels:',analyze(a.reviews,a.out,a.calibration))
