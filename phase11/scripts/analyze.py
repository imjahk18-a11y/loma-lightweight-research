"""Exploratory paired2x2 comparison; distinguish self-consistency from pixel truth."""
import csv
import json
import sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest,spearmanr
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase11'
sys.path.insert(0,str(ROOT/'phase9'))
from common import csv_read,csv_write,json_write,sha
from analyze_settings import read_run,paired_bootstrap,spatial_sensitivity

PATHS={'A':ROOT/'phase10/runs_unique100/dev_b128','B':ROOT/'phase10/runs_unique100/dev_t015',
       'C':ROOT/'phase10/runs_unique100/dev_pilot_student','D':P/'runs/D_pilot_t015'}


def diagnostics(folder):
    return {r['sample_id']:r for r in (json.loads(line) for line in (folder/'diagnostics.jsonl').read_text().splitlines()) if r['repetition']==0}


def pairs(diag):
    points=np.c_[diag['matched_points0'],diag['matched_points1']].astype(np.float32) if diag['matched_points0'] else np.empty((0,4),np.float32)
    return {p.tobytes():bool(inlier) for p,inlier in zip(points,diag['inlier_mask'])}


def main(report_out=None):
    report = Path(report_out) if report_out is not None else P
    (report/'analysis').mkdir(parents=True,exist_ok=True)
    tables={};raw={};diags={};summaries=[]
    for name,folder in PATHS.items():
        measured,unique=read_run(folder);tables[name]=unique;raw[name]=measured;diags[name]=diagnostics(folder)
        assert len(unique)==100 and len(measured)==500 and len(diags[name])==100
        r0=[v['raw'] for v in unique.values()];times=np.array([float(r['compute_e2e_ms']) for r in measured])
        success=sum(r['success_10m']=='True' for r in r0)
        summaries.append({'condition':name,'model':'official_B128' if name in ['A','B'] else 'readonly_Pilot_B128',
              'threshold':.1 if name in ['A','C'] else .15,'keypoints':2048,'unique_images':100,'unique_scenes':75,
              'timing_rows':500,'success_count':success,'success_pct':success,
              'mean_error_m':np.mean([float(r['position_error_m']) for r in r0]),'median_error_m':np.median([float(r['position_error_m']) for r in r0]),
              'mean_matches':np.mean([int(r['n_match']) for r in r0]),'median_matches':np.median([int(r['n_match']) for r in r0]),
              'mean_inliers':np.mean([int(r['n_inl']) for r in r0]),'median_inliers':np.median([int(r['n_inl']) for r in r0]),
              'mean_inlier_ratio':np.mean([float(r['inlier_ratio']) for r in r0]),
              'valid_pose_count':sum(r['status']=='ok' for r in r0),
              'success_with_pose':sum(r['success_10m']=='True' and r['status']=='ok' for r in r0),
              'success_from_no_pose_center_fallback':sum(r['success_10m']=='True' and r['status']!='ok' for r in r0),
              'H_full_rank_count':sum(d['homography']['H_full_rank'] for d in diags[name].values()),
              'mean_match_UAV_hull':np.mean([d['matches0']['hull_area_fraction'] for d in diags[name].values()]),
              'mean_inlier_UAV_hull':np.mean([d['inliers0']['hull_area_fraction'] for d in diags[name].values()]),
              'mean_latency_ms':times.mean(),'median_latency_ms':np.median(times),'P95_latency_ms':np.quantile(times,.95),'FPS':1000/times.mean(),
              'peak_allocated_MiB':max(float(r['gpu_peak_allocated_mib']) for r in measured),
              'peak_reserved_MiB':max(float(r['gpu_peak_reserved_mib']) for r in measured),
              'source':str(folder.relative_to(ROOT)),'measurement_session':'Phase10_reused' if name!='D' else 'Phase11_new',
              'timing_cross_session_caveat':True})
    names=sorted(tables['A']);groups=[tables['A'][s]['raw']['scene_id'] for s in names]
    for key in ['B','C','D']:
        assert set(tables[key])==set(names)
        for s in names:
            assert all(tables['A'][s]['raw'][field]==tables[key][s]['raw'][field] for field in ['row','gt_x','gt_y','uav_rgb_sha256','block_rgb_sha256','angle','scale','magsac_threshold','keypoints','dtype'])
            assert all(diags['A'][s][field]==diags[key][s][field] for field in ['keypoints0','keypoints1'])
    contrasts=[('C','A','distillation_at_t010'),('D','B','distillation_at_t015'),
               ('B','A','threshold_official'),('D','C','threshold_pilot'),('D','A','combined'),('C','B','equal_aggregate_different_configuration')]
    stats=[];transitions=[]
    def outcome(key):return np.array([tables[key][s]['success'] for s in names])
    y={key:outcome(key) for key in tables}
    for c,b,label in contrasts:
        delta=y[c].astype(float)-y[b].astype(float);ci,scene=paired_bootstrap(delta,groups);spatial,p_sp,nblock=spatial_sensitivity(delta,groups)
        gained=int((y[c]&~y[b]).sum());lost=int((y[b]&~y[c]).sum());p=binomtest(gained,gained+lost).pvalue if gained+lost else 1.
        stats.append({'contrast':label,'candidate':c,'reference':b,'delta_success_pp':100*delta.mean(),
             'paired_CI95_low_pp':100*ci[0],'paired_CI95_high_pp':100*ci[1],
             'scene_CI95_low_pp':100*scene[0],'scene_CI95_high_pp':100*scene[1],
             'spatial_CI95_low_pp':100*spatial[0],'spatial_CI95_high_pp':100*spatial[1],
             'recovered':gained,'regressed':lost,'McNemar_p':p,'Holm6_p':None,'spatial_sign_flip_p':p_sp})
        for s in names:
            a=tables[b][s]['raw'];v=tables[c][s]['raw'];bs=a['success_10m']=='True';cs=v['success_10m']=='True'
            transitions.append({'contrast':label,'sample_id':s,'scene_id':a['scene_id'],'baseline':b,'candidate':c,
                     'baseline_success':bs,'candidate_success':cs,'recovered':cs and not bs,'regressed':bs and not cs,
                     'baseline_pose_valid':a['status']=='ok','candidate_pose_valid':v['status']=='ok',
                     'error_delta_m':float(v['position_error_m'])-float(a['position_error_m']),
                     'inlier_delta':int(v['n_inl'])-int(a['n_inl']),'match_delta':int(v['n_match'])-int(a['n_match'])})
    order=sorted(range(len(stats)),key=lambda i:stats[i]['McNemar_p']);previous=0.
    for rank,i in enumerate(order):previous=max(previous,min(1.,stats[i]['McNemar_p']*(6-rank)));stats[i]['Holm6_p']=previous
    interaction=(y['D'].astype(float)-y['C'])-(y['B'].astype(float)-y['A'])
    ci,scene=paired_bootstrap(interaction,groups);spatial,p,n=spatial_sensitivity(interaction,groups)
    interaction_result={'definition':'(D-C)-(B-A) = (D-B)-(C-A)', 'difference_in_differences_pp':100*interaction.mean(),
              'paired_CI95_pp':[100*x for x in ci],'scene_CI95_pp':[100*x for x in scene],
              'spatial_CI95_pp':[100*x for x in spatial],'spatial_sign_flip_p':p,'scope':'exploratory selected development100, not causal generalization'}
    filtering=[];failure=[];inlier_relations=[]
    for b,c in [('A','B'),('C','D')]:
        for s in names:
            lo,hi=pairs(diags[b][s]),pairs(diags[c][s]);removed=set(lo)-set(hi);added=set(hi)-set(lo)
            filtering.append({'reference':b,'higher_threshold':c,'sample_id':s,'set_nested':not added,
                'matches_t010':len(lo),'matches_t015':len(hi),'removed_count':len(removed),'unexpected_added_count':len(added),
                'removed_baseline_H_inliers':sum(lo[k] for k in removed),
                'retained_baseline_H_inliers':sum(lo[k] for k in set(lo)&set(hi)),
                'new_H_inliers':sum(hi.values()),'removed_true_GT_matches':'',
                'removed_confidence_interval_if_nested':'FP32 score in(0.10,0.15]' if not added else 'cannot_infer',
                'correct_correspondence_claim':False})
    fullrows={r['sample_id']:r for r in csv_read(ROOT/'phase10/runs_unique100/dev_full/samples.csv') if r['repetition']=='0'}
    teacher_compare={}
    for key in ['A','B','C','D']:
        counters=Counter()
        for s in names:
            r=tables[key][s]['raw'];d=diags[key][s];teacher=fullrows[s]['success_10m']=='True';student=r['success_10m']=='True'
            counters['both_success' if teacher and student else 'Teacher_only' if teacher else 'Student_only' if student else 'both_fail']+=1
            no_pose=r['status']!='ok';low=int(r['n_match'])<4
            failure.append({'condition':key,'sample_id':s,'scene_id':r['scene_id'],'success_10m':student,'position_error_m':r['position_error_m'],
                  'n_match':r['n_match'],'n_inl':r['n_inl'],'inlier_ratio':r['inlier_ratio'],
                  'no_pose':no_pose,'below_four_correspondences':low,
                  'H_exists':d['homography']['H_exists'],'H_full_rank':d['homography']['H_full_rank'],
                  'H_condition_number':d['homography']['H_condition_number'],
                  'detector_UAV_occupied4x4':d['keypoints0']['occupied_4x4'],'detector_UAV_hull':d['keypoints0']['hull_area_fraction'],
                  'detector_map_occupied4x4':d['keypoints1']['occupied_4x4'],'detector_map_hull':d['keypoints1']['hull_area_fraction'],
                  'matches_UAV_hull':d['matches0']['hull_area_fraction'],'inliers_UAV_hull':d['inliers0']['hull_area_fraction'],
                  'self_inlier_support_below002':d['inliers0']['hull_area_fraction']<.02,
                  'Teacher_success':teacher,'Student_only_success':student and not teacher,'Teacher_only_success':teacher and not student,
                  'proven_proximate_issue':'fewer_than4_pairs' if low else 'no_finite_pose' if no_pose else 'location_error_over10m' if not student else '',
                  'underlying_descriptor_or_matcher_cause':'unresolved_without_pixel_GT_or_controlled_ablation'})
        teacher_compare[key]=dict(counters)
    for c,b,label in contrasts[:4]:
        d_inlier=np.array([int(tables[c][s]['raw']['n_inl'])-int(tables[b][s]['raw']['n_inl']) for s in names])
        d_error=np.array([float(tables[c][s]['raw']['position_error_m'])-float(tables[b][s]['raw']['position_error_m']) for s in names])
        inlier_relations.append({'contrast':label,'inlier_increased':int((d_inlier>0).sum()),
                'inlier_increased_error_improved':int(((d_inlier>0)&(d_error<0)).sum()),
                'inlier_increased_error_worsened':int(((d_inlier>0)&(d_error>0)).sum()),
                'Spearman_inlier_delta_vs_error_delta_descriptive':float(spearmanr(d_inlier,d_error).statistic)})
    recovered_threshold={s for s in names if tables['B'][s]['success'] and not tables['A'][s]['success']}
    recovered_pilot={s for s in names if tables['C'][s]['success'] and not tables['A'][s]['success']}
    csv_write(report/'threshold_distillation_comparison.csv',summaries);csv_write(report/'matching_failure_analysis.csv',failure)
    csv_write(report/'analysis/paired_contrasts.csv',stats);csv_write(report/'analysis/success_transitions.csv',transitions)
    csv_write(report/'analysis/threshold_removed_correspondences.csv',filtering);csv_write(report/'analysis/inlier_error_relationship.csv',inlier_relations)
    json_write(report/'analysis/factorial_summary.json',{'conditions':summaries,'paired_contrasts':stats,'interaction':interaction_result,
            'threshold_and_pilot_recovery_overlap':{'threshold_only_recoveries':len(recovered_threshold-recovered_pilot),
                'pilot_only_recoveries':len(recovered_pilot-recovered_threshold),'shared_recoveries':len(recovered_threshold&recovered_pilot)},
            'Teacher_Student_success_partitions':teacher_compare,
            'all_threshold_sets_nested':all(r['set_nested'] for r in filtering),
            'removed_baseline_self_inliers_total':sum(r['removed_baseline_H_inliers'] for r in filtering),
            'true_removed_correct_matches':None,'detected_keypoint_distribution_summaries_identical_four_conditions':True,
            'training_steps_this_phase':0,'independent_test_evaluated':False,'cross_session_latency_limit':True})
    print(json.dumps({'success':{r['condition']:r['success_count'] for r in summaries},'interaction':interaction_result,'Teacher_compare':teacher_compare},indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=P,help='New directory for CPU-only replay; existing result files are refused')
    args=parser.parse_args();main(args.out)
