"""Summarize ACTUAL Phase10 records; missing pilot results remain empty."""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'phase10'
sys.path.insert(0,str(ROOT/'phase9'))
from common import csv_read,csv_write as exclusive_csv_write,json_write,sha
from analyze_settings import analyze as paired_analyze


def runpath(name):return P/('runs' if name.startswith('smoke_') else 'runs_unique100')/name


def csv_write(path,rows):
    if path.exists():
        expected=[{k:('' if v is None else str(v)) for k,v in row.items()} for row in rows]
        if csv_read(path)!=expected:raise ValueError('Existing analysis output differs; preserve it and use a new path')
        return
    exclusive_csv_write(path,rows)


def cohort(name):
    folder=runpath(name)
    if not (folder/'phase10_completed.json').is_file():return None
    allrows=csv_read(folder/'samples.csv');unique=[r for r in allrows if r['repetition']=='0']
    ids={r['sample_id'] for r in unique}
    assert len(allrows)==5*len(unique) and len(ids)==len(unique)
    for r in unique:
        assert r['city']=='citya' and int(r['scene_id'].split(':')[-2])>=10
        repeats=[x for x in allrows if x['sample_id']==r['sample_id']]
        assert len(repeats)==5
        assert all(x['matched_sha256']==r['matched_sha256'] and x['success_10m']==r['success_10m'] for x in repeats)
    meta=json.loads((folder/'model.json').read_text());times=[float(r['compute_e2e_ms']) for r in allrows]
    diag=[json.loads(s) for s in (folder/'diagnostics.jsonl').read_text().splitlines()]
    diag=[r for r in diag if r['repetition']==0]
    assert len(diag)==len(unique)
    stat={'condition':name,'model':meta['model'],'unique_n':len(unique),'latency_measurements':len(allrows),
          'threshold':float(unique[0]['filter_threshold']),'keypoints':int(unique[0]['keypoints']),
          'success_count':sum(r['success_10m']=='True' for r in unique),
          'success_pct':100*sum(r['success_10m']=='True' for r in unique)/len(unique),
          'mean_error_m':st.mean(float(r['position_error_m']) for r in unique),
          'median_error_m':st.median(float(r['position_error_m']) for r in unique),
          'mean_matches':st.mean(int(r['n_match']) for r in unique),'median_matches':st.median(int(r['n_match']) for r in unique),
          'mean_inliers':st.mean(int(r['n_inl']) for r in unique),'median_inliers':st.median(int(r['n_inl']) for r in unique),
          'mean_inlier_ratio':st.mean(float(r['inlier_ratio']) for r in unique),
          'no_pose_count':sum(r['status']!='ok' for r in unique),
          'H_full_rank_count':sum(r['homography']['H_full_rank'] for r in diag),
          'median_H_condition_number':st.median(r['homography']['H_condition_number'] for r in diag if r['homography']['H_condition_number'] is not None),
          'mean_match_UAV_hull_fraction':st.mean(r['matches0']['hull_area_fraction'] for r in diag),
          'mean_match_map_hull_fraction':st.mean(r['matches1']['hull_area_fraction'] for r in diag),
          'mean_inlier_UAV_hull_fraction':st.mean(r['inliers0']['hull_area_fraction'] for r in diag),
          'mean_inlier_map_hull_fraction':st.mean(r['inliers1']['hull_area_fraction'] for r in diag),
          'mean_match_UAV_occupied4x4':st.mean(r['matches0']['occupied_4x4'] for r in diag),
          'mean_match_map_occupied4x4':st.mean(r['matches1']['occupied_4x4'] for r in diag),
          'mean_latency_ms':st.mean(times),'median_latency_ms':st.median(times),'P95_latency_ms':float(np.quantile(times,.95)),
          'FPS':1000/st.mean(times),'mean_IO_inclusive_e2e_ms':st.mean(float(r['disk_e2e_ms']) for r in allrows),
          'peak_allocated_MiB':max(float(r['gpu_peak_allocated_mib']) for r in allrows),
          'peak_reserved_MiB':max(float(r['gpu_peak_reserved_mib']) for r in allrows),
          'parameters':meta['parameters'],'checkpoint_bytes':meta.get('active_checkpoint_bytes',meta['checkpoint']['bytes']),
          'status':'measured_development_only'}
    return stat,unique,allrows


def main():
    repaired=json.loads((P/'analysis/controller_repaired_state.json').read_text())
    if repaired['stage']!='complete':raise RuntimeError('Corrected100 inference still running; do not publish partial comparison')
    smoke=[];smoke_summary=[];profiles=[]
    for name in ['smoke_full','smoke_b128']:
        result=cohort(name)
        if not result:continue
        stat,unique,allrows=result;smoke_summary.append(stat)
        for r in unique:
            repeats=[x for x in allrows if x['sample_id']==r['sample_id']]
            smoke.append({**r,'mean_compute_e2e_ms_5repeats':st.mean(float(x['compute_e2e_ms']) for x in repeats)})
        stages=defaultdict(list)
        for r in csv_read(runpath(name)/'profile.csv'):stages[r['stage']].append(float(r['wall_ms']))
        for stage,values in stages.items():profiles.append({'model':name,'stage':stage,'profile_records':len(values),'mean_wall_ms':st.mean(values),
                        'nested_stage_do_not_double_count':stage=='dinov2_nested','separate_pass_not_headline':True})
    csv_write(P/'smoke_results.csv',smoke);csv_write(P/'analysis/smoke_summary.csv',smoke_summary)
    csv_write(P/'analysis/smoke_stage_latency.csv',profiles)
    settings=['dev_b128','dev_t005','dev_t015','dev_t020','dev_n1536','dev_n1024','dev_n3072']
    ready=[name for name in settings if cohort(name)]
    settings_stats=[];base_result=cohort('dev_b128');base={r['sample_id']:r for r in base_result[1]}
    pairs=[]
    if len(ready)>1:
        paired_analyze(runpath('dev_b128'),[runpath(n) for n in ready[1:]],P/'analysis/settings_paired')
        paired={Path(r['candidate']).name:r for r in csv_read(P/'analysis/settings_paired/comparison.csv')}
    else:paired={}
    for name in ready:
        stat,unique,_=cohort(name)
        extras=paired.get(name,{})
        stat.update({key:extras.get(key,'') for key in ['accuracy_delta_pp','paired_ci95_low_pp','paired_ci95_high_pp',
                    'scene_cluster_ci95_low_pp','scene_cluster_ci95_high_pp','spatial3x3_ci95_low_pp','spatial3x3_ci95_high_pp',
                    'recovered','regressed','mcnemar_exact_p','mcnemar_Holm_p','spatial_paired_sign_flip_MC_p']})
        if name=='dev_b128':stat.update(accuracy_delta_pp=0,recovered=0,regressed=0)
        settings_stats.append(stat)
        for row in unique:
            b=base[row['sample_id']];bs=b['success_10m']=='True';cs=row['success_10m']=='True'
            assert all(row[k]==b[k] for k in ['uav_rgb_sha256','block_rgb_sha256','gt_x','gt_y'])
            pairs.append({'condition':name,'sample_id':row['sample_id'],'scene_id':row['scene_id'],
                          'baseline_success':bs,'candidate_success':cs,'recovered':cs and not bs,'regressed':bs and not cs,
                          'baseline_error_m':b['position_error_m'],'candidate_error_m':row['position_error_m'],
                          'error_delta_m':float(row['position_error_m'])-float(b['position_error_m']),
                          'match_delta':int(row['n_match'])-int(b['n_match']),'inlier_delta':int(row['n_inl'])-int(b['n_inl'])})
    csv_write(P/'settings_comparison.csv',settings_stats);csv_write(P/'analysis/settings_sample_transitions.csv',pairs)
    targets=json.loads((P/'analysis/target_detailed_audit.json').read_text());target_rows=[]
    for r in targets:
        t=r['target'];c=t['offline_train_center_label_gate'];q=r['mutual_confidence_quantiles']
        target_rows.append({'sample_id':r['sample_id'],'row':r['original_row'],'scene_id':r['scene_id'],
              'Teacher_score_shape':str(r['teacher_score_shape']),'Student_score_shape':str(r['student_score_shape']),
              'same_keypoint_order':r['same_order_by_construction'],'Teacher_inference_mode':r['Teacher_torch_inference_mode'],
              'mutual_count':r['mutual_count'],'mutual_confidence_median':q[2] if q else '',
              'mutual_confidence_P25':q[1] if q else '','mutual_confidence_P75':q[3] if q else '',
              'confident_mutual_count':r['mutual_confident_gt01'],'geometry_candidate_count':t['mutual_confident_count'],
              'symmetric_inliers':t['symmetric_inlier_count'],'pseudo_positives':t['trusted_pseudo_positive_count'],
              'UAV_hull_fraction':t['inlier_distribution0']['hull_area_fraction'],'map_hull_fraction':t['inlier_distribution1']['hull_area_fraction'],
              'forward_RMSE_px':t['H_diagnostic']['forward_inlier_rmse_px'],'reverse_RMSE_px':t['H_diagnostic']['reverse_inlier_rmse_px'],
              'raw_center_error_m':c['raw_error_m'],'center_gate_passed':c['passed'],'policy_accepted':t['accepted_pair'],
              'pilot_pair_min20_passed':bool(t['accepted_pair'] and t['trusted_pseudo_positive_count']>=20),
              'unmatched_label':'unknown_-1_not_supervised','true_pixel_GT_precision':'',
              'peak_allocated_MiB':r['peak_allocated_mib'],'generation_sec_including_Student_QA':r['generation_sec_excluding_init_decode_and_save']})
    csv_write(P/'teacher_target_audit.csv',target_rows)
    pilot=[]
    for name in ['dev_full','dev_b128','dev_pilot_student']:
        result=cohort(name)
        if result:pilot.append(result[0])
        else:pilot.append({key:('dev_pilot_student' if key=='condition' else 'not_executed_quality_gate' if key=='status' else '') for key in pilot[0]})
    csv_write(P/'pilot_comparison.csv',pilot)
    if not (P/'pilot_training_log.csv').exists():
        with (P/'pilot_training_log.csv').open('x',newline='') as f:
            csv.writer(f).writerow(['step','sample_id','KL_loss','NLL_loss','weighted_total_loss','KL_gradient_L2','NLL_gradient_L2',
                                   'total_gradient_L2_before_clip','total_gradient_L2_after_clip','peak_allocated_mib','step_sec'])
    trained=json.loads((P/'training/completed.json').read_text()) if (P/'training/completed.json').exists() else None
    if trained:
        paired_analyze(runpath('dev_b128'),[runpath('dev_pilot_student')],P/'analysis/pilot_paired')
        after={r['sample_id']:r for r in cohort('dev_pilot_student')[1]}
        pilot_changes=[]
        for sample,b in base.items():
            r=after[sample];bs=b['success_10m']=='True';cs=r['success_10m']=='True'
            pilot_changes.append({'sample_id':sample,'scene_id':b['scene_id'],'baseline_success':bs,'pilot_success':cs,
                'recovered':cs and not bs,'regressed':bs and not cs,'baseline_error_m':b['position_error_m'],
                'pilot_error_m':r['position_error_m'],'delta_match':int(r['n_match'])-int(b['n_match']),
                'delta_inlier':int(r['n_inl'])-int(b['n_inl']),'baseline_status':b['status'],'pilot_status':r['status']})
        csv_write(P/'analysis/pilot_sample_transitions.csv',pilot_changes)
    paired_analyze(runpath('dev_full'),[runpath('dev_b128')]+([runpath('dev_pilot_student')] if trained else []),P/'analysis/Full_reference_paired')
    target_gate=json.loads((P/'analysis/target_gate.json').read_text())
    summary={'status':'completed_with_pilot' if trained else 'completed_pilot_not_executed_target_quality_gate',
             'GPU_smoke_passed':True,'smoke':smoke_summary,'settings':settings_stats,'Teacher_targets':target_rows,
             'target_gate':target_gate,'pilot_training':trained,'pilot_comparison':pilot,
             'training_optimizer_steps':trained['optimizer_steps'] if trained else 0,
             'cityb_image_inference_training_samples':0,'legacy_Singapore900_reevaluation_samples':0,
             'unique_development_accuracy_samples':100,'latency_repetitions_not_independent_samples':5,
             'training_and_development_scenes_disjoint':True,'spatial_T1_buffer_approx_m':64,
             'true_pixel_correspondence_GT_available':False,'independent_test_evaluated':False,
             'cohort_repair':json.loads((P/'analysis/cohort_repair.json').read_text()),
             'unique_development_scenes':75,
             'limits':['exploratory100 unique pairs across75 scenes;25 scenes have2 variants',
                       'T1 correct map block supplied; not navigation or onboard performance',
                       'no route/3D visibility/near-duplicate certification or complete prior-use audit',
                       'Teacher self-consistency and center filter do not prove true pixel precision',
                       '20-step5-pair pilot, if executed, proves wiring/stability only'],
             'Git_operations':False,'new_final_model_claim':False}
    json_write(P/'analysis/phase10_summary.json',summary)
    print(json.dumps({'status':summary['status'],'settings':[(r['condition'],r['success_pct'],round(r['mean_latency_ms'],2)) for r in settings_stats],
                      'targets_accepted':target_gate['policy_accepted'],'pilot_eligible':target_gate['pilot_eligible'],'steps':summary['training_optimizer_steps']},indent=2))


if __name__=='__main__':main()
