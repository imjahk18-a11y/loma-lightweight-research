"""CPU-only measured report and conditional training design; no optimizer/model calls."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / 'phase11'
sys.path.insert(0, str(ROOT / 'phase9'))
from common import csv_read, json_write


def main():
    fact = json.loads((P/'analysis/factorial_summary.json').read_text())
    audit = csv_read(P/'teacher_target_audit.csv')
    proxy = csv_read(P/'analysis/per_positive_loss_proxy.csv')
    failures = csv_read(P/'matching_failure_analysis.csv')
    removed = csv_read(P/'analysis/threshold_removed_correspondences.csv')
    descriptor = np.array([float(r['pretrained_raw_descriptor_teacher_pair_cosine_rank']) for r in proxy])
    diagnostic = {
        'pseudo_positives': len(proxy),
        'score_increased_after_pilot': sum(float(r['score_change'])>0 for r in proxy),
        'NLL_decreased_after_pilot': sum(float(r['NLL_change'])<0 for r in proxy),
        'pretrained_mutual_to_Teacher_proposal':sum(r['pretrained_mutual']=='True' for r in proxy),
        'pilot_mutual_to_Teacher_proposal':sum(r['pilot_mutual']=='True' for r in proxy),
        'raw_descriptor_Teacher_pair_rank_median':float(np.median(descriptor)),
        'raw_descriptor_Teacher_pair_rank_one_count':int((descriptor==1).sum()),
        'interpretation':'Teacher agreement/loss proxies only; neither pixel GT nor causal per-positive influence',
        'causal_positive_influence':None,
    }
    counts = {}
    for key in 'ABCD':
        rs=[r for r in failures if r['condition']==key]
        filt=[r for r in removed if r['reference']==key]
        counts[key]={'proximate_issues':dict(Counter(r['proven_proximate_issue'] or 'success' for r in rs)),
                     'low_spatial_support_self_inlier_hull_below002':sum(r['self_inlier_support_below002']=='True' for r in rs),
                     'threshold_removed_pairs':sum(int(r['removed_count']) for r in filt) if filt else None,
                     'threshold_removed_self_H_inliers':sum(int(r['removed_baseline_H_inliers']) for r in filt) if filt else None}
    # Metadata from citya train only. Does not load candidate images, test manifests or cityb.
    train = csv_read(ROOT/'phase9/data_v2/train.csv')
    assert all(r['city']=='citya' and int(r['grid_x'])<=7 for r in train)
    train_by_id={r['sample_id']:r for r in train}
    pilot_scenes={train_by_id[r['sample_id']]['scene_id'] for r in audit}
    assert pilot_scenes=={'citya:grid:0:0','citya:grid:1:9','citya:grid:3:9','citya:grid:7:9'}
    fit=[r for r in train if int(r['grid_x'])<=3 and r['scene_id'] not in pilot_scenes]
    inner=[r for r in train if int(r['grid_x'])>=6 and max(abs(int(r['grid_x'])-7),abs(int(r['grid_y'])-9))>2]
    plan = {
        'status':'DESIGN_ONLY_BLOCKED_ON_HUMAN_TARGET_QC_AND_ROUTE_AUDIT',
        'training_executed_this_phase':False,
        'prerequisites':['two independent human reviews/adjudication of target subset',
                         'calibrate Teacher confidence/geometry masks on training QC only',
                         'pixel near-duplicate/flight-route audit before split certification'],
        'student_start':'original official B128, not existing four-pair Pilot',
        'total_parameters':31784303,'trainable_parameters':11255040,
        'trainable':'transformers.* only',
        'frozen':['detector','DeDoDe-B descriptor','input projection','positional encoder','output heads','all non-Transformer parameters/buffers'],
        'inference_structure_change':False,'Teacher_in_student_inference':False,
        'loss_ablations':['no training baseline','confidence-weighted pseudo-positive NLL only','masked row/column KL only','masked KL + 0.1 NLL'],
        'loss_caveat':'0.1 is legacy Pilot coefficient, not newly selected; all ablations same data/order/budget; do not treat unverified unmatched points as negatives',
        'target_policy':{
            'positive':'mutual confident Teacher pair plus finite, nondegenerate, sufficiently distributed bidirectional geometric support; still pseudo not GT',
            'uncertain':'ignore unknown/occluded/repeated ambiguous points; geometry rejection may also reflect parallax',
            'negative':'Teacher-verified non-match required; do not label all unselected points negative',
            'KL':'mask low-quality anchors/cells, renormalize valid mass, log kept/ignored counts; compare separately to NLL',
            'pair_weight':'reduce/exclude low human-QC precision pairs before increasing training volume',
            'spatial_weight':'cap highly concentrated support; calibrate cutoffs only on training QC, no new cutoff claimed validated'},
        'proposed_split':{
            'fit':'citya x0..3 excluding existing Pilot/QC scenes',
            'buffer':'citya x4..5 excluded',
            'inner_validation':'citya x6..7, exclude radius2 grid neighborhood of old trained scene7,9',
            'fit_candidate_rows':len(fit),'fit_candidate_scenes':len({r['scene_id'] for r in fit}),
            'validation_candidate_rows':len(inner),'validation_candidate_scenes':len({r['scene_id'] for r in inner}),
            'outer_development':'existing x10..14 remains exploratory; never claim as new independent test',
            'cityb':'locked; not read for new analysis or inference',
            'Singapore':'historical quarantine; no tuning/training/evaluation',
            'limitations':'grid separation is not a certificate of independent flights; metadata-only candidate counts; no new image extraction/manifests'},
        'proposed_budget_not_authorized_for_execution':{'batch_size':1,'max_steps':200,'validate_every_steps':20,'early_stop_patience':3,
            'selection':'inner-val success <10m, tie lower mean error, remaining tie earlier step; also compare common fixed-step checkpoints',
            'reproducibility':'same fixed seed/data order/precision/budget across losses, freeze before any new run',
            'log':['training peak allocated/reserved VRAM','target build cost','step and total wall time','frozen-state hashes','nonfinite gradients','inner-val uncertainty']},
        'cost_reference_only':{'source':'Phase10 four-pair cached-feature Pilot; not measured Phase11 training',
                              'cached_step_sec_approx':1.235,'peak_allocated_MiB_approx':2863,
                              'larger_keypoint_count_or_live_Teacher_may_increase_cost':True},
        'required_independent_confirmation':'not available this phase; noninferiority to Full requires paired interval with lower bound >-1pp on new, legitimately held-out data'
    }
    json_write(P/'analysis/followup_training_plan.json',plan)
    summary={
        'phase':11,'status':'measured_2x2_complete_human_QC_pending_no_new_training',
        'cohort':{'city':'citya','unique_images':100,'unique_scenes':75,'timing_repetitions':5,
                  'manifest':'phase10/data_unique100/dev_100.csv','interpretation':'exploratory development only'},
        'conditions':fact['conditions'],'paired_contrasts':fact['paired_contrasts'],'interaction':fact['interaction'],
        'teacher_target_audit':{'training_pairs':4,'pseudo_positives':464,'mutual_verified':464,
                               'point_normalized_H_condition_range':[min(float(r['H_point_normalized_condition']) for r in audit),max(float(r['H_point_normalized_condition']) for r in audit)],
                               'human_reviewed':0,'human_precision':None,'human_effective_correspondence_rate':None,
                               'human_subset_tasks':80,'independent_landmark_empty_slots':40,
                               'accuracy_claim':'self-consistency only; confidence/H inlier status is not GT'},
        'loss_and_descriptor_proxy':diagnostic,'failure_counts':counts,
        'threshold_effect':{'sets_nested':fact['all_threshold_sets_nested'],
                            'removed_self_H_inliers':fact['removed_baseline_self_inliers_total'],
                            'removed_true_correct_correspondences':None},
        'five_answers':{
            'can_separate_threshold_and_distillation':'2x2 contrasts separate measured changes; neither improvement nor interaction statistically established',
            'Teacher_reliability':'mutual and numeric geometry passed; human precision unknown; original 4 selected pairs only',
            'correspondence_shortage':'filter removes pairs including self-H inliers; Pilot changes scores with fixed feature extractor; descriptor vs matcher truth unresolved',
            'evidence_for_larger_training':'insufficient until target human QC and split audit; no expanded training now',
            'priority':'human-QC target precision/coverage, then controlled masked NLL/KL ablations on buffered training/inner-val split'},
        'protection':{'new_optimizer_steps':0,'new_backward_calls':0,'cityb_model_samples':0,'Singapore_model_samples':0,
                      'Git_operations':False,'Pilot_checkpoint_readonly':True,'new_outputs_only':'phase11/'},
        'cross_session_latency_caveat':True,
        'artifacts':{'target_audit':'phase11/teacher_target_audit.csv','factorial':'phase11/threshold_distillation_comparison.csv',
                     'failure':'phase11/matching_failure_analysis.csv','review':'phase11/annotations/review.html',
                     'protocol':'phase11/annotations/ANNOTATION_PROTOCOL.md','training_plan':'phase11/analysis/followup_training_plan.json'}
    }
    json_write(P/'analysis/phase11_summary.json',summary)
    print(json.dumps({'proxy':diagnostic,'counts':counts,'proposed_split':plan['proposed_split']},indent=2))


if __name__=='__main__':main()
