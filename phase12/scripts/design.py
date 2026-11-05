"""Build metadata-only buffered splits, frozen ablation controls and review HTML."""
from collections import Counter
import json
from common import ROOT,P,read_csv,write_csv,write_json,sha,cell


def main():
    tasks=json.loads((P/'annotations/tasks.json').read_text())
    source=(P/'annotations/review_template.html').read_text()
    html=source.replace('__TASKS_JSON__',json.dumps(tasks,ensure_ascii=False).replace('<','\\u003c'))
    with (P/'annotations/review.html').open('x') as f:f.write(html)
    dev=read_csv(ROOT/'phase9/data_v2/development.csv');train=read_csv(ROOT/'phase9/data_v2/train.csv')
    assert all(r['city']=='citya' for r in dev+train)
    old_scenes={r['scene_id'] for r in read_csv(ROOT/'phase10/data_unique100/dev_100.csv')}
    qc_ids={r['sample_id'] for r in read_csv(P/'annotations/candidate_universe.csv')}
    qc_scenes={r['scene_id'] for r in train if r['sample_id'] in qc_ids}
    groups={
        'fit_candidates':[r for r in train if int(r['grid_x'])<=3 and r['scene_id'] not in qc_scenes],
        'dev_calibration':[r for r in dev if int(r['grid_x'])==10],
        'dev_buffer':[r for r in dev if 11<=int(r['grid_x'])<=12],
        'dev_inner_validation':[r for r in dev if int(r['grid_x'])>=13]}
    fields=['sample_id','row','city','scene_id','grid_x','grid_y','source_family','role','target_path']
    scene_sets={k:{r['scene_id'] for r in rs} for k,rs in groups.items()}
    for k,a in scene_sets.items():
        for j,b in scene_sets.items():
            if k!=j:assert not a&b
    assert not set(r['sample_id'] for r in groups['fit_candidates'])&qc_ids
    assert all(int(r['grid_x'])==10 for r in groups['dev_calibration'])
    assert all(int(r['grid_x'])>=13 for r in groups['dev_inner_validation'])
    for k,rs in groups.items():write_csv(P/f'configs/{k}.csv',[{f:r[f] for f in fields} for r in rs])
    split={
        'metadata_only':True,'no_images_extracted':True,'city':'citya','roles':{k:{'candidate_rows':len(rs),'scenes':len(scene_sets[k]),
            'old_development100_already_seen_scenes':len(scene_sets[k]&old_scenes)} for k,rs in groups.items()},
        'split':'fit x0..3 excluding old QC/Pilot scenes; dev-calibration x10; excluded inner buffer x11..12; dev-inner-validation x13..14',
        'original_train_dev_buffer_x8_9_preserved':True,'scene_overlap_across_active_roles':0,
        'sample_or_source_family_overlap_across_roles':0,
        'spatial_grid_gap_between_dev_calibration_and_inner_validation':3,
        'notes':['old development100 included both new dev subregions; this is exploratory inner-validation, not a new independent test',
                 'near-duplicate pixel and flight route audit still required before learning',
                 'fit candidates are eligibility metadata, not a plan to train all5700; propose at most24 fresh scene-separated training pairs after QC'],
        'cityb_opened':False,'Singapore_used':False,'GT_heading_field_omitted':True,
        'manifest_sha256':{k:sha(P/f'configs/{k}.csv') for k in groups}}
    # Explicitly verify source-family identities and new dev spatial group separation.
    families={k:{r['source_family'] for r in rs} for k,rs in groups.items()}
    for k,a in families.items():
        for j,b in families.items():
            if k!=j:assert not a&b
    write_json(P/'analysis/split_audit.json',split)
    original=json.loads((ROOT/'phase10/training/completed.json').read_text())
    official=json.loads((ROOT/'phase10/runs_unique100/dev_b128/model.json').read_text())['checkpoint']
    ablations=[]
    for name,weights in [('nll_only',(.1,0.)),('kl_only',(0.,1.)),('nll_kl',(.1,1.))]:
        config={'name':name,'status':'DESIGN_ONLY_EXECUTION_DISABLED','execution_permitted':False,
          'initial_checkpoint':official,'total_parameters':original['total_parameters'],'trainable_parameters':original['trainable_parameters'],
          'adapter':'unchanged phase9/adapter.py MatcherAdapter; transformers.* only',
          'frozen':'Detector/DeDoDe-B/input_proj/posenc/log_assignment/non-Transformer buffers',
          'loss_module':'phase12/scripts/losses.py','nll_weight':weights[0],'kl_weight':weights[1],
          'temperature':1.,'unknowns':'masked from hard NLL; soft KL requires explicitly quality-approved support, no hard unmatched labels',
          'optimizer':'AdamW','learning_rate':1e-5,'weight_decay':.01,'gradient_clip':1.,'random_seed':20261112,
          'precision':'FP32 no AMP/TF32','batch_size':1,'common_fixed_steps':100,'max_training_pairs':24,
          'same_pair_order_and_budget_across_losses':True,'validate_every_steps':20,'early_stop_patience':3,
          'target_mask_manifest_sha256':None,'fixed_data_order_sha256':None,'validation_subset_sha256':None,
          'comparison':'common fixed-step checkpoint primary; early-stopped checkpoints secondary at same validation schedule',
          'validation_checkpoint_tiebreak':'inner-val success<10m, then lower mean position error, then earlier step',
          'evaluation':{'angles':[0],'GT_heading_input':False,'scale':1.,'MAGSAC_px':3.,'filter_threshold':.1,'keypoints':2048,'latency_repeats':5},
          'training_data':'same up-to24 new scene-separated fit pairs, independently QC-approved; none prepared yet',
          'validation_data':'configs/dev_inner_validation.csv; fixed smaller subset required before pilot to limit cost',
          'spatial_split_sha256':split['manifest_sha256'],
          'training_logging':['optimizer steps','nonfinite gradients','target/mask counts','frozen-state hashes','GPU peak allocated/reserved','step/target build/total time'],
          'gates':['real two-person/adjudicated labels and sufficient reviewed negatives/soft support',
                   'new fit-pair target QC and frozen rule provenance','pixel/route leak audit','fixed validation subset and shared frozen data order',
                   'new user authorization for GPU learning'],
          'student_inference_Teacher':False,'inference_modules_added':0,'size_and_speed_remeasurement_required':True}
        write_json(P/f'configs/{name}.json',config);ablations.append(config['name'])
    write_json(P/'configs/calibration_template.json',{'rule_frozen':False,'calibration_sample_ids':[],
              'human_label_provenance_sha256':'','kept_confidence_bins':[],
              'status':'empty design, not fitted; D = C intersect reviewed-quality-approved bins; evaluate only on disjoint complete image pairs'})
    write_json(P/'analysis/ablation_readiness.json',{'ready_to_train':False,'training_executed':False,'actual_human_labels':0,
        'new_fit_pairs_with_QC':0,'ablation_configs':ablations,'unknowns_not_forced_to_GT':True,
        'blockers':['human reviews not completed','new training pair QC absent','pixel/flight-route leak audit incomplete','validation subset/data order not frozen','GPU training not authorized this phase']})
    # Fine grid audit supplements coarse sampling strata. No GT or success input.
    reps=[]
    allrows=read_csv(P/'annotations/candidate_universe.csv')
    for panel,sample,pop in [('legacy80',read_csv(P/'annotations/legacy80.csv'),[r for r in allrows if r['mask_C']=='True']),
                             ('expanded_probability',read_csv(P/'annotations/expanded_panel.csv'),allrows)]:
        for pair in sorted({r['original_row'] for r in pop}):
            for image,side in [('uav',256),('map',512)]:
                region=lambda r:cell(r[f'teacher_{image}_x'],r[f'teacher_{image}_y'],side,4)
                population=Counter(region(r) for r in pop if r['original_row']==pair)
                seen=Counter(region(r) for r in sample if r['original_row']==pair)
                for area,n in sorted(population.items()):reps.append({'panel':panel,'original_row':pair,'image':image,'region4x4':area,'population':n,'sample':seen[area],'not_sampled':seen[area]==0})
    write_csv(P/'analysis/spatial_coverage4x4.csv',reps)
    print('Review HTML, citya metadata-only buffered manifests, three disabled ablations and spatial audit prepared')


if __name__=='__main__':main()
