import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
import torch
from ..common import HERE,config,dump,sha
from ..data import rows,write_rows,Archive
from ..evaluate import summary

ART=HERE/'artifacts';OUT=ART/'followup_v1'

def predictions(path):
    rs=rows(path)
    bools={'valid','heading_valid','success_under10m','raw_failure','legacy_failure'}
    for r in rs:
        for k,v in list(r.items()):
            if k in ('id','city'):continue
            r[k]=(v=='True') if k in bools else float(v)
    return rs

def test_analysis(out):
    src=ART/'test_gpu_128_v1';a=predictions(src/'public_loma_b.csv');b=predictions(src/'bearing_finetuned.csv')
    assert [r['id'] for r in a]==[r['id'] for r in b]
    paired=[];table=[]
    for x,y in zip(a,b):
        paired.append(dict(id=x['id'],city=x['city'],public_success=x['success_under10m'],finetuned_success=y['success_under10m'],
                           category='both_success' if x['success_under10m'] and y['success_under10m'] else 'public_only' if x['success_under10m'] else 'finetuned_only' if y['success_under10m'] else 'both_fail',
                           public_error_m=x['raw_error_m'],finetuned_error_m=y['raw_error_m'],delta_error_m=y['raw_error_m']-x['raw_error_m'],
                           public_heading_error_deg=x['heading_error_deg'],finetuned_heading_error_deg=y['heading_error_deg'],
                           delta_heading_deg=y['heading_error_deg']-x['heading_error_deg'],
                           public_n_match=x['n_match'],finetuned_n_match=y['n_match'],public_n_inlier=x['n_inlier'],finetuned_n_inlier=y['n_inlier'],
                           public_n_angles=x['n_angles'],finetuned_n_angles=y['n_angles']))
    write_rows(out/'test_paired_samples.csv',paired)
    for city in ['ALL','SF','Singapore']:
        pp=[r for r in paired if city=='ALL' or r['city']==city];count=Counter(r['category'] for r in pp)
        x,y=count['public_only'],count['finetuned_only']
        stat=dict(city=city,n=len(pp),both_success=count['both_success'],public_only=x,finetuned_only=y,both_fail=count['both_fail'],
                  mcnemar_exact_p=float(binomtest(x,x+y,.5).pvalue) if x+y else 1.,
                  delta_success_pp=100*(y-x)/len(pp),
                  heading_worsened_ge30=sum(r['delta_heading_deg']>=30 for r in pp),heading_improved_ge30=sum(r['delta_heading_deg']<=-30 for r in pp))
        table.append(stat)
    write_rows(out/'test_paired_cities.csv',table)
    metrics=[]
    for name,rs in [('public',a),('old_finetuned_step100',b)]:
        for city in ['ALL','SF','Singapore']:
            metrics.append(dict(model=name,city=city,**summary([r for r in rs if city=='ALL' or r['city']==city])))
    write_rows(out/'test_city_metrics.csv',metrics)
    # Threshold is for reporting only; no hyperparameter or checkpoint is selected here.
    large=sorted([r for r in paired if r['delta_heading_deg']>=30],key=lambda r:-r['delta_heading_deg'])
    dump(out/'heading_cases.json',dict(definition='old fine-tuned heading absolute error minus public error >=30 degrees; ALL cases reported; visualize up to top6',cases=large,visualize_ids=[r['id'] for r in large[:6]]))
    fig,ax=plt.subplots(1,2,figsize=(11,4.5))
    for city,col in [('SF','#4784c6'),('Singapore','#df9435')]:
        pp=[r for r in paired if r['city']==city]
        ax[0].scatter([r['public_error_m'] for r in pp],[r['finetuned_error_m'] for r in pp],c=col,label=city,s=25,alpha=.8)
        ax[1].scatter([r['public_heading_error_deg'] for r in pp],[r['finetuned_heading_error_deg'] for r in pp],c=col,s=25,alpha=.8)
    for axis,title,xlab,ylab,limit in [(ax[0],'Paired position error','Public error (m)','Fine-tuned error (m)',max(r['raw_error_m'] for r in a+b)*1.05),
                                      (ax[1],'Paired heading error','Public error (degrees)','Fine-tuned error (degrees)',180)]:
        axis.plot([0,limit],[0,limit],'k--',lw=1);axis.set(xlabel=xlab,ylabel=ylab,title=title,xlim=(0,limit),ylim=(0,limit));axis.grid(alpha=.2)
    ax[0].legend();fig.suptitle('EXISTING TEST: reporting only; no follow-up model selection');fig.tight_layout();fig.savefig(out/'test_paired.png',dpi=180);plt.close(fig)
    dump(out/'test_report_provenance.json',dict(reporting_only=True,inputs={p.name:sha(p) for p in src.glob('*.csv')},paired=table))
    print('TEST',json.dumps(table),flush=True)

def label_analysis(out):
    src=ART/'labels_gpu_128_v1';index=json.loads((src/'index.json').read_text());records=index['records'];attempts=[json.loads(s) for s in (src/'attempts.jsonl').read_text().splitlines()]
    train={r['id']:r for r in rows(ART/'splits_v1/train.csv')};arc=Archive(index['config']['archive'])
    byid=defaultdict(list)
    for r in attempts:byid[r['id']].append(r)
    detail=[];quality=[];contacts={};fig,axes=plt.subplots(2,3,figsize=(14,8));citystats={}
    for row,city in enumerate(['Tokyo','Taipei']):
        rec=[r for r in records if r['city']==city];acc=[r for r in rec if 'artifact'in r];rej=[r for r in rec if 'artifact'not in r]
        reasons=Counter(r['reason'] for x in rec for r in byid[x['id']]);first=Counter(byid[x['id']][0]['reason'] for x in rec)
        samplepresence=Counter(reason for x in rec for reason in {r['reason'] for r in byid[x['id']] if r['reason']!='accepted'})
        tested=Counter(r['angle'] for x in rec for r in byid[x['id']]);passed=Counter(r['angle'] for r in acc)
        pts=np.array([[int(train[r['id']]['block_x']),int(train[r['id']]['block_y'])] for r in acc])
        coarses={(int(train[r['id']]['block_x'])//2,int(train[r['id']]['block_y'])//3) for r in acc}
        citystats[city]=dict(candidates=len(rec),approved=len(acc),approval_rate=len(acc)/len(rec),rejected=len(rej),
                             attempts=sum(tested.values()),attempt_reason_counts=dict(reasons),first_angle_reason_counts=dict(first),sample_reason_presence=dict(samplepresence),
                             approved_angles=dict(passed),tested_angles=dict(tested),conditional_angle_approval={a:passed[a]/n for a,n in tested.items()},
                             unique_approved_blocks=len({train[r['id']]['group'] for r in acc}),coarse_2x3_block_regions=len(coarses),
                             note='Later angle approval conditional on earlier failure; gamma images are perturbations, not new scenes. Coarse blocks and image texture are scene proxies, not semantic or 3D geometry labels.')
        low_breakdown=Counter()
        for entry in [r for x in rec for r in byid[x['id']] if r['reason']=='low_inliers']:
            count_bad=entry['n_inlier']<index['config']['min_labels']
            ratio_bad=entry['inlier_ratio']<index['config']['min_inlier_ratio']
            low_breakdown['both_count_and_ratio' if count_bad and ratio_bad else 'count_only' if count_bad else 'ratio_only']+=1
        citystats[city]['low_inliers_breakdown']=dict(low_breakdown)
        for r in rec:
            meta=train[r['id']];u,b=arc.pair(meta);gray=cv2.cvtColor(u,cv2.COLOR_RGB2GRAY)
            reasons_here=Counter(x['reason'] for x in byid[r['id']] if x['reason']!='accepted')
            item=dict(id=r['id'],city=city,approved='artifact'in r,group=meta['group'],block_x=int(meta['block_x']),block_y=int(meta['block_y']),
                      heading=float(meta['theta']),n_attempts=len(byid[r['id']]),first_angle_reason=byid[r['id']][0]['reason'],
                      dominant_rejection=max(reasons_here,key=reasons_here.get) if reasons_here else '',
                      gray_std=float(gray.std()),edge_fraction=float((cv2.Canny(gray,100,200)>0).mean()),
                      accepted_angle=r.get('angle',''),n_labels=r.get('n_labels',0))
            detail.append(item)
            if 'artifact'in r:
                f=torch.load(src/r['artifact'],weights_only=True,map_location='cpu');conf=f['confidence'].numpy()
                quality.append(dict(id=r['id'],city=city,n_labels=len(conf),confidence_min=float(conf.min()),confidence_median=float(np.median(conf)),
                                    symmetric_residual_px=r['geometry']['symmetric_error_median'],uav_cells=r['geometry']['coverage_uav'][0],
                                    uav_hull=r['geometry']['coverage_uav'][1],map_cells=r['geometry']['coverage_map'][0],map_hull=r['geometry']['coverage_map'][1],
                                    planar_diagnostic_residual_px=r['planar_hypothesis_median_residual_px']))
        current=[r for r in detail if r['city']==city]
        for accept,marker,col in [(False,'x','#c56b66'),(True,'o','#398561')]:
            pp=[r for r in current if r['approved']==accept]
            axes[row,0].scatter([r['block_x'] for r in pp],[r['block_y'] for r in pp],marker=marker,c=col,label='approved' if accept else 'rejected',s=55)
        axes[row,0].set(title=f'{city}: {len(acc)}/{len(rec)} approved',xlabel='block_x (train <=7)',ylabel='block_y',xlim=(-.5,7.5),ylim=(-.5,14.5));axes[row,0].legend()
        bins=np.arange(-180,181,30)
        axes[row,1].hist([[r['heading'] for r in current if r['approved']],[r['heading'] for r in current if not r['approved']]],bins=bins,label=['approved','rejected'],stacked=True,color=['#398561','#c56b66'])
        axes[row,1].set(title='Pose heading distribution (diagnostic only)',xlabel='GT heading (degrees)',ylabel='candidate count');axes[row,1].legend()
        qq=[r for r in quality if r['city']==city]
        axes[row,2].scatter([r['map_hull'] for r in qq],[r['symmetric_residual_px'] for r in qq],s=[min(r['n_labels'],150) for r in qq],alpha=.6,c='#398561')
        axes[row,2].set(title='Approved labels: quality & spatial support',xlabel='Map convex hull / image area',ylabel='Median symmetric residual (px)');axes[row,2].grid(alpha=.2)
        # Deterministic overview of accepted and rejected scenes, independent of test.
        show=acc[:8]+rej[:8];contact=np.zeros((int(np.ceil(len(show)/4))*170,4*170,3),np.uint8)
        for i,r in enumerate(show):
            u,_=arc.pair(train[r['id']]);thumb=cv2.resize(u,(160,145));xx=(i%4)*170;yy=(i//4)*170
            contact[yy:yy+145,xx:xx+160]=thumb;good='artifact'in r
            label=f'{"OK" if good else "NO"} {Path(r["id"]).stem[4:17]}'
            cv2.putText(contact,label,(xx,yy+160),cv2.FONT_HERSHEY_SIMPLEX,.36,(60,230,80) if good else (240,80,80),1)
        path=out/f'scenes_{city}.jpg';cv2.imwrite(str(path),cv2.cvtColor(contact,cv2.COLOR_RGB2BGR));contacts[city]=str(path)
    for city in citystats:
        qq=[r for r in quality if r['city']==city]
        citystats[city]['approved_label_quality']={k:dict(min=float(min(r[k] for r in qq)),median=float(np.median([r[k] for r in qq])),max=float(max(r[k] for r in qq))) for k in ('n_labels','confidence_median','symmetric_residual_px','uav_hull','map_hull')}
    write_rows(out/'pseudo_candidate_analysis.csv',detail);write_rows(out/'pseudo_label_quality.csv',quality)
    dump(out/'pseudo_cities.json',dict(cities=citystats,thresholds=index['config'],unchanged_thresholds=True,contact_sheets=contacts))
    fig.tight_layout();fig.savefig(out/'pseudo_diversity.png',dpi=180);plt.close(fig)
    print('LABELS',json.dumps(citystats),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(OUT));a=p.parse_args();out=Path(a.out);test_analysis(out);label_analysis(out)
