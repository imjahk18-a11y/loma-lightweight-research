"""Replay ONLY OLD fixed test models for reporting, never new follow-up models."""
import argparse
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from ..common import HERE,config,seed_all,dump,sha
from ..data import Archive,rows,write_rows
from ..model import Backend
from imatch.pipeline import localize
from imatch.geometry import magsac,turn,rot,wrap,set_ransac_px
from .analyze import predictions

ART=HERE/'artifacts';OUT=ART/'followup_v1'
class Capture:
    def __init__(self,b):self.b=b;self.matches=[]
    def __call__(self,a,b):
        raw=self.b.raw(a,b);p,q,H,inl=magsac(raw['p'],raw['q'])
        self.matches.append(dict(p=p,q=q,H=H,inlier=inl,confidence=raw['confidence']))
        return p,q,H,inl

def jacobian(H,a):
    h=H@np.array([128.,128.,1.]);c=h[:2]/h[2]
    L=(H[:2,:2]-np.outer(c,H[2,:2]))/h[2]@rot(a)
    return float(np.linalg.det(L)),float(np.linalg.cond(L))

def run(out,c):
    spec=json.loads((out/'heading_cases.json').read_text());ids=spec['visualize_ids']
    dest=out/'heading_visualizations';dest.mkdir(exist_ok=False)
    meta={r['id']:r for r in rows(ART/'test_gpu_128_v1/samples.csv')}
    saved={name:{r['id']:r for r in predictions(ART/'test_gpu_128_v1'/f'{name}.csv')} for name in ['public_loma_b','bearing_finetuned']}
    seed_all(c['seed'],c['threads']);set_ransac_px(c['ransac_px']);arc=Archive(c['archive']);replayed={};angles=[];checks=[]
    for name,ckpt in [('public_loma_b',None),('bearing_finetuned',ART/'train_gpu_128_v1/step000100.pt')]:
        b=Backend(c,'cuda',ckpt)
        for sid in ids:
            r=meta[sid];u,map_im=arc.pair(r);capture=Capture(b)
            recs,best=localize(capture,u,map_im,tuple(float(r[k]) for k in ('x_norm','y_norm','theta')),angles=c['angles'],stop_inl=c['stop_inliers'])
            if best is None:raise RuntimeError('Old finite pose failed to replay')
            pick=next(i for i,z in enumerate(recs) if z is best);mm=capture.matches[pick]
            heading_error=float(wrap(best['head']-float(r['theta'])));pos=float(np.hypot(best['px']-float(r['x_norm']),best['py']-float(r['y_norm']))*32)
            old=saved[name][sid]
            same=abs(heading_error-old['heading_error_deg'])<1e-4 and abs(pos-old['raw_error_m'])<1e-4
            det,cond=jacobian(mm['H'],best['angle'])
            pts=mm['p'][mm['inlier']];hull=cv2.convexHull(pts.astype(np.float32))
            stats=dict(id=sid,city=r['city'],model=name,selected_angle=best['angle'],n_angles=len(recs),n_match=best['n_match'],n_inlier=best['n_inl'],
                       heading_error_deg=heading_error,position_error_m=pos,replays_original=same,
                       old_heading_error_deg=old['heading_error_deg'],old_position_error_m=old['raw_error_m'],
                       jacobian_determinant=det,jacobian_condition=cond,
                       inlier_uav_hull_fraction=float(cv2.contourArea(hull)/65536),
                       uav_center_inside_inlier_hull=bool(cv2.pointPolygonTest(hull,(128.,128.),False)>=0))
            checks.append(stats)
            for i,(rec,match) in enumerate(zip(recs,capture.matches)):
                angles.append(dict(id=sid,model=name,angle=rec['angle'],selected=i==pick,n_match=rec['n_match'],n_inlier=rec['n_inl'],
                                   heading=rec.get('head',''),heading_error_deg=float(wrap(rec['head']-float(r['theta']))) if 'head'in rec else ''))
            stem=Path(sid).stem
            archive={}
            for i,match in enumerate(capture.matches):
                for key in ('p','q','inlier','confidence','H'):
                    if match[key] is not None:archive[f'{i}_{key}']=match[key]
            np.savez_compressed(dest/f'{stem}_{name}.npz',**archive)
            replayed[name,sid]=dict(u=u,map=map_im,recs=recs,best=best,selected=mm,stats=stats,meta=r)
            print(stats,flush=True)
        del b
    for rank,sid in enumerate(ids):
        fig,axes=plt.subplots(2,2,figsize=(16,11),gridspec_kw={'width_ratios':[2.8,1]})
        for row,name in enumerate(['public_loma_b','bearing_finetuned']):
            z=replayed[name,sid];best=z['best'];mm=z['selected'];s=z['stats'];r=z['meta'];a=turn(z['u'],best['angle'])
            canvas=np.zeros((512,768,3),np.uint8);canvas[:256,:256]=a;canvas[:,256:]=z['map'];ax=axes[row,0];ax.imshow(canvas)
            p,q=mm['p'],mm['q']+[256,0];segments=np.stack([p,q],axis=1)
            ax.add_collection(LineCollection(segments[~mm['inlier']],colors='#f45c5c',alpha=.17,linewidths=.6))
            ax.add_collection(LineCollection(segments[mm['inlier']],colors='#27ff5b',alpha=.95,linewidths=1.4))
            ax.scatter(q[mm['inlier'],0],q[mm['inlier'],1],s=20,c='#27ff5b',edgecolors='black',linewidths=.3)
            center=np.array([256+float(r['x_norm'])*128,256+float(r['y_norm'])*128])+[256,0]
            for heading,color,label in [(float(r['theta']),'#38a9ff','GT direction'),(best['head'],'#ffe33e','estimated direction')]:
                v=rot(heading)@np.array([0.,-65.]);ax.arrow(*center,*v,color=color,width=2,head_width=13,length_includes_head=True,label=label,zorder=10)
            ax.text(5,290,f'matches {s["n_match"]}, inliers {s["n_inlier"]}\nselected {s["selected_angle"]} deg / {s["n_angles"]} trials\nheading error {s["heading_error_deg"]:.2f} deg\nposition error {s["position_error_m"]:.2f} m\nlocal det {s["jacobian_determinant"]:.3g}\nlocal condition {s["jacobian_condition"]:.2f}\ncenter in support: {s["uav_center_inside_inlier_hull"]}',color='white',va='top',fontsize=10)
            ax.set(title=f'{name}: green inliers; faint red other matches',xlim=(-1,768),ylim=(512,-1));ax.axis('off');ax.legend(loc='lower right',fontsize=8)
            rr=z['recs'];bar=axes[row,1];aa=[x['angle'] for x in rr];nn=[x['n_inl'] for x in rr]
            bar.bar(aa,nn,width=28,color=['#d69335' if x==best['angle'] else '#7b9fbd' for x in aa]);bar.axhline(15,ls='--',color='#777',label='early stop=15')
            bar.set(xlabel='searched angle (degrees)',ylabel='MAGSAC inliers',title='Actual search; orange selected',xticks=aa);bar.tick_params(axis='x',rotation=60);bar.legend()
        fig.suptitle(f'OLD TEST diagnostic only: {Path(sid).stem}\nBlue=GT, yellow=estimated direction at the same GT center. No GT planar correspondences assumed.',fontsize=12)
        fig.tight_layout();fig.savefig(dest/f'{rank+1:02d}_{Path(sid).stem}.png',dpi=170);fig.savefig(dest/f'{rank+1:02d}_{Path(sid).stem}.pdf');plt.close(fig)
    write_rows(out/'heading_replay_cases.csv',checks);write_rows(out/'heading_per_angle.csv',angles)
    dump(out/'heading_replay.json',dict(original_checkpoint_sha256=sha(ART/'train_gpu_128_v1/step000100.pt'),all_replays_match=all(r['replays_original'] for r in checks),
                                      reporting_only=True,used_for_followup_selection=False,records=checks))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(OUT));a=p.parse_args();run(Path(a.out),config(HERE/'configs/limited_run.json'))
