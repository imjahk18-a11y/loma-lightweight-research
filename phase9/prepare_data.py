"""Create source-reference manifests; inspect metadata and exact duplicate candidates only."""
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter,defaultdict
from pathlib import Path
from common import ROOT,PATHS,ZIP,METADATA,METADATA_SHA,role_for,clean,sha,json_write,csv_read,csv_write


def prepare(out):
    if out.exists():raise FileExistsError('Use a new output directory')
    with zipfile.ZipFile(ZIP) as z:
        info={f.filename:f for f in z.infolist()}
        if len(info)!=len(z.infolist()):raise ValueError('Ambiguous duplicate ZIP names')
        raw=z.read(METADATA)
        if hashlib.sha256(raw).hexdigest()!=METADATA_SHA:raise ValueError('Source metadata changed')
        source=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
        if len(source)!=90000:raise ValueError('Expected original 90K metadata')
        old=csv_read(Path(PATHS['dataset'])/'source_mapping.csv')
        historical_path=Path(PATHS['reference_project']).parent/'trone-imatch-e3-e4/results/raw_capstone1/out_imatch/samples_1000.csv'
        all_historical=csv_read(historical_path)
        known_prior=defaultdict(list)
        for previous in all_historical:
            raw_source=source[int(previous['row'])]
            for field in ['x_norm','y_norm','theta']:
                if abs(float(previous[field])-float(raw_source[field]))>1e-12:raise ValueError('Prior global row/GT mismatch')
            known_prior[clean(raw_source['target_path']).split('/')[1]].append(raw_source)
        historical_scenes=set(); historic_final=set(); historic_dev=set()
        for r in old:
            s=source[int(r['row'])];k=int(r['k'])
            if any(clean(s[key])!=r[key] for key in ['target_path','p1_path','p2_path','p3_path','p4_path']):
                raise ValueError('Historical source mapping differs')
            scene=('cityc',int(s['block_x']),int(s['block_y']))
            historical_scenes.add(scene)
            (historic_final if k>=100 else historic_dev).add(scene)
        if len(old)!=1000 or {int(r['k']) for r in old}!=set(range(1000)):raise ValueError('Historical k mapping invalid')
        splits=defaultdict(list);scenes=defaultdict(list);members={};city_targets=defaultdict(set)
        for row,s in enumerate(source):
            target=clean(s['target_path']);city=target.split('/')[1]
            x,y=int(s['block_x']),int(s['block_y']);scene=f'{city}:grid:{x}:{y}'
            m=re.fullmatch(r'blk_(\d+)_(\d+)_s_(\d+)_v3d.jpg',Path(target).name)
            if not m or (int(m[1]),int(m[2]))!=(x,y):raise ValueError('Unverified scene/target relationship')
            maps=[clean(s[f'p{i}_path']) for i in range(1,5)]
            for name in maps+[target]:
                if name not in info or name.split('/')[1]!=city:raise ValueError('Missing/cross-city source')
                members[name]=city
            item={'sample_id':f'bearing90k:v3d:row:{row}','row':row,'city':city,'scene_id':scene,
                  'grid_x':x,'grid_y':y,'source_family':f'{scene}:sample:{int(m[3])}',
                  'role':role_for(city,x),'target_path':target,
                  'map_members_sha256':hashlib.sha256('\n'.join(maps).encode()).hexdigest(),
                  'x_norm':s['x_norm'],'y_norm':s['y_norm'],'theta':s['theta']}
            splits[item['role']].append(item);scenes[scene].append(item);city_targets[city].add(target)
        if {k:len(v) for k,v in splits.items()}!={'train':12000,'development':7500,'spatial_buffer':3000,'test_locked':22500,'historical_quarantine':45000} or any(len(v)!=100 for v in scenes.values()):
            raise ValueError('City/scene counts differ from source audit')
        # CRC+size is a candidate filter, not proof. SHA256 verifies only collisions.
        buckets=defaultdict(list)
        for name,city in members.items():
            f=info[name];buckets[(f.CRC,f.file_size)].append(name)
        # Active train/development/test roles must not share exact source files.
        member_roles=defaultdict(set)
        for role,items in splits.items():
            if role not in ['train','development','test_locked']:continue
            for item in items:
                s=source[item['row']]
                for name in [clean(s['target_path'])]+[clean(s[f'p{i}_path']) for i in range(1,5)]:member_roles[name].add(role)
        if any(len(v)>1 for v in member_roles.values()):raise ValueError('Active roles share a member path')
        candidates=[v for v in buckets.values() if len(set().union(*(member_roles[n] for n in v)))>1]
        confirmed=[]
        for bucket in candidates:
            hashes=defaultdict(list)
            for n in bucket:hashes[hashlib.sha256(z.read(n)).hexdigest()].append(n)
            confirmed.extend(v for v in hashes.values() if len(set().union(*(member_roles[n] for n in v)))>1)
        if confirmed:raise ValueError(f'Cross-role byte-identical images found: {confirmed[:2]}; review split before export')
        scene_rows=[];coords=defaultdict(list);sidecars=Counter();role_bounds=defaultdict(list);center_spread=[]
        for scene,items in sorted(scenes.items()):
            first=items[0];s=source[first['row']]
            sidecar=first['target_path'].removesuffix('.jpg')+'.json'
            meta=json.loads(z.read(sidecar))
            coords[first['city']].append((float(meta['lat']),float(meta['lng'])))
            sidecars[str(meta.get('time'))]+=1
            # This follows the existing T1 center/scale convention, not a fitted transform.
            def center(item,meta):
                return (float(meta['lat'])+float(item['y_norm'])*128*float(meta['lat_per_pixel']),
                        float(meta['lng'])-float(item['x_norm'])*128*float(meta['lng_per_pixel']))
            center_lat,center_lng=center(first,meta)
            last=items[-1];last_meta=json.loads(z.read(last['target_path'].removesuffix('.jpg')+'.json'))
            last_lat,last_lng=center(last,last_meta)
            center_spread.append(max(abs(last_lat-center_lat),abs(last_lng-center_lng)))
            role_bounds[first['role']].append((center_lat-256*float(meta['lat_per_pixel']),center_lat+256*float(meta['lat_per_pixel']),
                                               center_lng-256*float(meta['lng_per_pixel']),center_lng+256*float(meta['lng_per_pixel'])))
            scene_rows.append({'scene_id':scene,'city':first['city'],'grid_x':first['grid_x'],'grid_y':first['grid_y'],
                               'n':len(items),'role':first['role'],'first_row':first['row'],
                               'sampled_lat':meta['lat'],'sampled_lng':meta['lng'],'sampled_date':meta.get('time'),
                               'T1_map_center_lat':center_lat,'T1_map_center_lng':center_lng,
                               'known_historical_scene':(first['city'],first['grid_x'],first['grid_y']) in historical_scenes})
        bounds={c:{'lat':[min(x for x,y in points),max(x for x,y in points)],
                   'lng':[min(y for x,y in points),max(y for x,y in points)]} for c,points in coords.items()}
        # Far-separated city boxes are evidence at city scale; not a flight/footprint certificate.
        for a in bounds:
            for b in bounds:
                if a>=b:continue
                A,B=bounds[a],bounds[b]
                separated=any(A[k][1]+0.01<B[k][0] or B[k][1]+0.01<A[k][0] for k in ['lat','lng'])
                if not separated:raise ValueError('Sampled city boxes are not separated; spatial review needed')
        footprints={role:{'lat':[min(b[0] for b in v),max(b[1] for b in v)],
                          'lng':[min(b[2] for b in v),max(b[3] for b in v)]} for role,v in role_bounds.items()}
        A,B=footprints['train'],footprints['development']
        spatially_disjoint=any(A[k][1]<B[k][0] or B[k][1]<A[k][0] for k in ['lat','lng'])
        if not spatially_disjoint or max(center_spread)>1e-6:raise ValueError('T1 footprint/center consistency guard failed')
        out.mkdir(parents=True,exist_ok=False)
        for role,items in splits.items():csv_write(out/f'{role}.csv',items)
        csv_write(out/'scene_inventory.csv',scene_rows)
        dev_scenes=[v for k,v in sorted(scenes.items()) if v[0]['role']=='development']
        train_scenes=[v for k,v in sorted(scenes.items()) if v[0]['role']=='train']
        for name,groups,n in [('dev_smoke',dev_scenes,5),('dev_pilot',dev_scenes,100),('train_smoke',train_scenes,5)]:
            chosen=[groups[(i*(len(groups)-1))//(n-1)][0] for i in range(n)]
            csv_write(out/f'{name}.csv',chosen)
        summary={'schema':1,'status':'spatial_group_candidate_manifests_test_locked',
                 'zip':str(ZIP),'zip_bytes':ZIP.stat().st_size,'metadata_member':METADATA,'metadata_sha256':METADATA_SHA,
                 'split_policy':'citya x0..7 train, x8..9 buffer, x10..14 development; cityb test_locked; cityc/cityd historical quarantine',
                 'role_counts':{k:len(v) for k,v in splits.items()},
                 'scene_counts':dict(Counter(r['city'] for r in scene_rows)),
                 'grid_bounds':{c:{'x':[min(r['grid_x'] for r in scene_rows if r['city']==c),max(r['grid_x'] for r in scene_rows if r['city']==c)],
                                   'y':[min(r['grid_y'] for r in scene_rows if r['city']==c),max(r['grid_y'] for r in scene_rows if r['city']==c)]} for c in coords},
                 'unique_target_paths_per_city':{c:len(v) for c,v in city_targets.items()},
                 'sampled_geo_bounds_one_json_per_scene':bounds,'sampled_sidecar_date_counts':dict(sidecars),
                 'CRC_size_candidates_cross_active_roles':len(candidates),'confirmed_byte_duplicate_groups_cross_active_roles':len(confirmed),
                 'source_image_members_screened':len(members),'all_source_images_SHA256_computed':False,
                 'near_duplicate_pixel_and_flight_route_audit_completed':False,
                 'known_historical_manifest':str(historical_path),'known_historical_manifest_sha256':sha(historical_path),
                 'known_historical_city_rows':{c:len(v) for c,v in known_prior.items()},
                 'known_historical_city_scenes':{c:len({(r['block_x'],r['block_y']) for r in v}) for c,v in known_prior.items()},
                 'known_historical_rows_in_train_dev_test':sum(1 for r in all_historical if role_for(clean(source[int(r['row'])]['target_path']).split('/')[1],int(source[int(r['row'])]['block_x']))!='historical_quarantine'),
                 'T1_derived_role_footprint_bounds':footprints,'T1_train_development_footprints_disjoint':spatially_disjoint,
                 'T1_center_first_last_max_abs_difference_degrees':max(center_spread),
                 'footprint_scope':'existing T1 scale convention plus first/last JSON per scene, not exact3D ground visibility/flight audit',
                 'historical1000_scenes':len(historical_scenes),'historical_final900_scenes':len(historic_final),
                 'historical_dev100_scenes':len(historic_dev),'historical_dev_final_shared_scenes':len(historic_dev&historic_final),
                 'Singapore_new_independent_test_available':False,'Singapore_policy':'entire cityc quarantined, including unselected rows and variants',
                 'cross_city_test_candidate_available':True,'test_city_no_rows_in_inspected_historical_manifest':not bool(known_prior.get('cityb')),
                 'other_prior_use_and_pretraining_exposure_unknown':True,
                 'test_is_not_independent_flight_certificate':True,
                 'images_extracted_or_copied':0,'exact_pixel_correspondence_GT_available':False,
                 'source_family_policy':'all 2D/3D and s1/s100 variants of the same city/grid remain in the same role; entire cityc/cityd quarantined',
                 'preprocessing':{'compose':'[[p1,p2],[p3,p4]]','source_rgb_sizes':[256,256],
                                  'uav_size':[256,256],'block_size':[512,512],'JPEG_roundtrip_quality':97,
                                  'model_resize':'nearest multiple of14 using round:252/518, torchvision bilinear antialias',
                                  'coords':'normalized[-1,1] to original256/512 pixels, minus0.5; center/unit256/128,32m/unit'},
                 'manifest_hashes':{p.name:sha(p) for p in sorted(out.glob('*.csv'))}}
        json_write(out/'seal.json',summary)
        print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    prepare(p.parse_args().out)
