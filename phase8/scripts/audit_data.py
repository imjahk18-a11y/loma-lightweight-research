"""Bounded ZIP metadata audit only; no image extraction or inference, proposed groups only."""
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from analyze_existing import ROOT, read, write

MEMBER = 'Bearing_UAV_90K/c4m_254k_96bc_b15_s100_v3d/metadata/metadata.csv'


def clean(s):
    return s.removeprefix('./')


def group(row):
    return clean(row['target_path']).split('/')[1], int(row['block_x']), int(row['block_y'])


def near(a, b, radius=1):
    return a[0] == b[0] and max(abs(a[1]-b[1]), abs(a[2]-b[2])) <= radius


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    paths=json.loads((ROOT/'configs/paths.json').read_text())
    data=Path(paths['dataset'])
    old=read(data/'source_mapping.csv')
    known={int(r['row']):int(r['k']) for r in old}
    zpath=data.parent/'Bearing_UAV_90K.zip'
    with zipfile.ZipFile(zpath) as z:
        names=set(z.namelist())
        raw=z.read(MEMBER)
        reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
        fields=reader.fieldnames
        rows=list(reader)
        assert len(rows)==90000
        groups=defaultdict(list)
        for index, row in enumerate(rows):
            g=group(row)
            assert all(clean(row[f'p{i}_path']) in names for i in range(1,5))
            assert clean(row['target_path']) in names
            groups[g].append((index,row))
        old_groups={}
        for index,k in known.items():
            row=rows[index]
            previous=old[k]
            assert int(previous['k'])==k
            assert all(clean(row[key])==previous[key] for key in ['target_path','p1_path','p2_path','p3_path','p4_path'])
            old_groups[k]=group(row)
        final_groups={g for k,g in old_groups.items() if k>=100}
        dev_groups={g for k,g in old_groups.items() if k<100}
        historic_groups=set(old_groups.values())
        scenes=[]; sidecar_schema=Counter(); dates=defaultdict(Counter); city_points=defaultdict(list)
        for g, members in sorted(groups.items()):
            index,row=members[0]
            satellite_tuples={tuple(clean(r[f'p{i}_path']) for i in range(1,5)) for _,r in members}
            assert len(satellite_tuples)==1
            sidecar=clean(row['target_path']).removesuffix('.jpg')+'.json'
            info=json.loads(z.read(sidecar)) if sidecar in names else {}
            sidecar_schema.update(info.keys())
            if 'lat' in info and 'lng' in info: city_points[g[0]].append((info['lat'],info['lng']))
            if 'time' in info:dates[g[0]][str(info['time'])]+=1
            scenes.append({'city_id':g[0], 'block_x':g[1], 'block_y':g[2], 'metadata_rows':len(members),
                           'unique_uav_paths':len({clean(r['target_path']) for _,r in members}),
                           'first_original_row':index, 'p1_path':clean(row['p1_path']),
                           'historical1000_scene':g in historic_groups, 'historical_final900_scene':g in final_groups,
                           'within_chebyshev1_of_historical_scene':any(near(g,h) for h in historic_groups),
                           'proposed_role_NOT_FROZEN':{'citya':'train_candidate','cityb':'validation_candidate','cityc':'historical_quarantine','cityd':'new_test_candidate'}[g[0]],
                           'sampled_lat':info.get('lat'), 'sampled_lng':info.get('lng'), 'sampled_date':info.get('time'),
                           'scene_key_is_not_verified_flight_route':True})
        sing=[g for g in groups if g[0]=='cityc']
        available_sg=[g for g in sing if not any(near(g,h) for h in historic_groups)]
        rawmeta=z.read('Bearing_UAV_90K/cityc/rawmetadata.csv')
        rawreader=csv.DictReader(io.StringIO(rawmeta.decode('utf-8-sig')))
        rawfirst=next(rawreader)
        summary={
          'zip_path':str(zpath), 'zip_bytes':zpath.stat().st_size, 'metadata_member':MEMBER,
          'metadata_sha256':hashlib.sha256(raw).hexdigest(),'metadata_fields':fields,'metadata_rows':len(rows),
          'city_counts':dict(Counter(group(r)[0] for r in rows)),
          'scene_counts_by_city':dict(Counter(g[0] for g in groups)),
          'rows_per_scene_histogram':dict(Counter(len(v) for v in groups.values())),
          'unique_target_paths':len({clean(r['target_path']) for r in rows}),
          'historical1000_mapping_verified':True,
          'historical1000_singapore_scenes':len(historic_groups),'final900_singapore_scenes':len(final_groups),
          'development100_singapore_scenes':len(dev_groups),'dev_final_shared_scenes':len(dev_groups & final_groups),
          'singapore_scenes_not_in_historical1000':len(set(sing)-historic_groups),
          'singapore_scenes_remaining_after_grid_neighbor1_exclusion':len(available_sg),
          'grid_neighbor_rule_is_conservative_proxy_not_verified_ground_footprint':True,
          'sampled_sidecars_count':len(scenes), 'sidecar_schema_field_counts':dict(sidecar_schema),
          'sidecar_dates_by_city_one_per_scene':{c:dict(v) for c,v in dates.items()},
          'sampled_city_lat_lng_bounds':{c:{'lat':[min(a for a,b in v),max(a for a,b in v)], 'lng':[min(b for a,b in v),max(b for a,b in v)]} for c,v in city_points.items()},
          'route_id_frame_timestamp_camera_intrinsics_depth_dense_gt_not_established':True,
          'rawmetadata_fields':rawreader.fieldnames,
          'rawmetadata_2d_image_example':clean(rawfirst['target_path']),
          'rawmetadata_3d_image_example':clean(rawfirst['target_patch_3d']),
          'rawmetadata_2d_image_member_present':clean(rawfirst['target_path']) in names,
          'proposal_not_frozen_or_executed':{'train':'citya', 'validation':'cityb', 'new_test_candidate':'cityd', 'historical_quarantine':'entire cityc'},
          'new_test_unseen_by_all_prior_projects_not_certified':True,
          'no_images_extracted':True, 'no_pixel_near_duplicate_or_complete_geographic_footprint_audit':True,
        }
        write(out/'scene_inventory.csv',scenes)
        (out/'data_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    run(ap.parse_args().out)
