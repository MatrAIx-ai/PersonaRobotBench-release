"""Read-only robot fingertip-site versus collision-surface calibration audit."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from robotic_grounding.retarget.data_logger import ManoSharpaData
from fit_sports_in_hand import surface, distance
from audit_initial_prop_overlaps import solid_points

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
card=json.loads((a.input/'package_report.json').read_text());audit_path=Path(card['source_audit']);audit=json.loads(audit_path.read_text())
for item in audit['processed_files']:assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['sha256']
seq=next(v for v in Path(audit['processed_files'][0]['path']).parents if v.name.startswith('sequence_id='))
data=ManoSharpaData.from_parquet(str(seq.parent),filters=[('sequence_id','==','dataset_'+audit['sample_id'].replace('/','_'))])
bundle=next((a.input/'motion_player/bundles').iterdir());metadata=json.loads((bundle/'sample.json').read_text());stage=Usd.Stage.Open(str(bundle/'scene.usdc'));cache=UsdGeom.XformCache(Usd.TimeCode(0));rows=[]
for side in ['left','right']:
    names=list(getattr(data,side+'_robot_frame_names'));poses=np.asarray(getattr(data,'robot_'+side+'_frames'))
    for finger in ['thumb','index','middle','ring','pinky']:
        name=side+'_'+finger+'_tip_site';distal=side+'_'+finger+'_DP';point=poses[0,names.index(name),:3]
        path=metadata['actor_prim_paths'][side][distal];geometries=[]
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):geometries.append(surface({'points':solid_points(prim,cache)}))
        assert geometries
        gap=min(distance(point,g) for g in geometries)
        signed=min(float((g[0][:,:3]@point+g[0][:,3]).max()) for g in geometries)
        rows.append(dict(side=side,finger=finger,robot_site=name,collision_owner=path,
            site_distance_to_collision_solid_m=gap,signed_convex_plane_distance_m=signed,
            classification='INSIDE_COLLISION_SOLID' if signed<-.0003 else 'OUTSIDE_COLLISION_SOLID' if gap>.0003 else 'NEAR_COLLISION_SURFACE'))
report=dict(status='COMPLETED_ROBOT_GEOMETRY_AUDIT_ONLY',id=card['id'],source_arrays_modified=False,
    purpose='Diagnose whether retarget fingertip frames coincide with actual robot skin; no task success or source preference claim',
    mapping_audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),samples=rows)
with a.output.open('x') as f:json.dump(report,f,indent=2)
print(json.dumps(rows))
