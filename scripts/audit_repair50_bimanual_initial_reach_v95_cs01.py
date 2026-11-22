"""Read-only opposite-hand reach bound for completed initial-ball hypotheses.

The triangle-inequality envelope excludes contact only when separated; its
intersection does not prove reachability, grasp, stability or task success.
No source, controller, robot pose, prop or criterion is changed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from pxr import Usd, UsdGeom
from interaction_geometry import hand_collision_samples, forward_kinematics
from fit_repair50_bimanual_ball_cs01 import ConvexSurface
from fit_sports_initial_contact import source_for

p=argparse.ArgumentParser()
p.add_argument('--initial',type=Path,required=True)
p.add_argument('--candidates',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
source,source_path,source_sha=source_for(606)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
stage_sha=sha(a.initial)
stage=Usd.Stage.Open(str(a.initial))
cache=UsdGeom.XformCache()
root=Path(__file__).resolve().parents[1]
catalog=json.loads((root/'motion_player/task_models/index.json').read_text())
row=next(r for r in catalog['samples'] if r['number']==606)
model=Usd.Stage.Open(str(root/row['scene']/'initial.usda'))
palm,graph,samples=hand_collision_samples(model,'left')
left=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(palm))).T
right=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Robot/right_hand/right_hand_palm_link'))).T
by_child={j[1]:j for j in graph}
envelopes=[]
for owner,vertices in samples:
    bound=float(np.linalg.norm(vertices,axis=1).max())
    path=owner
    while path!=palm:
        j=by_child[path]
        bound+=float(np.linalg.norm(j[3][:3,3])+np.linalg.norm(j[4][:3,3]))
        path=j[0]
    envelopes.append({'owner':owner,'maximum_palm_center_radius_m':bound})
max_reach=max(e['maximum_palm_center_radius_m'] for e in envelopes)
initial_left=[]
from audit_initial_prop_overlaps import solid_points
from pxr import UsdPhysics
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot/left_hand')):
    if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False:
        initial_left.append((str(prim.GetPath()),ConvexSurface(solid_points(prim,cache))))
rows=[];bindings={str(a.initial):stage_sha,str(source_path):source_sha}
for folder in sorted(a.candidates.glob('seed_*')):
    rp=folder/'report.json';fp=folder/'finger_adapter.json'
    if not rp.is_file() or not fp.is_file():continue
    try:d=json.loads(rp.read_text());f=json.loads(fp.read_text())
    except json.JSONDecodeError:continue  # A producer may still be serializing.
    assert d['number']==606 and d['source_motion_sha256']==source_sha
    assert f['number']==606 and f['source_motion_sha256']==source_sha
    bindings[str(rp)]=sha(rp);bindings[str(fp)]=sha(fp)
    c=right[:3,:3]@np.asarray(d['ball_center_palm_m'])+right[:3,3]
    distance=float(np.linalg.norm(c-left[:3,3]))
    lower_bound=distance-float(d['radius_m'])-max_reach
    gaps=[{'collider':path,'gap_m':s.query_signed(c)[0]-d['radius_m']} for path,s in initial_left]
    rows.append({'seed':d['seed'],'ball_center_world_m':c.tolist(),'sphere_radius_m':d['radius_m'],
                 'distance_to_left_palm_m':distance,'maximum_left_hand_envelope_radius_m':max_reach,
                 'opposite_hand_contact_distance_lower_bound_m':lower_bound,
                 'opposite_hand_contact_excluded_by_envelope':bool(lower_bound>1e-7),
                 'current_initial_left_min_ball_gap_m':min(g['gap_m'] for g in gaps),
                 'current_left_collider_gaps':gaps,'right_only_search_status':d['status'],
                 'bimanual_physical_success':'NOT_VALIDATED'})
assert rows,'No completed seed report/adapter pairs; do not infer task failure'
assert all(sha(Path(p))==s for p,s in bindings.items())
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'auditor_snapshot.py').write_bytes(Path(__file__).read_bytes())
report={'number':606,'status':'OPPOSITE_HAND_REACH_BOUND_ONLY_NOT_TASK_ACCEPTANCE','dependencies':bindings,
        'source_or_adapter_modified':False,'hand_envelopes':envelopes,'samples':rows,
        'scope':'Snapshot of completed candidates only; active producer untouched; no conclusion for untested centers or wrist adapters',
        'physical_success':'NOT_VALIDATED'}
(a.output/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'number':606,'completed_candidates':len(rows),'opposite_contact_excluded':sum(r['opposite_hand_contact_excluded_by_envelope'] for r in rows),
                  'palm_distance_m':float(np.linalg.norm(left[:3,3]-right[:3,3])),
                  'left_hand_envelope_m':max_reach,'min_opposite_gap_lower_bound_m':min(r['opposite_hand_contact_distance_lower_bound_m'] for r in rows)}),flush=True)
