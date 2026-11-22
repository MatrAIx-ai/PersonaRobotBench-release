"""Independent native-key G1 body audit of explicit ARCTIC morphology mapping.

No task success claim. Hands are not mounted; between-key clearance, objects,
contact, balance and physical control remain separate requirements.
"""
from pathlib import Path
import argparse,json,hashlib,sys
import numpy as np
from scipy.spatial import ConvexHull
from pxr import Usd,UsdGeom,UsdPhysics
from interaction_geometry import joint_graph,forward_kinematics
from audit_initial_prop_overlaps import solid_points
from convex_signed_distance_coal import convex,distance
from fit_racket_scene_objects import hull,depth
p=argparse.ArgumentParser();p.add_argument('--adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
r=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
reportfile=a.adapter/'report.json';adapter=a.adapter/'private_body_position_adapter.npz';report=json.loads(reportfile.read_text());assert 454<=report['id']<=500 and report['source_uniform_coordinate_scale']>0
assert sha(adapter)==report['output_sha256']
source=Path('/dev/shm/robobench_repair50_resume_20261020/smplx_source47_v3')/str(report['id'])/'source_body_geometry.npz';assert sha(source)==report['source_body_decode_sha256']
with np.load(adapter,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
with np.load(source,allow_pickle=False) as z:
 assert np.array_equal(d['target_times_seconds'],z['target_times_seconds']);assert np.array_equal(d['source_frame_indices'],z['source_frame_indices'])
 assert np.array_equal(d['derived_root_world_matrices'][:,:3,3],z['smplx_joints_world_m'][:,0]*report['source_uniform_coordinate_scale'])
row=next(x for x in json.loads((r/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==606)
asset=r/row['scene']/'initial.usda';stage=Usd.Stage.Open(str(asset));assert hashlib.sha256(stage.Flatten().ExportToString().encode()).hexdigest()==report['model_flattened_layer_sha256']
cache=UsdGeom.XformCache();_,graph=joint_graph(stage);graph=[j for j in graph if '/left_hand/' not in j[1] and '/right_hand/' not in j[1]]
adjacent={frozenset((j[0],j[1])) for j in graph};shapes=[];paths=d['body_link_paths'].tolist();names=d['joint_names'].tolist()
for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
 if not v.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() is False:continue
 owner=v
 while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
 path=str(owner.GetPath())
 if path not in paths:continue
 m=np.asarray(cache.GetLocalToWorldTransform(owner)).T;points=(solid_points(v,cache)-m[:3,3])@m[:3,:3];points=points[ConvexHull(points).vertices]
 shapes.append(dict(path=str(v.GetPath()),owner=path,vertices=points,geometry=convex(points)))
pairs=[(i,j) for i,x in enumerate(shapes) for j,y in enumerate(shapes) if i<j and x['owner']!=y['owner'] and frozenset((x['owner'],y['owner'])) not in adjacent]
ids1,ids2=np.asarray(pairs).T;dependencies={str(f):sha(f) for f in (reportfile,adapter,source,asset,Path(__file__))}
for name in ('interaction_geometry','audit_initial_prop_overlaps','convex_signed_distance_coal','fit_racket_scene_objects'):
 f=Path(sys.modules[name].__file__).resolve();dependencies[str(f)]=sha(f)
a.output.mkdir(parents=True,exist_ok=False);(a.output/'auditor_snapshot.py').write_bytes(Path(__file__).read_bytes());overlaps=[];feet=[];max_fk=0.
for k,q in enumerate(d['derived_joint_positions_rad']):
 matrices=d['derived_body_world_matrices'][k];body=dict(zip(paths,matrices));independent=forward_kinematics(d['derived_root_world_matrices'][k],graph,dict(zip(names,q)))
 max_fk=max(max_fk,max(float(abs(m-independent[n]).max()) for n,m in body.items()));assert max_fk<1e-9
 vertices=[x['vertices']@body[x['owner']][:3,:3].T+body[x['owner']][:3,3] for x in shapes];low=np.array([v.min(0) for v in vertices]);high=np.array([v.max(0) for v in vertices]);far=(np.maximum(low[ids2]-high[ids1],low[ids1]-high[ids2])>.002).any(axis=1);hits=[]
 feet.append({side:min(float(v[:,2].min()) for x,v in zip(shapes,vertices) if x['owner']=='/World/Robot/'+side+'_ankle_roll_link') for side in ('left','right')})
 for pidx in np.flatnonzero(~far):
  i,j=pairs[pidx];x,y=shapes[i],shapes[j];gap=distance(x['geometry'],body[x['owner']],y['geometry'],body[y['owner']])
  if gap>=0:continue
  interior=depth(hull(vertices[i]),hull(vertices[j]))
  if interior>.0003:hits.append(dict(a=x['path'],b=y['path'],interior_radius_m=interior,signed_gap_m=gap))
 if hits:overlaps.append(dict(native_key=k,overlaps=hits))
 if k%100==0:print('BODY_NATIVE_AUDIT',report['id'],k+1,len(d['target_times_seconds']),len(overlaps),flush=True)
assert all(sha(Path(f))==h for f,h in dependencies.items())
summary=dict(id=report['id'],evidence_link=report['evidence_link'],status='COMPLETED_NATIVE_BODY_COMPONENT_AUDIT_NOT_FULL_REPLAY',dependencies=dependencies,native_keys=len(d['target_times_seconds']),source_frame_indices_and_clock_exact=True,source_file_unchanged=True,coordinate_scale=report['source_uniform_coordinate_scale'],independent_fk_maximum_matrix_error=max_fk,body_native_overlap_keys=len(overlaps),overlap_keys=overlaps,collision_criterion='Diagnostic nonadjacent body collider interior-inscribed-ball radius greater than0.3mm; no all-body physical acceptance',foot_surface_z_m={side:dict(min=min(x[side] for x in feet),max=max(x[side] for x in feet)) for side in ('left','right')},scope='All modeled G1 body colliders excluding unmounted hands, native keys only; no objects, floor contact, balance, substeps or task success',physical_task_success='NOT_VALIDATED',full_task_acceptance=False)
(a.output/'report.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k not in ('dependencies','overlap_keys')}),flush=True)
